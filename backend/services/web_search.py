"""Adaptive multi-provider source discovery with per-analysis in-memory deduplication."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests

from backend.config import Settings
from backend.services.exceptions import ConfigurationError, ExternalServiceError
from backend.services.tfidf_model import extract_meaningful_tokens


LOGGER = logging.getLogger(__name__)
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
OPENALEX_SEARCH_URL = "https://api.openalex.org/works"
CROSSREF_SEARCH_URL = "https://api.crossref.org/works"

NOISY_DOMAINS = {
    "facebook.com", "www.facebook.com", "twitter.com", "x.com",
    "instagram.com", "www.instagram.com", "linkedin.com", "www.linkedin.com",
    "tiktok.com", "pinterest.com", "youtube.com", "www.youtube.com",
}


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    score: float
    source_query: str
    provider: str = "tavily"


@dataclass
class SourceCandidate:
    url: str
    title: str
    search_score: float = 0.0
    matched_queries: list[str] = field(default_factory=list)
    matched_passage_ids: list[int] = field(default_factory=list)
    providers: list[str] = field(default_factory=list)
    snippet: str = ""


def normalize_url(url: str) -> str | None:
    """Accept only HTTP(S) URLs, strip fragments/tracking params, and reject noisy domains."""
    try:
        parts = urlsplit(url.strip())
    except (AttributeError, ValueError):
        return None
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        return None
    host = parts.netloc.lower()
    if host in NOISY_DOMAINS:
        return None
    query = urlencode(
        [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
         if not key.lower().startswith("utm_")]
    )
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), host, path, query, ""))


def _error_message(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f"Tavily returned HTTP {response.status_code}."
    detail = body.get("detail", body) if isinstance(body, dict) else body
    return f"Tavily returned HTTP {response.status_code}: {detail}"


def search_tavily(
    query: str,
    settings: Settings,
    telemetry: dict | None = None,
) -> list[SearchResult]:
    """Search Tavily and return normalized provider-neutral results."""
    if not settings.tavily_api_key:
        raise ConfigurationError("TAVILY_API_KEY is not configured.")

    payload = {
        "query": query,
        "search_depth": settings.tavily_search_depth,
        "max_results": settings.max_search_results,
        "chunks_per_source": 1,
        "topic": "general",
        "include_answer": False,
        "include_raw_content": False,
    }
    try:
        response = requests.post(
            TAVILY_SEARCH_URL,
            headers={"Authorization": f"Bearer {settings.tavily_api_key}"},
            json=payload,
            timeout=settings.request_timeout,
        )
    except requests.RequestException as exc:
        raise ExternalServiceError("Tavily", "Tavily search could not be reached.") from exc

    if not response.ok:
        LOGGER.error("Tavily search failed with HTTP %s", response.status_code)
        raise ExternalServiceError("Tavily", _error_message(response), response.status_code)
    try:
        body = response.json()
    except ValueError as exc:
        raise ExternalServiceError("Tavily", "Tavily returned invalid JSON.") from exc

    raw_results = body.get("results", []) if isinstance(body, dict) else []
    if not isinstance(raw_results, list):
        raise ExternalServiceError("Tavily", "Tavily returned an invalid results payload.")

    normalized: list[SearchResult] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = normalize_url(str(item.get("url", "")))
        if not url:
            continue
        try:
            score = float(item.get("score", 0.0) or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        normalized.append(SearchResult(
            title=str(item.get("title", "Untitled source")).strip() or "Untitled source",
            url=url,
            snippet=str(item.get("content", "")).strip(),
            score=score,
            source_query=query,
            provider="tavily",
        ))
    return normalized


def search_brave(query: str, settings: Settings) -> list[SearchResult]:
    """Optional Brave Search API discovery when BRAVE_API_KEY is configured."""
    if not settings.brave_api_key:
        return []
    try:
        resp = requests.get(
            BRAVE_SEARCH_URL,
            headers={"Accept": "application/json", "X-Subscription-Token": settings.brave_api_key},
            params={"q": query, "count": settings.max_search_results},
            timeout=settings.request_timeout,
        )
        if not resp.ok:
            return []
        items = resp.json().get("web", {}).get("results", [])
    except Exception:
        return []

    out: list[SearchResult] = []
    for idx, item in enumerate(items):
        url = normalize_url(str(item.get("url", "")))
        if not url:
            continue
        out.append(SearchResult(
            title=str(item.get("title", "Untitled source")).strip() or "Untitled source",
            url=url,
            snippet=str(item.get("description", "")).strip(),
            score=max(0.1, 0.85 - idx * 0.1),
            source_query=query,
            provider="brave",
        ))
    return out


def search_openalex(query: str, settings: Settings) -> list[SearchResult]:
    """Optional free OpenAlex academic paper discovery (no API key required)."""
    if not settings.enable_openalex:
        return []
    clean_q = query.strip('"')
    try:
        resp = requests.get(
            OPENALEX_SEARCH_URL,
            params={"search": clean_q, "per-page": min(3, settings.max_search_results)},
            timeout=min(10, settings.request_timeout),
        )
        if not resp.ok:
            return []
        works = resp.json().get("results", [])
    except Exception:
        return []

    out: list[SearchResult] = []
    for idx, work in enumerate(works):
        oa = work.get("open_access") or {}
        loc = work.get("primary_location") or {}
        raw_url = oa.get("oa_url") or loc.get("landing_page_url") or work.get("doi") or ""
        url = normalize_url(str(raw_url))
        if not url:
            continue
        out.append(SearchResult(
            title=str(work.get("title") or "Academic Work").strip(),
            url=url,
            snippet="",
            score=max(0.2, 0.80 - idx * 0.1),
            source_query=query,
            provider="openalex",
        ))
    return out


def search_crossref(query: str, settings: Settings) -> list[SearchResult]:
    """Optional free Crossref academic metadata discovery (no API key required)."""
    if not settings.enable_crossref:
        return []
    clean_q = query.strip('"')
    try:
        resp = requests.get(
            CROSSREF_SEARCH_URL,
            params={"query": clean_q, "rows": min(3, settings.max_search_results)},
            timeout=min(10, settings.request_timeout),
        )
        if not resp.ok:
            return []
        items = resp.json().get("message", {}).get("items", [])
    except Exception:
        return []

    out: list[SearchResult] = []
    for idx, item in enumerate(items):
        url = normalize_url(str(item.get("URL", "")))
        if not url:
            continue
        titles = item.get("title") or []
        title = str(titles[0]).strip() if titles else "Crossref Publication"
        out.append(SearchResult(
            title=title,
            url=url,
            snippet="",
            score=max(0.15, 0.75 - idx * 0.1),
            source_query=query,
            provider="crossref",
        ))
    return out


def _candidate_relevance(cand: SourceCandidate, doc_tokens: set[str]) -> float:
    cand_tokens = set(extract_meaningful_tokens(f"{cand.title} {cand.snippet}"))
    overlap = len(doc_tokens & cand_tokens)
    return cand.search_score + 0.12 * min(8, overlap) + 0.08 * len(cand.matched_passage_ids)


def _count_relevant_candidates(candidates: dict[str, SourceCandidate], doc_tokens: set[str]) -> int:
    """Count candidates with real topical/token overlap rather than raw URL count alone."""
    count = 0
    for cand in candidates.values():
        cand_tokens = set(extract_meaningful_tokens(f"{cand.title} {cand.snippet}"))
        overlap = len(doc_tokens & cand_tokens)
        if overlap >= 2 or (cand.search_score >= 0.75 and overlap >= 1):
            count += 1
    return count


def _rank_candidates(candidates: list[SourceCandidate], passages: list[dict]) -> list[SourceCandidate]:
    """Rank deduplicated URLs by title/snippet distinctive token overlap, query hits, and score."""
    doc_tokens = set()
    for p in passages:
        doc_tokens.update(extract_meaningful_tokens(str(p.get("text", ""))))

    def _score(cand: SourceCandidate) -> tuple[float, int, float]:
        relevance = _candidate_relevance(cand, doc_tokens)
        return (round(relevance, 4), len(cand.matched_passage_ids), cand.search_score)

    return sorted(candidates, key=_score, reverse=True)


def discover_sources(
    passages: list[dict],
    settings: Settings,
    warnings_out: list[str] | None = None,
    telemetry_out: dict | None = None,
) -> list[SourceCandidate]:
    """Adaptively query Tavily first, expanding or using secondary providers only when needed."""
    from backend.services.query_generator import generate_diverse_document_queries

    max_q = min(settings.max_queries_per_provider, settings.max_search_queries)
    query_specs = generate_diverse_document_queries(passages, maximum_queries=max_q)
    if not query_specs:
        return []

    # Per-analysis in-memory deduplication only (never shared across uploads).
    candidates: dict[str, SourceCandidate] = {}
    seen_queries_in_run: set[str] = set()
    raw_urls_by_provider: dict[str, list[str]] = {}
    queries_used: list[str] = []
    providers_used: list[str] = []
    dedup_skipped_urls = 0
    initial_batch = 3
    adaptive_expanded = False

    def _merge_results(results: list[SearchResult], passage_id: int) -> None:
        nonlocal dedup_skipped_urls
        for res in results:
            if res.provider not in providers_used:
                providers_used.append(res.provider)
            raw_urls_by_provider.setdefault(res.provider, [])
            if res.url not in raw_urls_by_provider[res.provider]:
                raw_urls_by_provider[res.provider].append(res.url)

            cand = candidates.get(res.url)
            if cand is None:
                candidates[res.url] = SourceCandidate(
                    url=res.url,
                    title=res.title,
                    search_score=res.score,
                    snippet=res.snippet,
                    matched_queries=[res.source_query],
                    matched_passage_ids=[passage_id],
                    providers=[res.provider],
                )
            else:
                dedup_skipped_urls += 1
                if res.score > cand.search_score:
                    cand.search_score = res.score
                    cand.title = res.title
                    if res.snippet and not cand.snippet:
                        cand.snippet = res.snippet
                if res.source_query not in cand.matched_queries:
                    cand.matched_queries.append(res.source_query)
                if passage_id not in cand.matched_passage_ids:
                    cand.matched_passage_ids.append(passage_id)
                if res.provider not in cand.providers:
                    cand.providers.append(res.provider)

    tavily_unavailable = False
    has_secondary = bool(settings.brave_api_key or settings.enable_openalex or settings.enable_crossref)
    doc_tokens = set()
    for p in passages:
        doc_tokens.update(extract_meaningful_tokens(str(p.get("text", ""))))

    for idx, spec in enumerate(query_specs):
        # Stop early ONLY when sufficient RELEVANT candidates have been collected.
        relevant_count = _count_relevant_candidates(candidates, doc_tokens)
        if idx >= initial_batch and relevant_count >= settings.max_source_pages:
            break
        if idx >= initial_batch:
            adaptive_expanded = True

        q = spec["query"]
        q_norm = " ".join(q.lower().split())
        if q_norm in seen_queries_in_run:
            continue
        seen_queries_in_run.add(q_norm)
        pid = spec["passage_id"]
        queries_used.append(q)

        if not tavily_unavailable:
            try:
                _merge_results(search_tavily(q, settings, telemetry=telemetry_out), pid)
            except (ConfigurationError, ExternalServiceError) as exc:
                tavily_unavailable = True
                if not candidates and not has_secondary:
                    raise
                if warnings_out is not None:
                    msg = f"Primary search unavailable ({exc}); using secondary discovery."
                    if msg not in warnings_out:
                        warnings_out.append(msg)

        # Use secondary providers ONLY if primary is unavailable or relevant coverage is low (< 3).
        if tavily_unavailable or _count_relevant_candidates(candidates, doc_tokens) < 3:
            if settings.brave_api_key:
                _merge_results(search_brave(q, settings), pid)
            if idx < 3:
                _merge_results(search_openalex(q, settings), pid)
                _merge_results(search_crossref(q, settings), pid)

    if tavily_unavailable and not candidates and not settings.tavily_api_key:
        raise ConfigurationError("TAVILY_API_KEY is not configured and no alternative sources succeeded.")

    ranked = _rank_candidates(list(candidates.values()), passages)
    if telemetry_out is not None:
        telemetry_out["queries_generated"] = queries_used
        telemetry_out["providers_used"] = providers_used
        telemetry_out["adaptive_expanded"] = adaptive_expanded
        telemetry_out["in_memory_dedup_urls"] = dedup_skipped_urls
        telemetry_out["raw_urls_by_provider"] = raw_urls_by_provider
        telemetry_out["unique_candidates_discovered"] = len(ranked)

    LOGGER.info("Discovery produced %d unique ranked source URLs (queries=%d)", len(ranked), len(queries_used))
    return ranked

"""Per-analysis webpage retrieval via Firecrawl, optional Jina fallback, and PDF reader."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import pymupdf
import requests

from backend.config import Settings
from backend.services.exceptions import ConfigurationError
from backend.services.web_search import SourceCandidate
from backend.utils.file_validation import compute_sha256_text


LOGGER = logging.getLogger(__name__)
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
JINA_READER_PREFIX = "https://r.jina.ai/"


@dataclass
class WebSource:
    url: str
    title: str
    text: str
    retrieved_at: str
    success: bool
    error: str | None = None
    search_score: float = 0.0
    matched_queries: list[str] | None = None
    matched_passage_ids: list[int] | None = None
    extractor: str = "firecrawl"
    content_hash: str = ""


def _failure(candidate: SourceCandidate, message: str, extractor: str = "firecrawl") -> WebSource:
    return WebSource(
        url=candidate.url,
        title=candidate.title,
        text="",
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        success=False,
        error=message,
        search_score=candidate.search_score,
        matched_queries=candidate.matched_queries,
        matched_passage_ids=candidate.matched_passage_ids,
        extractor=extractor,
    )


def _try_pdf_url(candidate: SourceCandidate, settings: Settings) -> WebSource | None:
    """Extract readable text directly when a URL serves an accessible open PDF."""
    if not candidate.url.lower().split("?")[0].endswith(".pdf"):
        return None
    try:
        resp = requests.get(candidate.url, timeout=min(15, settings.request_timeout))
        if not resp.ok or "pdf" not in resp.headers.get("Content-Type", "").lower():
            return None
        doc = pymupdf.open(stream=resp.content, filetype="pdf")
        try:
            if getattr(doc, "needs_pass", False):
                return None
            pages_text = [page.get_text("text").strip() for page in doc if page.get_text("text").strip()]
        finally:
            doc.close()
        text = "\n".join(pages_text).strip()
        if not text:
            return None
        bounded = text[: settings.max_source_text_chars]
        return WebSource(
            url=candidate.url,
            title=candidate.title,
            text=bounded,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            success=True,
            search_score=candidate.search_score,
            matched_queries=candidate.matched_queries,
            matched_passage_ids=candidate.matched_passage_ids,
            extractor="pymupdf_pdf",
            content_hash=compute_sha256_text(bounded),
        )
    except Exception:
        return None


def _try_jina_reader(candidate: SourceCandidate, settings: Settings) -> WebSource | None:
    """Optional Jina Reader extraction fallback when Firecrawl returns empty or times out."""
    if not settings.enable_jina_fallback:
        return None
    try:
        resp = requests.get(
            f"{JINA_READER_PREFIX}{candidate.url}",
            headers={"Accept": "text/plain"},
            timeout=min(20, settings.request_timeout),
        )
        if not resp.ok:
            return None
        text = resp.text.strip()
        if len(text) < 80:
            return None
        bounded = text[: settings.max_source_text_chars]
        return WebSource(
            url=candidate.url,
            title=candidate.title,
            text=bounded,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            success=True,
            search_score=candidate.search_score,
            matched_queries=candidate.matched_queries,
            matched_passage_ids=candidate.matched_passage_ids,
            extractor="jina_reader",
            content_hash=compute_sha256_text(bounded),
        )
    except Exception:
        return None


def scrape_source(
    candidate: SourceCandidate,
    settings: Settings,
    telemetry: dict | None = None,
) -> WebSource:
    """Retrieve clean text for one validated URL within the current analysis."""
    pdf_source = _try_pdf_url(candidate, settings)
    if pdf_source is not None:
        return pdf_source

    if not settings.firecrawl_api_key:
        jina_source = _try_jina_reader(candidate, settings)
        if jina_source is not None:
            return jina_source
        raise ConfigurationError("FIRECRAWL_API_KEY is not configured.")

    firecrawl_err: str | None = None
    explicit_block = False
    try:
        response = requests.post(
            FIRECRAWL_SCRAPE_URL,
            headers={
                "Authorization": f"Bearer {settings.firecrawl_api_key}",
                "Content-Type": "application/json",
            },
            json={"url": candidate.url, "formats": ["markdown"]},
            timeout=settings.request_timeout,
        )
        if not response.ok:
            firecrawl_err = f"Firecrawl returned HTTP {response.status_code}."
            explicit_block = response.status_code in {401, 403, 451}
        else:
            body = response.json()
            data = body.get("data", {}) if isinstance(body, dict) else {}
            metadata = data.get("metadata", {}) if isinstance(data, dict) else {}
            text = str(data.get("markdown") or data.get("text") or "").strip()
            if text:
                bounded = text[: settings.max_source_text_chars]
                title = str(metadata.get("title") or candidate.title)
                url = str(metadata.get("sourceURL") or candidate.url)
                return WebSource(
                    url=url,
                    title=title,
                    text=bounded,
                    retrieved_at=datetime.now(timezone.utc).isoformat(),
                    success=True,
                    search_score=candidate.search_score,
                    matched_queries=candidate.matched_queries,
                    matched_passage_ids=candidate.matched_passage_ids,
                    extractor="firecrawl",
                    content_hash=compute_sha256_text(bounded),
                )
            firecrawl_err = "Firecrawl returned no readable text."
    except requests.Timeout:
        firecrawl_err = "Firecrawl request timed out."
    except requests.RequestException:
        firecrawl_err = "Firecrawl request could not be completed."
    except ValueError:
        firecrawl_err = "Firecrawl returned invalid JSON."

    if not explicit_block:
        jina_source = _try_jina_reader(candidate, settings)
        if jina_source is not None:
            return jina_source

    return _failure(candidate, firecrawl_err or "Extraction failed.")


def retrieve_sources(
    candidates: list[SourceCandidate],
    settings: Settings,
    telemetry_out: dict | None = None,
) -> list[WebSource]:
    """Retrieve up to `max_source_pages` unique URLs within one analysis (no shared cache)."""
    ranked = sorted(
        candidates,
        key=lambda c: (len(c.matched_passage_ids or []), c.search_score),
        reverse=True,
    )
    in_memory_cache: dict[str, WebSource] = {}
    for candidate in ranked:
        if candidate.url in in_memory_cache:
            continue
        in_memory_cache[candidate.url] = scrape_source(candidate, settings, telemetry=telemetry_out)
        if len(in_memory_cache) >= settings.max_source_pages:
            break

    sources = list(in_memory_cache.values())
    if telemetry_out is not None:
        telemetry_out["urls_fetched"] = [s.url for s in sources]
        telemetry_out["content_hashes"] = {s.url: s.content_hash for s in sources if s.content_hash}
    LOGGER.info("Retrieved %d/%d sources", sum(source.success for source in sources), len(sources))
    return sources

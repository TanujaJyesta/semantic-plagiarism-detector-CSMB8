"""Distinctive deterministic search-query generator for source discovery."""

from __future__ import annotations

import re
from collections import Counter

from backend.services.academic_filter import BIB_METADATA_RE, QUOTED_REF_TITLE_RE, classify_academic_noise
from backend.services.tfidf_model import extract_meaningful_tokens, is_generic_boilerplate


ACADEMIC_STOPWORDS = {
    "about", "after", "again", "also", "among", "because", "being", "between",
    "could", "does", "from", "have", "into", "more", "most", "other", "should",
    "that", "their", "there", "these", "this", "those", "through", "using", "were",
    "what", "when", "which", "with", "would", "your", "project", "paper", "study",
    "author", "authors", "abstract", "figure", "table", "section", "results",
    "introduction", "conclusion", "method", "methods", "shown", "shows", "based",
}

GENERIC_FILLER_PHRASES = (
    "plays a vital role",
    "play a vital role",
    "vital role in",
    "important role in",
    "crucial role in",
    "in recent years",
    "has gained significant attention",
    "widely used in",
    "is designed to",
    "assisting students, educators",
    "students, educators, researchers",
    "academic integrity",
)


def _clean_text(text: str, limit: int) -> str:
    clean = re.sub(r"\s+", " ", text).strip().strip('"\u201c\u201d')
    return clean[:limit].rsplit(" ", 1)[0] if len(clean) > limit else clean


def _is_query_worthy_phrase(phrase: str) -> bool:
    """Reject generic filler phrases and quoted bibliography/venue fragments."""
    lower = phrase.lower()
    if any(filler in lower for filler in GENERIC_FILLER_PHRASES):
        return False
    if "\u201d" in phrase or "\u201c" in phrase or QUOTED_REF_TITLE_RE.search(phrase):
        return False
    if BIB_METADATA_RE.search(phrase):
        return False
    return len(extract_meaningful_tokens(phrase)) >= 3


def keyword_query(text: str, maximum_words: int = 10) -> str:
    """Create a stable keyword query preserving original in-sentence word order."""
    terms = re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", text.lower())
    unique: list[str] = []
    for term in terms:
        if term not in ACADEMIC_STOPWORDS and term not in unique:
            unique.append(term)
        if len(unique) == maximum_words:
            break
    return " ".join(unique)


def generate_queries(passage: dict, maximum_queries: int = 2) -> list[str]:
    """Produce bounded search queries for one passage (compatible with existing callers)."""
    text = str(passage.get("text", "")).strip()
    clean = re.sub(r"\s+", " ", text).strip().strip('"\u201c\u201d')
    if not clean:
        return []

    queries: list[str] = []
    natural = _clean_text(clean, 140)
    if natural:
        queries.append(natural)

    words = clean.split()
    if len(words) >= 6 and maximum_queries > len(queries):
        phrase = " ".join(words[: min(8, len(words))])
        queries.append(f'"{phrase}"')

    if len(queries) < maximum_queries:
        kw = keyword_query(clean)
        if kw and kw not in queries:
            queries.append(kw)

    return queries[:maximum_queries]


def _distinctiveness_score(text: str, doc_freq: Counter[str]) -> float:
    """Rank passages by rare technical vocabulary, acronyms, and non-boilerplate content."""
    if is_generic_boilerplate(text) or classify_academic_noise(text)["is_noise"]:
        return 0.0
    lower = text.lower()
    if any(filler in lower for filler in GENERIC_FILLER_PHRASES):
        return 0.0
    meaningful = extract_meaningful_tokens(text)
    if len(meaningful) < 5:
        return 0.0

    rarity_sum = sum(1.0 / max(1, doc_freq[tok]) for tok in set(meaningful))
    acronyms = len(re.findall(r"\b[A-Z]{2,}[A-Za-z0-9-]*\b", text))
    hyphenated = len(re.findall(r"\b[A-Za-z]+-[A-Za-z]+\b", text))
    length_bonus = min(1.5, len(meaningful) / 12.0)
    return rarity_sum + 0.6 * acronyms + 0.4 * hyphenated + length_bonus


def generate_diverse_document_queries(
    passages: list[dict],
    maximum_queries: int = 8,
) -> list[dict]:
    """Select distinctive non-reference passages and emit diverse, ordered search queries."""
    if not passages or maximum_queries <= 0:
        return []

    doc_freq: Counter[str] = Counter()
    passage_tokens: list[set[str]] = []
    for p in passages:
        toks = set(extract_meaningful_tokens(str(p.get("text", ""))))
        passage_tokens.append(toks)
        for tok in toks:
            doc_freq[tok] += 1

    scored_indices = sorted(
        range(len(passages)),
        key=lambda i: _distinctiveness_score(str(passages[i].get("text", "")), doc_freq),
        reverse=True,
    )

    selected_token_sets: list[set[str]] = []
    queries_out: list[dict] = []
    seen_queries: set[str] = set()

    for idx in scored_indices:
        if len(queries_out) >= maximum_queries:
            break
        passage = passages[idx]
        text = re.sub(r"\s+", " ", str(passage.get("text", ""))).strip().strip('"\u201c\u201d')
        toks = passage_tokens[idx]
        if (
            len(toks) < 5
            or is_generic_boilerplate(text)
            or classify_academic_noise(text)["is_noise"]
            or any(filler in text.lower() for filler in GENERIC_FILLER_PHRASES)
        ):
            continue

        # Avoid repeatedly searching nearly identical passages.
        if any(
            len(toks & prev) / max(1, len(toks | prev)) > 0.60
            for prev in selected_token_sets
        ):
            continue
        selected_token_sets.append(toks)

        pid = int(passage.get("passage_id", idx + 1))

        # Strategy A: Ordered technical phrase query (preserves word order).
        ordered_kw = keyword_query(text, maximum_words=9)
        if ordered_kw and _is_query_worthy_phrase(ordered_kw) and ordered_kw.lower() not in seen_queries:
            seen_queries.add(ordered_kw.lower())
            queries_out.append({"passage_id": pid, "query": ordered_kw, "strategy": "technical_keywords"})

        if len(queries_out) >= maximum_queries:
            break

        # Strategy B: Distinctive quoted 7-word phrase from the richest non-filler clause.
        words = text.split()
        if len(words) >= 7:
            best_phrase = ""
            best_score = -1.0
            for s in range(0, len(words) - 6):
                window_str = " ".join(words[s : s + 7]).strip('"\u201c\u201d,.;:')
                if not _is_query_worthy_phrase(window_str):
                    continue
                w_toks = extract_meaningful_tokens(window_str)
                sc = sum(1.0 / max(1, doc_freq[t]) for t in set(w_toks))
                if sc > best_score:
                    best_score = sc
                    best_phrase = window_str
            if best_phrase:
                quoted = f'"{best_phrase}"'
                if quoted.lower() not in seen_queries:
                    seen_queries.add(quoted.lower())
                    queries_out.append({"passage_id": pid, "query": quoted, "strategy": "distinctive_phrase"})

    return queries_out[:maximum_queries]

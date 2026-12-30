"""Deterministic academic-document noise, citation, caption, DOI, and licence filters."""

from __future__ import annotations

import re


DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b", re.IGNORECASE)
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
BRACKET_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]")
AUTHOR_YEAR_CITATION_RE = re.compile(
    r"\(\s*[A-Z][A-Za-z-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z-]+|\s+et\s+al\.?)?,?\s*\d{4}[a-z]?\s*\)"
)

REFERENCE_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:references|bibliography|works\s+cited|literature\s+cited)\s*:?$",
    re.IGNORECASE,
)
BIB_ENTRY_RE = re.compile(r"^(?:\[\d+\]|\d+\.\s+[A-Z][a-z]+,)", re.IGNORECASE)
QUOTED_REF_TITLE_RE = re.compile(
    r'["\u201c][^\u201d"]{12,}["\u201d][,.;]?\s+[A-Z][A-Za-z&]+',
)
BIB_METADATA_RE = re.compile(
    r"\b(?:vol\.|no\.|pp\.|pages\s+\d+|isbn|issn|arxiv:\d+|proceedings\s+of|ieee\s+trans|expert\s+systems|journal\s+of)\b",
    re.IGNORECASE,
)
CAPTION_PREFIX_RE = re.compile(
    r"^(?:fig(?:ure)?|table|tab\.?)\s*[ivx\d]+(?:\.\d+)?\s*[:.\-–]?\s*",
    re.IGNORECASE,
)
PAGE_NUMBER_RE = re.compile(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\d{1,4})$", re.IGNORECASE)

COPYRIGHT_PHRASES = (
    "all rights reserved",
    "copyright (c)",
    "copyright ©",
    "authorized licensed use limited to",
    "personal use is permitted, but republication",
    "ieee xplore",
    "springer nature",
    "elsevier b.v.",
    "john wiley & sons",
    "acm inc.",
)

CC_LICENSE_PHRASES = (
    "creative commons",
    "creativecommons.org/licenses",
    "cc by ",
    "cc-by",
    "open access article distributed under the terms",
    "terms of the creative commons attribution",
    "licensed under a creative commons",
)


def strip_non_content_markers(text: str) -> str:
    """Remove DOIs, URLs, and inline citation markers for clean lexical/semantic scoring.

    Original display text is always preserved separately.
    """
    cleaned = DOI_RE.sub(" ", text)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = BRACKET_CITATION_RE.sub(" ", cleaned)
    cleaned = AUTHOR_YEAR_CITATION_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def is_reference_heading(text: str) -> bool:
    return bool(REFERENCE_HEADING_RE.match(" ".join(text.split()).strip()))


def classify_academic_noise(text: str, in_references_section: bool = False) -> dict:
    """Identify non-plagiarism academic boilerplate, citations, captions, DOIs, and licences."""
    clean = " ".join(text.split()).strip()
    lower = clean.lower()

    if not clean:
        return {"is_noise": True, "reason": "empty"}

    if PAGE_NUMBER_RE.match(clean):
        return {"is_noise": True, "reason": "page_number"}

    if any(phrase in lower for phrase in CC_LICENSE_PHRASES):
        return {"is_noise": True, "reason": "creative_commons_license"}

    if "©" in clean or any(phrase in lower for phrase in COPYRIGHT_PHRASES):
        return {"is_noise": True, "reason": "copyright_notice"}

    if is_reference_heading(clean):
        return {"is_noise": True, "reason": "reference_heading"}

    if in_references_section:
        return {"is_noise": True, "reason": "bibliography_entry"}

    # Standalone bibliography entry or quoted reference title even without leading [n]
    if BIB_ENTRY_RE.match(clean) and re.search(r"\b(?:19|20)\d{2}\b", clean):
        return {"is_noise": True, "reason": "bibliography_entry"}
    if QUOTED_REF_TITLE_RE.search(clean) and (BIB_METADATA_RE.search(clean) or "," in clean or "\u201d" in clean):
        return {"is_noise": True, "reason": "bibliography_entry"}
    if BIB_METADATA_RE.search(clean) and re.search(r"\b(?:19|20)\d{2}\b", clean) and len(clean.split()) <= 30:
        return {"is_noise": True, "reason": "bibliography_entry"}

    # Pure DOI or URL line
    stripped_ids = DOI_RE.sub("", URL_RE.sub("", clean)).strip(" .,:;-()[]")
    if len(stripped_ids) < 12 and (DOI_RE.search(clean) or URL_RE.search(clean)):
        return {"is_noise": True, "reason": "doi_or_url"}

    # Standalone "Fig." / "Table 1" or short caption label
    if re.fullmatch(r"(?:fig\.?|figure|table|tab\.?|eq\.?)\s*[ivx\d]*\.?", lower):
        return {"is_noise": True, "reason": "figure_or_table_label"}

    caption_match = CAPTION_PREFIX_RE.match(clean)
    if caption_match:
        remainder = clean[caption_match.end() :].strip()
        if len(remainder.split()) < 10:
            return {"is_noise": True, "reason": "figure_or_table_caption"}

    # Strip inline citations/DOIs/URLs and check if meaningful prose remains
    prose = strip_non_content_markers(clean)
    words = re.findall(r"[A-Za-z]{2,}", prose)
    if len(words) < 4:
        return {"is_noise": True, "reason": "insufficient_prose"}

    return {"is_noise": False, "reason": None}

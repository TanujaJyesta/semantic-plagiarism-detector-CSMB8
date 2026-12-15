"""Text normalization helpers for lexical TF-IDF comparison while preserving display text."""

from __future__ import annotations

import re

from backend.services.academic_filter import strip_non_content_markers


def normalize_for_tfidf(text: str) -> str:
    """Normalize text for TF-IDF processing, stripping DOIs/URLs/citations while keeping display text."""
    text = strip_non_content_markers(text)
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_sentences(sentences: list[dict]) -> list[dict]:
    """Attach normalized `tfidf_text` to sentence records while keeping original text."""
    prepared_sentences = []
    for sentence in sentences:
        original_text = sentence["text"]
        prepared_sentences.append({
            "sentence_id": sentence["sentence_id"],
            "page_number": sentence["page_number"],
            "text": original_text,
            "tfidf_text": normalize_for_tfidf(original_text),
        })
    return prepared_sentences


def prepare_text_passages(passages: list[dict]) -> list[dict]:
    """Attach `tfidf_text` to arbitrary structured passage records."""
    prepared = []
    for passage in passages:
        item = passage.copy()
        item["tfidf_text"] = normalize_for_tfidf(str(item.get("text", "")))
        prepared.append(item)
    return prepared

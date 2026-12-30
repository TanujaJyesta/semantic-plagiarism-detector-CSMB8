"""Owner-scoped analysis history persistence (Supabase cloud or in-memory fallback).

Never writes a local SQLite database or stores raw uploaded/extracted webpage contents.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone

from backend.database.database import DEFAULT_OWNER_ID, get_history_backend


def derive_owner_id(raw_token: str | None) -> str:
    """Hash a caller-supplied user token into owner_id, or generate a unique ephemeral ID."""
    cleaned = (raw_token or "").strip()
    if not cleaned:
        return hashlib.sha256(f"ephemeral:{uuid.uuid4().hex}".encode("utf-8")).hexdigest()[:32]
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:32]


def _build_compact_record(result: dict) -> dict:
    summary = dict(result["summary"])
    reference_filename = result.get("reference_filename")

    compact_sources = [
        {
            "title": source.get("title", "Retrieved source"),
            "url": source.get("url") or "",
            "retrieval_status": source.get("retrieval_status", "unknown"),
            "extractor": source.get("extractor"),
            "content_hash": source.get("content_hash", ""),
            "error": source.get("error"),
            "search_score": source.get("search_score", 0.0),
        }
        for source in result.get("sources", [])
    ]

    compact_matches = []
    for match in result.get("matches", []):
        similarity = match.get("similarity", {})
        detection = match.get("detection", {})
        polarity = match.get("polarity_conflict", {})
        source = match.get("source", {})
        compact_matches.append({
            "source_sentence_id": match.get("source_position"),
            "submitted_sentence_id": match.get("position"),
            "source_page": None,
            "submitted_page": match.get("page"),
            "page": match.get("page"),
            "source_text": match.get("matched_passage", ""),
            "submitted_text": match.get("submitted_passage", ""),
            "submitted_passage": match.get("submitted_passage", ""),
            "matched_span_text": match.get("matched_span_text") or match.get("submitted_passage", ""),
            "matched_passage": match.get("matched_passage", ""),
            "char_start": match.get("char_start"),
            "char_end": match.get("char_end"),
            "merged_window_count": match.get("merged_window_count", 1),
            "granularity": match.get("granularity", "paragraph"),
            "source": {
                "title": source.get("title") or "Retrieved source",
                "url": source.get("url") or "",
            },
            "tfidf_score": similarity.get("tfidf", 0.0),
            "sbert_score": similarity.get("sbert", 0.0),
            "similarity": {
                "tfidf": similarity.get("tfidf", 0.0),
                "containment": similarity.get("containment", 0.0),
                "sbert": similarity.get("sbert", 0.0),
                "combined": similarity.get("combined", 0.0),
            },
            "detection": dict(detection),
            "match_type": match.get("match_type", "low_similarity"),
            "paraphrase_level": match.get("paraphrase_level", match.get("match_type")),
            "risk": match.get("risk", "no_strong_evidence"),
            "matched_terms": list(match.get("matched_terms", [])),
            "highlight_spans": dict(match.get("highlight_spans") or {}),
            "polarity_conflict": {
                "has_conflict": bool(polarity.get("has_conflict", False)),
                "reason": polarity.get("reason") or "",
            },
            "explanation": match.get("explanation", ""),
        })

    return {
        "analysis_uuid": result.get("analysis_uuid"),
        "document_sha256": result.get("document_sha256"),
        "source_document": reference_filename or "Public Web Sources",
        "submitted_document": result["filename"],
        "filename": result["filename"],
        "reference_filename": reference_filename,
        "status": result["status"],
        "source_sentence_count": summary.get("total_passages", 0),
        "submitted_sentence_count": summary.get("total_passages", 0),
        "matched_sentence_count": summary.get("suspicious_matches", 0),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "warnings": list(result.get("warnings", [])),
        "sources": compact_sources,
        "matches": compact_matches,
    }


def save_analysis_to_database(result: dict, owner_id: str | None = None) -> int:
    """Save a legacy two-document comparison result to the active history backend."""
    resolved_owner = owner_id if owner_id else DEFAULT_OWNER_ID
    store, _mode, _persistent = get_history_backend()
    record = {
        "source_document": result["source_document"],
        "submitted_document": result["submitted_document"],
        "filename": result.get("filename") or result["submitted_document"],
        "reference_filename": result.get("reference_filename") or result["source_document"],
        "status": result.get("status", "completed"),
        "source_sentence_count": result["source_sentence_count"],
        "submitted_sentence_count": result["submitted_sentence_count"],
        "matched_sentence_count": result["matched_sentence_count"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_passages": result["submitted_sentence_count"],
            "searched_passages": result["submitted_sentence_count"],
            "sources_found": 1,
            "sources_fetched": 1,
            "sources_retrieved": 1,
            "sources_readable": 1,
            "unique_source_documents": 1 if result["matches"] else 0,
            "candidate_matches": len(result["matches"]),
            "suspicious_matches": len(result["matches"]),
            "confirmed_aligned_passages": len(result["matches"]),
            "highest_similarity": 0.0,
            "overall_risk": "no_strong_evidence",
            "detection_method": "legacy_two_document",
            "model_name": "all-MiniLM-L6-v2",
            "alpha": 0.60,
            "threshold": 0.50,
        },
        "warnings": [],
        "sources": [],
        "matches": [dict(match) for match in result["matches"]],
    }
    return store.save(record, owner_id=resolved_owner)


def save_web_analysis_with_meta(
    result: dict, owner_id: str | None = None
) -> tuple[int, str, bool]:
    """Save a compact analysis report and return `(analysis_id, storage_mode, is_persistent)`."""
    resolved_owner = owner_id if owner_id else DEFAULT_OWNER_ID
    store, storage_mode, is_persistent = get_history_backend()
    record = _build_compact_record(result)
    analysis_id = store.save(record, owner_id=resolved_owner)
    return analysis_id, storage_mode, is_persistent


def save_web_analysis_to_database(result: dict, owner_id: str | None = None) -> int:
    """Backward-compatible wrapper returning only the saved analysis ID."""
    analysis_id, _mode, _persistent = save_web_analysis_with_meta(result, owner_id=owner_id)
    return analysis_id

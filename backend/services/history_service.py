"""Owner-scoped analysis history retrieval and cleanup (cloud Supabase or in-memory fallback)."""

from __future__ import annotations

from backend.database.database import DEFAULT_OWNER_ID, get_history_backend


def get_all_analyses(owner_id: str = DEFAULT_OWNER_ID) -> list[dict]:
    """Retrieve summary metadata for one owner's analyses, newest first."""
    store, _mode, _persistent = get_history_backend()
    results = []
    for record in store.list_all(owner_id=owner_id):
        summary = record.get("summary", {})
        results.append({
            "id": record["id"],
            "source_document": record.get("source_document"),
            "submitted_document": record.get("submitted_document"),
            "filename": record.get("filename") or record.get("submitted_document"),
            "document_sha256": record.get("document_sha256"),
            "analysis_uuid": record.get("analysis_uuid"),
            "reference_filename": record.get("reference_filename"),
            "status": record.get("status", "completed"),
            "detection_method": summary.get("detection_method", "hybrid_minilm"),
            "highest_similarity": summary.get("highest_similarity", 0.0),
            "suspicious_matches": summary.get("suspicious_matches", 0),
            "sources_found": summary.get("sources_found", 0),
            "overall_risk": summary.get("overall_risk", "no_strong_evidence"),
            "source_sentence_count": record.get("source_sentence_count", 0),
            "submitted_sentence_count": record.get("submitted_sentence_count", 0),
            "matched_sentence_count": record.get("matched_sentence_count", 0),
            "created_at": record.get("created_at"),
        })
    return results


def get_analysis_by_id(analysis_id: int, owner_id: str = DEFAULT_OWNER_ID) -> dict | None:
    """Retrieve one owner-scoped analysis record in the same structure as `/api/analyze`."""
    store, _mode, _persistent = get_history_backend()
    return store.get(analysis_id, owner_id=owner_id)


def clear_all_analyses(owner_id: str = DEFAULT_OWNER_ID) -> bool:
    """Clear all history entries belonging to one owner."""
    store, _mode, _persistent = get_history_backend()
    store.clear(owner_id=owner_id)
    return True


def delete_analysis_by_id(analysis_id: int, owner_id: str = DEFAULT_OWNER_ID) -> bool:
    """Delete a single history entry belonging to one owner."""
    store, _mode, _persistent = get_history_backend()
    return store.delete(analysis_id, owner_id=owner_id)


def get_history_storage_info() -> dict:
    """Describe the active history storage mode without exposing credentials."""
    _store, mode, is_persistent = get_history_backend()
    return {
        "storage": mode,
        "persistent": is_persistent,
        "local_database": "disabled",
    }

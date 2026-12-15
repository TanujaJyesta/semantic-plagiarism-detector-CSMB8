"""History retrieval and cleanup helpers aligned with the live API payload."""

from __future__ import annotations

import json

from backend.database.database import SessionLocal
from backend.database.models import Analysis


def get_all_analyses() -> list[dict]:
    """Retrieve summary metadata for all saved plagiarism analyses, newest first."""
    db = SessionLocal()
    try:
        analyses = db.query(Analysis).order_by(Analysis.created_at.desc()).all()
        results = []
        for analysis in analyses:
            results.append({
                "id": analysis.id,
                "source_document": analysis.source_document,
                "submitted_document": analysis.submitted_document,
                "filename": analysis.filename or analysis.submitted_document,
                "document_sha256": analysis.document_sha256,
                "analysis_uuid": analysis.analysis_uuid,
                "reference_filename": analysis.reference_filename,
                "status": analysis.status,
                "detection_method": analysis.detection_method or "hybrid_minilm",
                "highest_similarity": analysis.highest_similarity or 0.0,
                "suspicious_matches": analysis.suspicious_match_count,
                "sources_found": analysis.source_count,
                "overall_risk": analysis.overall_risk,
                "source_sentence_count": analysis.source_sentence_count,
                "submitted_sentence_count": analysis.submitted_sentence_count,
                "matched_sentence_count": analysis.matched_sentence_count,
                "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
            })
        return results
    finally:
        db.close()


def _parse_terms(raw_json: str | None) -> list[str]:
    if not raw_json:
        return []
    try:
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, list) else []
    except ValueError:
        return []


def get_analysis_by_id(analysis_id: int) -> dict | None:
    """Retrieve one analysis and its matches in the same structure as `/api/analyze`."""
    db = SessionLocal()
    try:
        analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
        if analysis is None:
            return None

        method = analysis.detection_method or "hybrid_minilm"
        model_name = analysis.model_name or "all-MiniLM-L6-v2"
        alpha = analysis.alpha if analysis.alpha is not None else 0.60
        threshold = analysis.detection_threshold if analysis.detection_threshold is not None else 0.50

        result = {
            "id": analysis.id,
            "analysis_uuid": analysis.analysis_uuid,
            "document_sha256": analysis.document_sha256,
            "source_document": analysis.source_document,
            "submitted_document": analysis.submitted_document,
            "filename": analysis.filename or analysis.submitted_document,
            "reference_filename": analysis.reference_filename,
            "status": analysis.status,
            "source_sentence_count": analysis.source_sentence_count,
            "submitted_sentence_count": analysis.submitted_sentence_count,
            "matched_sentence_count": analysis.matched_sentence_count,
            "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
            "summary": {
                "total_passages": analysis.total_passages,
                "searched_passages": analysis.searched_passages,
                "sources_found": analysis.source_count,
                "sources_fetched": analysis.retrieved_source_count,
                "sources_retrieved": analysis.retrieved_source_count,
                "sources_readable": analysis.readable_source_count or analysis.retrieved_source_count,
                "unique_source_documents": analysis.unique_source_count or 0,
                "candidate_matches": analysis.candidate_match_count or analysis.suspicious_match_count,
                "suspicious_matches": analysis.suspicious_match_count,
                "confirmed_aligned_passages": analysis.merged_match_count or analysis.suspicious_match_count,
                "highest_similarity": analysis.highest_similarity or 0.0,
                "overall_risk": analysis.overall_risk,
                "detection_method": method,
                "model_name": model_name,
                "alpha": alpha,
                "threshold": threshold,
            },
            "warnings": [analysis.error_message] if analysis.error_message else [],
            "matches": [],
            "sources": [
                {
                    "title": source.title,
                    "url": source.url,
                    "retrieval_status": source.retrieval_status,
                    "error": source.error_message,
                    "search_score": source.search_score,
                }
                for source in analysis.sources
            ],
        }

        for match in analysis.matches:
            m_alpha = match.alpha if match.alpha is not None else alpha
            m_threshold = match.detection_threshold if match.detection_threshold is not None else threshold
            result["matches"].append({
                "source_sentence_id": match.source_sentence_id,
                "submitted_sentence_id": match.submitted_sentence_id,
                "source_page": match.source_page,
                "submitted_page": match.submitted_page,
                "source_text": match.source_text,
                "submitted_text": match.submitted_text,
                "tfidf_score": match.tfidf_score,
                "sbert_score": match.sbert_score,
                "match_type": match.match_type,
                "paraphrase_level": match.paraphrase_level or match.match_type,
                "explanation": match.explanation,
                "page": match.page_number or match.submitted_page,
                "source": {
                    "title": match.source_title or "Retrieved source",
                    "url": match.source_url,
                },
                "submitted_passage": match.submitted_text,
                "matched_span_text": match.matched_span_text or match.submitted_text,
                "char_start": match.char_start,
                "char_end": match.char_end,
                "merged_window_count": match.merged_window_count or 1,
                "granularity": match.granularity_level or "paragraph",
                "matched_passage": match.source_text,
                "similarity": {
                    "tfidf": match.tfidf_score,
                    "containment": match.containment_score or 0.0,
                    "sbert": match.sbert_score,
                    "combined": match.combined_score,
                },
                "detection": {
                    "method": method,
                    "model": model_name,
                    "alpha": m_alpha,
                    "threshold": m_threshold,
                    "passed_threshold": bool((match.combined_score or 0.0) >= m_threshold and not match.polarity_conflict),
                },
                "matched_terms": _parse_terms(match.matched_terms_json),
                "polarity_conflict": {
                    "has_conflict": bool(match.polarity_conflict),
                    "reason": match.polarity_reason or "",
                },
                "risk": match.risk_level,
            })

        return result
    finally:
        db.close()


def clear_all_analyses() -> bool:
    """Delete all stored analyses and cascading match/source records."""
    db = SessionLocal()
    try:
        for analysis in db.query(Analysis).all():
            db.delete(analysis)
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def delete_analysis_by_id(analysis_id: int) -> bool:
    """Delete a single analysis and its related records by ID."""
    db = SessionLocal()
    try:
        analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
        if not analysis:
            return False
        db.delete(analysis)
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

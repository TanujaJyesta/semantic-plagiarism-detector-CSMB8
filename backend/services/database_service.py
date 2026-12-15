"""Database persistence helpers for web-evidence and baseline two-document analyses."""

from __future__ import annotations

import json

from backend.database.database import SessionLocal
from backend.database.models import Analysis, MatchResult, SourceRecord


def save_analysis_to_database(result: dict) -> int:
    """Persist legacy two-document comparison results into SQLite."""
    db = SessionLocal()
    try:
        analysis = Analysis(
            source_document=result["source_document"],
            submitted_document=result["submitted_document"],
            source_sentence_count=result["source_sentence_count"],
            submitted_sentence_count=result["submitted_sentence_count"],
            matched_sentence_count=result["matched_sentence_count"],
        )
        db.add(analysis)
        db.flush()

        for match in result["matches"]:
            db.add(MatchResult(
                analysis_id=analysis.id,
                source_sentence_id=match["source_sentence_id"],
                submitted_sentence_id=match["submitted_sentence_id"],
                source_page=match.get("source_page"),
                submitted_page=match.get("submitted_page"),
                source_text=match["source_text"],
                submitted_text=match["submitted_text"],
                tfidf_score=match["tfidf_score"],
                sbert_score=match["sbert_score"],
                match_type=match["match_type"],
                explanation=match["explanation"],
            ))
        db.commit()
        return analysis.id
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def save_web_analysis_to_database(result: dict) -> int:
    """Persist a one-document or reference-pair explainable report into SQLite."""
    db = SessionLocal()
    try:
        summary = result["summary"]
        reference_filename = result.get("reference_filename")
        analysis = Analysis(
            filename=result["filename"],
            document_sha256=result.get("document_sha256"),
            analysis_uuid=result.get("analysis_uuid"),
            reference_filename=reference_filename,
            source_document=reference_filename or "Public Web Sources",
            submitted_document=result["filename"],
            status=result["status"],
            total_passages=summary["total_passages"],
            searched_passages=summary["searched_passages"],
            source_count=summary["sources_found"],
            retrieved_source_count=summary["sources_retrieved"],
            readable_source_count=summary.get("sources_readable", summary["sources_retrieved"]),
            unique_source_count=summary.get("unique_source_documents", 0),
            candidate_match_count=summary.get("candidate_matches", summary["suspicious_matches"]),
            merged_match_count=summary.get("confirmed_aligned_passages", summary["suspicious_matches"]),
            suspicious_match_count=summary["suspicious_matches"],
            highest_similarity=summary.get("highest_similarity", 0.0),
            overall_risk=summary["overall_risk"],
            detection_method=summary.get("detection_method", "hybrid_minilm"),
            model_name=summary.get("model_name", "all-MiniLM-L6-v2"),
            alpha=summary.get("alpha", 0.60),
            detection_threshold=summary.get("threshold", 0.50),
            error_message="; ".join(result.get("warnings", [])) or None,
            source_sentence_count=summary["total_passages"],
            submitted_sentence_count=summary["total_passages"],
            matched_sentence_count=summary["suspicious_matches"],
        )
        db.add(analysis)
        db.flush()

        for source in result.get("sources", []):
            db.add(SourceRecord(
                analysis_id=analysis.id,
                title=source["title"],
                url=source.get("url") or "",
                retrieval_status=source["retrieval_status"],
                error_message=source.get("error"),
                search_score=source.get("search_score", 0.0),
            ))

        for match in result.get("matches", []):
            similarity = match["similarity"]
            detection = match.get("detection", {})
            polarity = match.get("polarity_conflict", {})
            db.add(MatchResult(
                analysis_id=analysis.id,
                source_sentence_id=match.get("source_position"),
                submitted_sentence_id=match.get("position"),
                source_page=None,
                submitted_page=match.get("page"),
                page_number=match.get("page"),
                source_text=match["matched_passage"],
                submitted_text=match["submitted_passage"],
                matched_span_text=match.get("matched_span_text"),
                char_start=match.get("char_start"),
                char_end=match.get("char_end"),
                source_title=match["source"]["title"],
                source_url=match["source"].get("url") or "",
                tfidf_score=similarity["tfidf"],
                sbert_score=similarity["sbert"],
                containment_score=similarity.get("containment", 0.0),
                merged_window_count=match.get("merged_window_count", 1),
                granularity_level=match.get("granularity"),
                combined_score=similarity["combined"],
                alpha=detection.get("alpha", summary.get("alpha", 0.60)),
                detection_threshold=detection.get("threshold", summary.get("threshold", 0.50)),
                match_type=match["match_type"],
                paraphrase_level=match.get("paraphrase_level"),
                risk_level=match["risk"],
                matched_terms_json=json.dumps(match.get("matched_terms", [])),
                polarity_conflict=bool(polarity.get("has_conflict", False)),
                polarity_reason=polarity.get("reason") or None,
                explanation=match["explanation"],
            ))
        db.commit()
        return analysis.id
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

"""Combine retrieval, similarity, academic filtering, polarity, and explainability."""

from __future__ import annotations

from backend.config import Settings
from backend.services.academic_filter import classify_academic_noise
from backend.services.explanation import create_evidence_explanation
from backend.services.highlighter import compute_aligned_highlight_spans
from backend.services.nlp_utils import detect_polarity_conflict, extract_content_lemmas
from backend.services.plagiarism_detector import (
    classify_match,
    classify_paraphrase_level,
    classify_risk,
    compute_hybrid_score,
)
from backend.services.tfidf_model import (
    extract_distinctive_tokens,
    extract_meaningful_tokens,
    is_generic_boilerplate,
)


def analyze_evidence(
    student: dict,
    source: dict,
    tfidf_score: float,
    sbert_score: float,
    settings: Settings,
    containment_score: float = 0.0,
    shared_meaningful_tokens: int | None = None,
) -> dict:
    """Create one transparent match record where displayed scores reproduce H exactly."""
    semantic_weight, lexical_weight = settings.normalized_weights
    student_text = str(student["text"])
    source_text = str(source["text"])

    polarity = (
        detect_polarity_conflict(student_text, source_text)
        if settings.enable_negation_guard
        else {"has_conflict": False, "conflict_type": None, "reason": ""}
    )
    has_conflict = bool(polarity["has_conflict"])

    student_noise = classify_academic_noise(student_text)
    source_noise = classify_academic_noise(source_text)
    is_noise = (
        student_noise["is_noise"]
        or source_noise["is_noise"]
        or is_generic_boilerplate(student_text)
        or is_generic_boilerplate(source_text)
    )

    s_meaningful = set(extract_meaningful_tokens(student_text))
    r_meaningful = set(extract_meaningful_tokens(source_text))
    if shared_meaningful_tokens is None:
        shared_meaningful_tokens = len(s_meaningful & r_meaningful)

    s_distinct = set(extract_distinctive_tokens(student_text))
    r_distinct = set(extract_distinctive_tokens(source_text))
    shared_distinctive = len(s_distinct & r_distinct)

    # Require genuine informational content in both passages (never match "Fig." or "Cosine Similarity").
    min_req = max(3, settings.min_meaningful_tokens)
    too_short_or_empty = len(s_meaningful) < 4 or len(r_meaningful) < 4
    # For pure lexical/direct matches, require sufficient shared meaningful tokens;
    # for semantic paraphrases, allow low lexical overlap when both passages have rich prose (>= 5 tokens each).
    insufficient_for_lexical = (
        shared_meaningful_tokens < min_req and sbert_score < settings.sbert_semantic_threshold
    )
    low_information = is_noise or too_short_or_empty or insufficient_for_lexical

    # Generic terminology alone (e.g. "cosine similarity" + "machine learning") must not flag plagiarism.
    shared_generic = max(0, shared_meaningful_tokens - shared_distinctive)
    generic_only = (
        not low_information
        and shared_distinctive < 2
        and shared_generic >= 3
        and not (tfidf_score >= 0.75 and sbert_score >= 0.88)
    )

    raw_combined, combined = compute_hybrid_score(
        tfidf_score, sbert_score, settings, polarity_conflict=has_conflict
    )
    threshold = settings.detection_threshold

    student_lemmas = set(extract_content_lemmas(student_text))
    source_lemmas = set(extract_content_lemmas(source_text))
    matched_terms = sorted(student_lemmas & source_lemmas)

    match_type = classify_match(tfidf_score, sbert_score, settings, polarity_conflict=has_conflict)
    paraphrase_level = classify_paraphrase_level(
        tfidf_score, sbert_score, combined, settings, polarity_conflict=has_conflict
    )
    risk = classify_risk(
        combined,
        settings,
        polarity_conflict=has_conflict,
        low_information=low_information,
        generic_only=generic_only,
        shared_meaningful_tokens=shared_meaningful_tokens,
        sbert_score=sbert_score,
    )

    match = {
        # Always display the exact scored passage so scores and text correspond 1-to-1.
        "submitted_passage": student_text,
        "context_passage": student.get("parent_sentence_text"),
        "matched_span_text": student_text,
        "char_start": student.get("char_start"),
        "char_end": student.get("char_end"),
        "page": student.get("page"),
        "position": student.get("position"),
        "sentence_ids": student.get("sentence_ids", [student.get("position")]),
        "granularity": student.get("granularity", "paragraph"),
        "merged_window_count": 1,
        "source": {"title": source["title"], "url": source["url"]},
        "matched_passage": source_text,
        "source_position": source.get("position"),
        "similarity": {
            "tfidf": round(float(tfidf_score), 4),
            "containment": round(float(containment_score), 4),
            "sbert": round(float(sbert_score), 4),
            "combined": round(float(combined), 4),
            "raw_combined": round(float(raw_combined), 4),
        },
        "detection": {
            "method": settings.detection_method,
            "model": settings.active_sbert_model() or "tfidf_only",
            "alpha": round(float(semantic_weight), 4),
            "lexical_weight": round(float(lexical_weight), 4),
            "threshold": round(float(threshold), 4),
            "passed_threshold": bool(risk != "no_strong_evidence"),
            "low_information": low_information,
            "generic_only": generic_only,
        },
        "match_type": match_type,
        "paraphrase_level": paraphrase_level,
        "risk": risk,
        "polarity_conflict": polarity,
        "matched_terms": matched_terms,
        "highlight_spans": compute_aligned_highlight_spans(student_text, source_text),
        "search_relevance": round(float(source.get("search_score", 0.0)), 4),
    }
    match["explanation"] = create_evidence_explanation(match)
    return match

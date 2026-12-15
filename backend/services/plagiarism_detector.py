"""Plagiarism match-type, paraphrase-level, exact hybrid score, and risk classification."""

from __future__ import annotations

from backend.config import Settings


def classify_match(tfidf_score, sbert_score, settings=None, polarity_conflict: bool = False):
    """Classify a passage pair based on lexical, semantic, and polarity signals."""
    if polarity_conflict:
        return "semantic_contradiction"

    if settings is None:
        tfidf_high = 0.70
        sbert_high = 0.75
        tfidf_lexical = 0.70
    else:
        tfidf_high = settings.tfidf_direct_threshold
        sbert_high = settings.sbert_semantic_threshold
        tfidf_lexical = settings.tfidf_lexical_threshold

    if tfidf_score >= tfidf_high and sbert_score >= sbert_high:
        return "direct_match"
    if tfidf_score < tfidf_high and sbert_score >= sbert_high:
        return "semantic_match"
    if tfidf_score >= tfidf_lexical and sbert_score < sbert_high:
        return "lexical_overlap"
    return "low_similarity"


def detect_candidate_matches(comparison_results):
    """Classify all source-submitted sentence pairs for the two-document baseline."""
    detected_matches = []
    for result in comparison_results:
        match_type = classify_match(result["tfidf_score"], result["sbert_score"])
        result_with_classification = result.copy()
        result_with_classification["match_type"] = match_type
        detected_matches.append(result_with_classification)
    return detected_matches


def classify_paraphrase_level(
    tfidf_score: float,
    sbert_score: float,
    combined_score: float,
    settings: Settings,
    polarity_conflict: bool = False,
) -> str:
    """Categorize plagiarism intensity from exact copy to heavy paraphrasing."""
    if polarity_conflict:
        return "hard_negative_contradiction"
    if tfidf_score >= 0.85 and (sbert_score >= 0.85 or settings.detection_method == "tfidf_only"):
        return "exact_copying"
    if sbert_score >= 0.80 and tfidf_score >= 0.50:
        return "light_paraphrasing"
    if sbert_score >= 0.70 and tfidf_score >= 0.25:
        return "moderate_paraphrasing"
    if sbert_score >= 0.65 and tfidf_score < 0.25:
        return "heavy_paraphrasing"
    if combined_score >= settings.detection_threshold:
        return "similar_meaning_different_words"
    return "no_significant_similarity"


def compute_hybrid_score(
    tfidf_score: float,
    sbert_score: float,
    settings: Settings,
    polarity_conflict: bool = False,
) -> tuple[float, float]:
    """Compute exact H = alpha * M + (1 - alpha) * L and polarity-guarded score."""
    semantic_weight, lexical_weight = settings.normalized_weights
    raw_combined = semantic_weight * float(sbert_score) + lexical_weight * float(tfidf_score)
    if polarity_conflict and settings.enable_negation_guard:
        guarded = min(raw_combined, max(0.0, settings.detection_threshold - 0.15))
        return raw_combined, guarded
    return raw_combined, raw_combined


def classify_risk(
    combined_score: float,
    settings: Settings,
    polarity_conflict: bool = False,
    low_information: bool = False,
    generic_only: bool = False,
    shared_meaningful_tokens: int | None = None,
    sbert_score: float | None = None,
) -> str:
    """Return an evidence-oriented risk level without inflating low-information matches."""
    if polarity_conflict or low_information or generic_only:
        return "no_strong_evidence"

    if combined_score >= settings.combined_high_threshold:
        # Prevent short/low-token overlaps from inflating to highly_suspicious.
        if (
            shared_meaningful_tokens is not None
            and shared_meaningful_tokens < 6
            and (sbert_score is None or sbert_score < 0.88)
        ):
            return "likely_plagiarism"
        return "highly_suspicious"
    if combined_score >= settings.combined_likely_threshold:
        return "likely_plagiarism"
    if combined_score >= settings.combined_possible_threshold:
        return "possibly_similar"
    return "no_strong_evidence"

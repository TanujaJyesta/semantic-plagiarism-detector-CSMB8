"""Human-readable, evidence-based explanations for plagiarism comparisons."""

from __future__ import annotations


def generate_explanation(tfidf_score, sbert_score, match_type):
    """Generate a concise human-readable explanation for two-document baseline results."""
    tfidf_percentage = tfidf_score * 100
    sbert_percentage = sbert_score * 100

    if match_type == "direct_match":
        explanation = (
            "The submitted sentence has substantial lexical and semantic similarity "
            "with the source sentence."
        )
    elif match_type == "semantic_match":
        explanation = (
            "The submitted sentence conveys a meaning similar to the source sentence, "
            "although different words or sentence structures are used."
        )
    elif match_type == "lexical_overlap":
        explanation = (
            "The submitted sentence shares considerable word-level similarity with the "
            "source sentence, but its semantic similarity is comparatively lower."
        )
    elif match_type == "semantic_contradiction":
        explanation = (
            "High word overlap was observed, but a negation or polarity difference "
            "suggests contrasting meaning rather than plagiarism."
        )
    else:
        explanation = (
            "The submitted sentence shows relatively low similarity with the source sentence."
        )

    return {
        "tfidf_percentage": round(tfidf_percentage, 2),
        "sbert_percentage": round(sbert_percentage, 2),
        "explanation": explanation,
    }


def create_match_explanation(match_result):
    """Create a complete explainable record for a matched two-document sentence pair."""
    tfidf_score = match_result["tfidf_score"]
    sbert_score = match_result["sbert_score"]
    match_type = match_result["match_type"]
    explanation = generate_explanation(tfidf_score, sbert_score, match_type)

    return {
        "source_sentence_id": match_result["source_sentence_id"],
        "source_page": match_result.get("source_page"),
        "source_text": match_result["source_text"],
        "submitted_sentence_id": match_result["submitted_sentence_id"],
        "submitted_page": match_result.get("submitted_page"),
        "submitted_text": match_result["submitted_text"],
        "tfidf_score": round(tfidf_score, 4),
        "sbert_score": round(sbert_score, 4),
        "tfidf_percentage": explanation["tfidf_percentage"],
        "sbert_percentage": explanation["sbert_percentage"],
        "match_type": match_type,
        "explanation": explanation["explanation"],
    }


def create_evidence_explanation(match_result: dict) -> str:
    """Explain a match strictly from similarity scores, α weight, threshold, terms, and polarity."""
    match_type = match_result["match_type"]
    risk = match_result["risk"]
    sim = match_result["similarity"]
    tfidf = sim["tfidf"]
    sbert = sim["sbert"]
    combined = sim["combined"]
    detection = match_result.get("detection", {})
    alpha = detection.get("alpha", 0.60)
    threshold = detection.get("threshold", 0.50)
    method = detection.get("method", "hybrid_minilm")
    paraphrase_level = match_result.get("paraphrase_level", "").replace("_", " ")
    polarity = match_result.get("polarity_conflict", {})
    matched_terms = match_result.get("matched_terms", [])

    if polarity.get("has_conflict"):
        lead = (
            f"{polarity.get('reason')} Although raw surface similarity was "
            f"{sim.get('raw_combined', combined) * 100:.1f}%, the negation/polarity guard "
            "prevented a false plagiarism flag."
        )
    elif detection.get("low_information") or detection.get("generic_only"):
        lead = (
            "The passage was not flagged as suspicious because it contains insufficient "
            "distinctive content (generic domain terminology, short label, or citation/caption noise)."
        )
    elif match_type == "direct_match":
        lead = "Strong lexical and semantic correspondence was found with the retrieved source passage (exact or near-exact copying)."
    elif match_type == "semantic_match":
        lead = (
            f"Strong semantic correspondence was found ({paraphrase_level}) while lexical overlap "
            "was comparatively lower, indicating likely paraphrased wording."
        )
    elif match_type == "lexical_overlap":
        lead = "Substantial word-level overlap was found, while semantic similarity was comparatively lower."
    else:
        lead = "The retrieved source passage has limited automated similarity evidence."

    terms_note = (
        f" Shared key terms: {', '.join(matched_terms[:8])}."
        if matched_terms
        else ""
    )

    if method == "tfidf_only":
        score_note = (
            f"TF-IDF similarity is {tfidf * 100:.1f}%, SBERT similarity is {sbert * 100:.1f}% "
            f"(not active in TF-IDF-only mode), hybrid/final score is {combined * 100:.1f}% "
            f"against a threshold of {threshold * 100:.1f}%."
        )
    else:
        containment = sim.get("containment", 0.0)
        containment_note = (
            f" Asymmetric lexical containment is {containment * 100:.1f}%."
            if containment >= 0.50
            else ""
        )
        score_note = (
            f"TF-IDF similarity is {tfidf * 100:.1f}%, SBERT similarity is {sbert * 100:.1f}%, "
            f"and the combined score is {combined * 100:.1f}% "
            f"(H = {alpha:.2f}×SBERT + {1 - alpha:.2f}×TF-IDF vs threshold {threshold * 100:.1f}%)."
            f"{containment_note}"
        )

    return (
        f"{lead} {score_note}{terms_note} Automated risk assessment: {risk}. "
        "This is source evidence for review, not a definitive academic or legal judgment."
    )

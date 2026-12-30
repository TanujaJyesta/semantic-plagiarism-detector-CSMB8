"""Pairwise similarity orchestration, multi-granularity alignment, and span merging."""

from __future__ import annotations

import numpy as np

from backend.config import Settings
from backend.services.explanation import create_evidence_explanation
from backend.services.highlighter import compute_aligned_highlight_spans
from backend.services.preprocessing import prepare_text_passages
from backend.services.sbert_model import MODEL_NAME, calculate_sbert_similarity
from backend.services.tfidf_model import calculate_tfidf_similarity, compute_asymmetric_containment


def calculate_all_similarities(
    source_sentences,
    submitted_sentences,
    model_name: str = MODEL_NAME,
):
    """Calculate TF-IDF and SBERT similarity for every source-submitted pair."""
    tfidf_matrix = calculate_tfidf_similarity(source_sentences, submitted_sentences)
    sbert_matrix = calculate_sbert_similarity(
        source_sentences, submitted_sentences, model_name=model_name
    )

    comparison_results = []
    for i, source_sentence in enumerate(source_sentences):
        for j, submitted_sentence in enumerate(submitted_sentences):
            comparison_results.append({
                "source_sentence_id": source_sentence["sentence_id"],
                "source_page": source_sentence["page_number"],
                "source_text": source_sentence["text"],
                "submitted_sentence_id": submitted_sentence["sentence_id"],
                "submitted_page": submitted_sentence["page_number"],
                "submitted_text": submitted_sentence["text"],
                "tfidf_score": float(tfidf_matrix[i][j]),
                "sbert_score": float(sbert_matrix[i][j]),
            })
    return comparison_results


def calculate_top_source_matches(student_passages, source_passages, top_k, settings: Settings):
    """Batch-encode once per analysis and rank top-k source candidates per student unit."""
    from backend.services.evidence_analyzer import analyze_evidence

    if not student_passages or not source_passages:
        return []

    prepared_students = prepare_text_passages(student_passages)
    prepared_sources = prepare_text_passages(source_passages)

    tfidf_matrix = calculate_tfidf_similarity(prepared_sources, prepared_students)
    containment_matrix, shared_counts = compute_asymmetric_containment(
        prepared_sources, prepared_students, min_meaningful_tokens=settings.min_meaningful_tokens
    )

    active_model = settings.active_sbert_model()
    if active_model is None:
        sbert_matrix = np.zeros_like(tfidf_matrix)
    elif active_model == MODEL_NAME:
        sbert_matrix = calculate_sbert_similarity(prepared_sources, prepared_students)
    else:
        sbert_matrix = calculate_sbert_similarity(
            prepared_sources, prepared_students, model_name=active_model
        )

    semantic_weight, lexical_weight = settings.normalized_weights
    combined_matrix = semantic_weight * sbert_matrix + lexical_weight * tfidf_matrix

    matches = []
    for student_index, student in enumerate(student_passages):
        scores = combined_matrix[:, student_index]
        count = min(top_k, len(source_passages))
        candidate_indices = np.argsort(scores)[-count:][::-1]
        for source_index in candidate_indices:
            idx = int(source_index)
            match = analyze_evidence(
                student,
                source_passages[idx],
                float(tfidf_matrix[idx, student_index]),
                float(sbert_matrix[idx, student_index]),
                settings,
                containment_score=float(containment_matrix[idx, student_index]),
                shared_meaningful_tokens=int(shared_counts[idx, student_index]),
            )
            matches.append(match)
    return matches


def merge_adjacent_source_matches(matches: list[dict]) -> list[dict]:
    """Merge overlapping or adjacent flagged windows from the same source URL & page."""
    if len(matches) <= 1:
        return matches

    risk_order = {
        "no_strong_evidence": 0,
        "possibly_similar": 1,
        "likely_plagiarism": 2,
        "highly_suspicious": 3,
    }

    groups: dict[tuple[str, str, int], list[dict]] = {}
    for match in matches:
        src = match.get("source", {})
        key = (
            str(src.get("url") or ""),
            str(src.get("title") or ""),
            int(match.get("page") or 1),
        )
        groups.setdefault(key, []).append(match)

    merged_all: list[dict] = []
    for _key, group in groups.items():
        group.sort(
            key=lambda m: (
                m.get("char_start") if m.get("char_start") is not None else (m.get("position") or 0) * 1000,
                -(m["similarity"]["combined"]),
            )
        )

        current = dict(group[0])
        current_sids = set(current.get("sentence_ids") or [])

        for nxt in group[1:]:
            nxt_sids = set(nxt.get("sentence_ids") or [])
            c_start = current.get("char_start")
            c_end = current.get("char_end")
            n_start = nxt.get("char_start")
            n_end = nxt.get("char_end")

            spans_overlap = (
                c_start is not None
                and c_end is not None
                and n_start is not None
                and n_end is not None
                and n_start <= c_end + 25
            )
            sentences_overlap = bool(current_sids & nxt_sids)
            c_src_pos = current.get("source_position")
            n_src_pos = nxt.get("source_position")
            same_or_adjacent_source = (
                c_src_pos is None
                or n_src_pos is None
                or abs(int(c_src_pos) - int(n_src_pos)) <= 2
            )

            if (spans_overlap or sentences_overlap) and same_or_adjacent_source:
                current["merged_window_count"] = int(current.get("merged_window_count", 1)) + 1
                current_sids |= nxt_sids
                current["sentence_ids"] = sorted(current_sids)

                if c_start is not None and n_start is not None:
                    current["char_start"] = min(c_start, n_start)
                if c_end is not None and n_end is not None:
                    current["char_end"] = max(c_end, n_end)

                # Keep the stronger evidence record's passage, matched source, and scores aligned 1-to-1.
                if nxt["similarity"]["combined"] > current["similarity"]["combined"]:
                    current["submitted_passage"] = nxt["submitted_passage"]
                    current["matched_span_text"] = nxt.get("matched_span_text") or nxt["submitted_passage"]
                    current["matched_passage"] = nxt["matched_passage"]
                    current["source_position"] = nxt.get("source_position")
                    current["similarity"] = nxt["similarity"]
                    current["match_type"] = nxt["match_type"]
                    current["paraphrase_level"] = nxt["paraphrase_level"]
                    if risk_order.get(nxt["risk"], 0) > risk_order.get(current["risk"], 0):
                        current["risk"] = nxt["risk"]

                merged_terms = sorted(set(current.get("matched_terms", [])) | set(nxt.get("matched_terms", [])))
                current["matched_terms"] = merged_terms
                current["highlight_spans"] = compute_aligned_highlight_spans(
                    current["submitted_passage"], current["matched_passage"]
                )
                current["explanation"] = create_evidence_explanation(current)
            else:
                merged_all.append(current)
                current = dict(nxt)
                current_sids = set(current.get("sentence_ids") or [])

        merged_all.append(current)

    return sorted(merged_all, key=lambda item: item["similarity"]["combined"], reverse=True)

"""Document plagiarism analysis pipelines with multi-granularity alignment and isolation."""

from __future__ import annotations

import json
import logging
import uuid

from backend.config import Settings
from backend.services.document_processor import (
    build_overlapping_passages,
    build_subsentence_windows,
    process_document,
)
from backend.services.explanation import create_match_explanation
from backend.services.passage_matcher import find_best_matches
from backend.services.passage_selector import select_passages
from backend.services.plagiarism_detector import classify_match
from backend.services.preprocessing import prepare_sentences
from backend.services.similarity import (
    calculate_all_similarities,
    calculate_top_source_matches,
    merge_adjacent_source_matches,
)
from backend.services.source_processor import segment_sources
from backend.services.web_content import retrieve_sources
from backend.services.web_search import discover_sources
from backend.utils.file_validation import compute_file_sha256


LOGGER = logging.getLogger(__name__)


def analyze_documents(
    source_file,
    submitted_file,
    minimum_similarity=0.0,
):
    """Original two-document sentence-level comparison pipeline (research baseline)."""
    source_sentences = prepare_sentences(process_document(source_file))
    submitted_sentences = prepare_sentences(process_document(submitted_file))

    comparison_results = calculate_all_similarities(source_sentences, submitted_sentences)
    best_matches = find_best_matches(comparison_results, minimum_similarity=minimum_similarity)

    final_matches = []
    for match in best_matches:
        match_type = classify_match(match["tfidf_score"], match["sbert_score"])
        match["match_type"] = match_type
        final_matches.append(create_match_explanation(match))

    return {
        "source_document": source_file,
        "submitted_document": submitted_file,
        "source_sentence_count": len(source_sentences),
        "submitted_sentence_count": len(submitted_sentences),
        "matched_sentence_count": len(final_matches),
        "matches": final_matches,
    }


def save_analysis_result(result, output_file="results/final_analysis.json"):
    """Save complete analysis result as JSON."""
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)


def _overall_risk(matches: list[dict]) -> str:
    order = {
        "no_strong_evidence": 0,
        "possibly_similar": 1,
        "likely_plagiarism": 2,
        "highly_suspicious": 3,
    }
    return max(
        (match["risk"] for match in matches),
        key=lambda risk: order.get(risk, 0),
        default="no_strong_evidence",
    )


def _build_comparison_units(
    sentences: list[dict],
    settings: Settings,
    include_subwindows: bool = True,
    source_long_sentence_only: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Build multi-granularity units (paragraph, sentence, subsentence) excluding academic noise."""
    content_sentences = [s for s in sentences if not s.get("is_academic_noise", False)]
    if not content_sentences:
        content_sentences = sentences

    overlapping = build_overlapping_passages(
        content_sentences,
        window_size=settings.passage_window_size,
        stride=settings.passage_window_stride,
    )
    if include_subwindows:
        subwindows = build_subsentence_windows(
            content_sentences,
            window_words=settings.subwindow_words,
            stride_words=max(5, settings.subwindow_stride),
            min_sentence_words=15,
        )
    elif source_long_sentence_only:
        # Selective sub-windowing on very long source sentences (>= 20 words) so short
        # copied submitted sentences align accurately without bloating normal comparisons.
        subwindows = build_subsentence_windows(
            content_sentences,
            window_words=max(10, settings.subwindow_words),
            stride_words=max(4, settings.subwindow_stride),
            min_sentence_words=20,
        )
    else:
        subwindows = []

    units: list[dict] = []
    seen_keys: set[tuple[int, str]] = set()

    def _add(unit: dict) -> None:
        key = (int(unit.get("page") or unit.get("page_number") or 1), str(unit["text"]))
        if key not in seen_keys:
            seen_keys.add(key)
            units.append(unit)

    for item in overlapping:
        _add(item)

    for sent in content_sentences:
        _add({
            "passage_id": len(units) + 1,
            "position": sent["sentence_id"],
            "page": sent["page_number"],
            "page_number": sent["page_number"],
            "start_sentence_id": sent["sentence_id"],
            "end_sentence_id": sent["sentence_id"],
            "sentence_ids": [sent["sentence_id"]],
            "char_start": sent.get("char_start", 0),
            "char_end": sent.get("char_end", len(sent["text"])),
            "granularity": "sentence",
            "text": sent["text"],
        })

    for win in subwindows:
        _add(win)

    return overlapping, units


def _build_document_highlight_map(sentences: list[dict], evidence_matches: list[dict]) -> list[dict]:
    """Tag document sentences with their highest flagged risk and exact matched spans."""
    order = {
        "no_strong_evidence": 0,
        "possibly_similar": 1,
        "likely_plagiarism": 2,
        "highly_suspicious": 3,
    }
    sentence_flags: dict[int, dict] = {}
    for match in evidence_matches:
        risk = match.get("risk", "no_strong_evidence")
        span = match.get("matched_span_text") or match.get("submitted_passage")
        for sid in match.get("sentence_ids") or [match.get("position")]:
            if sid is None:
                continue
            prev = sentence_flags.get(int(sid))
            if prev is None or order.get(risk, 0) > order.get(prev["risk"], 0):
                sentence_flags[int(sid)] = {
                    "risk": risk,
                    "combined": match["similarity"]["combined"],
                    "source_title": match["source"]["title"],
                    "source_url": match["source"]["url"],
                    "matched_spans": [span] if span else [],
                }
            elif span and span not in prev["matched_spans"]:
                prev["matched_spans"].append(span)

    highlighted = []
    for sent in sentences:
        sid = sent["sentence_id"]
        flag = sentence_flags.get(sid)
        highlighted.append({
            "sentence_id": sid,
            "page_number": sent["page_number"],
            "char_start": sent.get("char_start"),
            "char_end": sent.get("char_end"),
            "text": sent["text"],
            "flagged": flag is not None,
            "risk": flag["risk"] if flag else "no_strong_evidence",
            "combined_score": flag["combined"] if flag else 0.0,
            "source_title": flag["source_title"] if flag else None,
            "source_url": flag["source_url"] if flag else None,
            "matched_spans": flag["matched_spans"] if flag else [],
        })
    return highlighted


def _log_analysis_audit(
    analysis_uuid: str,
    filename: str,
    document_sha256: str,
    telemetry: dict,
    merged_matches: list[dict],
) -> None:
    """Log non-sensitive provenance and cache audit information per analysis."""
    matched_sources = sorted({
        f"{m['source'].get('title', 'Unknown')} ({m['source'].get('url') or 'local'})"
        for m in merged_matches
    })
    LOGGER.info(
        "AnalysisAudit uuid=%s file=%s sha256=%s queries=%d providers=%s dedup_urls=%d "
        "fetched=%d matched_sources=%d final_matches=%d",
        analysis_uuid,
        filename,
        document_sha256[:12],
        len(telemetry.get("queries_generated", [])),
        ",".join(telemetry.get("providers_used", [])) or "none",
        telemetry.get("in_memory_dedup_urls", 0),
        len(telemetry.get("urls_fetched", [])),
        len(matched_sources),
        len(merged_matches),
    )


def analyze_web_document(document_path, filename, settings: Settings | None = None):
    """Run isolated one-document web retrieval and multi-granularity evidence analysis."""
    settings = settings or Settings.from_environment()
    analysis_uuid = str(uuid.uuid4())
    document_sha256 = compute_file_sha256(document_path)

    sentences = process_document(document_path)
    if not sentences:
        raise ValueError("The document did not contain extractable text.")

    overlapping_passages, comparison_units = _build_comparison_units(sentences, settings)
    search_passages = select_passages(overlapping_passages, maximum=settings.max_search_passages)
    if not search_passages:
        search_passages = select_passages(sentences, maximum=settings.max_search_passages)
    if not search_passages:
        raise ValueError("The document did not contain meaningful passages for analysis.")

    warnings: list[str] = []
    telemetry: dict = {
        "queries_generated": [],
        "providers_used": [],
        "adaptive_expanded": False,
        "in_memory_dedup_urls": 0,
        "raw_urls_by_provider": {},
        "urls_fetched": [],
        "content_hashes": {},
    }

    candidates = discover_sources(
        search_passages, settings, warnings_out=warnings, telemetry_out=telemetry
    )
    sources = []
    all_matches = []
    raw_evidence_matches = []
    merged_matches = []
    max_sim = 0.0
    readable_sources = 0

    if candidates:
        sources = retrieve_sources(candidates, settings, telemetry_out=telemetry)
        readable_sources = sum(1 for source in sources if source.success and source.text.strip())
        failed = [source for source in sources if not source.success]
        if failed:
            warnings.append(f"{len(failed)} source page(s) blocked automated access or could not be retrieved.")

        source_passages = segment_sources(
            sources, settings.max_source_passages_per_page, settings.max_source_text_chars
        )
        try:
            if source_passages:
                all_matches = calculate_top_source_matches(
                    comparison_units, source_passages, settings.top_k_source_matches, settings
                )
                raw_evidence_matches = [
                    match for match in all_matches if match["risk"] != "no_strong_evidence"
                ]
                merged_matches = merge_adjacent_source_matches(raw_evidence_matches)
                if all_matches:
                    max_sim = max(m["similarity"]["combined"] for m in all_matches)
            else:
                warnings.append("No readable source passages were available from retrieved pages.")
        finally:
            # Free temporary extracted webpage text immediately after analysis completion.
            source_passages.clear()
            for source in sources:
                source.text = ""
    else:
        warnings.append("No public source candidates were found for the selected passages.")

    all_matches_sorted = sorted(
        all_matches, key=lambda item: item["similarity"]["combined"], reverse=True
    )
    unique_matched_sources = {
        (m["source"].get("url") or m["source"].get("title") or "")
        for m in merged_matches
    }

    _log_analysis_audit(analysis_uuid, filename, document_sha256, telemetry, merged_matches)

    return {
        "analysis_uuid": analysis_uuid,
        "document_sha256": document_sha256,
        "filename": filename,
        "status": "completed_with_warnings" if warnings else "completed",
        "summary": {
            "total_passages": len(sentences),
            "overlapping_passages": len(overlapping_passages),
            "comparison_units": len(comparison_units),
            "searched_passages": len(search_passages),
            "sources_found": len(candidates),
            "sources_fetched": len(sources),
            "sources_retrieved": readable_sources,
            "sources_readable": readable_sources,
            "unique_source_documents": len(unique_matched_sources),
            "candidate_matches": len(raw_evidence_matches),
            "suspicious_matches": len(merged_matches),
            "confirmed_aligned_passages": len(merged_matches),
            "overall_risk": _overall_risk(merged_matches),
            "highest_similarity": round(float(max_sim), 4),
            "detection_method": settings.detection_method,
            "model_name": settings.active_sbert_model() or "tfidf_only",
            "alpha": round(float(settings.alpha), 4),
            "threshold": round(float(settings.detection_threshold), 4),
        },
        "matches": merged_matches,
        "all_comparisons": all_matches_sorted[:20],
        "document_sentences": _build_document_highlight_map(sentences, merged_matches),
        "sources": [
            {
                "title": source.title,
                "url": source.url,
                "retrieval_status": "success" if source.success else "failed",
                "extractor": source.extractor,
                "content_hash": source.content_hash,
                "error": source.error,
                "search_score": source.search_score,
            }
            for source in sources
        ],
        "telemetry": telemetry,
        "warnings": warnings,
    }


def analyze_document_pair_detailed(
    source_path,
    submitted_path,
    source_name: str,
    submitted_name: str,
    settings: Settings | None = None,
) -> dict:
    """Compare an uploaded document against a local reference document with multi-granularity alignment."""
    settings = settings or Settings.from_environment()
    analysis_uuid = str(uuid.uuid4())
    document_sha256 = compute_file_sha256(submitted_path)

    source_sentences = process_document(source_path)
    submitted_sentences = process_document(submitted_path)
    if not source_sentences:
        raise ValueError("The reference document did not contain extractable text.")
    if not submitted_sentences:
        raise ValueError("The submitted document did not contain extractable text.")

    source_overlapping, source_units = _build_comparison_units(
        source_sentences,
        settings,
        include_subwindows=False,
        source_long_sentence_only=True,
    )
    source_passages = [
        {
            "source_id": 1,
            "position": item["position"],
            "text": item["text"],
            "url": "",
            "title": f"{source_name} (Page {item.get('page_number', 1)})",
            "search_score": 1.0,
        }
        for item in (source_units or source_overlapping)
    ]

    submitted_overlapping, submitted_units = _build_comparison_units(submitted_sentences, settings)

    all_matches = calculate_top_source_matches(
        submitted_units, source_passages, top_k=1, settings=settings
    )
    raw_evidence_matches = [
        match for match in all_matches if match["risk"] != "no_strong_evidence"
    ]
    merged_matches = merge_adjacent_source_matches(raw_evidence_matches)
    max_sim = max((m["similarity"]["combined"] for m in all_matches), default=0.0)

    all_matches_sorted = sorted(
        all_matches, key=lambda item: item["similarity"]["combined"], reverse=True
    )

    return {
        "analysis_uuid": analysis_uuid,
        "document_sha256": document_sha256,
        "filename": submitted_name,
        "reference_filename": source_name,
        "status": "completed",
        "summary": {
            "total_passages": len(submitted_sentences),
            "overlapping_passages": len(submitted_overlapping),
            "comparison_units": len(submitted_units),
            "searched_passages": len(submitted_units),
            "sources_found": 1,
            "sources_fetched": 1,
            "sources_retrieved": 1,
            "sources_readable": 1,
            "unique_source_documents": 1 if merged_matches else 0,
            "candidate_matches": len(raw_evidence_matches),
            "suspicious_matches": len(merged_matches),
            "confirmed_aligned_passages": len(merged_matches),
            "overall_risk": _overall_risk(merged_matches),
            "highest_similarity": round(float(max_sim), 4),
            "detection_method": settings.detection_method,
            "model_name": settings.active_sbert_model() or "tfidf_only",
            "alpha": round(float(settings.alpha), 4),
            "threshold": round(float(settings.detection_threshold), 4),
        },
        "matches": merged_matches,
        "all_comparisons": all_matches_sorted[:20],
        "document_sentences": _build_document_highlight_map(submitted_sentences, merged_matches),
        "sources": [
            {
                "title": source_name,
                "url": "",
                "retrieval_status": "success",
                "extractor": "local_file",
                "content_hash": compute_file_sha256(source_path),
                "from_cache": False,
                "error": None,
                "search_score": 1.0,
            }
        ],
        "telemetry": {
            "search_cache_hits": 0,
            "search_cache_misses": 0,
            "page_cache_hits": 0,
            "page_cache_misses": 0,
            "queries_generated": [],
            "urls_fetched": [],
        },
        "warnings": [],
    }

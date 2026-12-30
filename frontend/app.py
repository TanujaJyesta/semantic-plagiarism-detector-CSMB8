"""Clean, explainable Streamlit frontend for Explainable Semantic Plagiarism Detection."""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import time
import uuid
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from backend.services.highlighter import compute_aligned_highlight_spans, render_highlighted_html

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:5000").rstrip("/")
REQUEST_TIMEOUT = int(os.getenv("FRONTEND_REQUEST_TIMEOUT", "180"))
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_FILE = PROJECT_ROOT / "data" / "test.pdf"
EVAL_REPORT_PATH = PROJECT_ROOT / "results" / "evaluation_report.json"

METHOD_LABELS = {
    "hybrid_minilm": "TF-IDF + MiniLM Hybrid (Default)",
    "hybrid_mpnet": "TF-IDF + MPNet Hybrid",
    "minilm_only": "MiniLM Sentence-BERT Only",
    "mpnet_only": "MPNet Sentence-BERT Only",
    "tfidf_only": "TF-IDF Lexical Only",
}

st.set_page_config(
    page_title="Explainable Semantic Plagiarism Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME_SAFE_CSS = """
<style>
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }
    .hero-banner {
        border: 1px solid rgba(99, 102, 241, 0.30);
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.12), rgba(168, 85, 247, 0.06));
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.4px;
    }
    .badge-high { background: rgba(239, 68, 68, 0.16); color: #dc2626; border: 1px solid rgba(239, 68, 68, 0.45); }
    .badge-likely { background: rgba(249, 115, 22, 0.16); color: #ea580c; border: 1px solid rgba(249, 115, 22, 0.45); }
    .badge-possible { background: rgba(234, 179, 8, 0.18); color: #a16207; border: 1px solid rgba(234, 179, 8, 0.50); }
    .badge-none { background: rgba(16, 185, 129, 0.16); color: #059669; border: 1px solid rgba(16, 185, 129, 0.45); }
    .badge-type {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-family: monospace;
        font-weight: 600;
        background: rgba(99, 102, 241, 0.14);
        border: 1px solid rgba(99, 102, 241, 0.35);
    }
    .passage-box {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-left: 4px solid #6366f1;
        border-radius: 8px;
        padding: 12px 14px;
        line-height: 1.6;
        font-size: 0.94rem;
    }
    .source-box {
        border-left-color: #ec4899;
    }
    .term-hit {
        background: rgba(250, 204, 21, 0.35);
        padding: 1px 4px;
        border-radius: 4px;
        font-weight: 600;
    }
    .doc-highlight-high { background: rgba(239, 68, 68, 0.22); padding: 2px 5px; border-radius: 4px; }
    .doc-highlight-likely { background: rgba(249, 115, 22, 0.22); padding: 2px 5px; border-radius: 4px; }
    .doc-highlight-possible { background: rgba(234, 179, 8, 0.25); padding: 2px 5px; border-radius: 4px; }
</style>
"""
st.markdown(THEME_SAFE_CSS, unsafe_allow_html=True)


def request_backend(method: str, path: str, **kwargs):
    """Send an HTTP request to Flask with a unique per-session or user-provided history token."""
    if "session_history_token" not in st.session_state:
        st.session_state["session_history_token"] = f"sess-{uuid.uuid4().hex}"
    headers = dict(kwargs.pop("headers", {}) or {})
    token = (st.session_state.get("history_token") or "").strip() or st.session_state["session_history_token"]
    headers["X-History-Token"] = token
    try:
        response = requests.request(
            method, f"{BACKEND_URL}{path}", headers=headers, timeout=REQUEST_TIMEOUT, **kwargs
        )
    except requests.RequestException:
        return None, f"Unable to connect to backend at `{BACKEND_URL}`. Ensure Flask API is running."

    try:
        payload = response.json()
    except Exception:
        return None, f"Backend returned HTTP {response.status_code}."

    if not response.ok:
        return None, payload.get("message", f"Request failed with HTTP {response.status_code}.")
    return payload, None


def format_risk_badge(risk: str) -> str:
    mapping = {
        "highly_suspicious": '<span class="badge badge-high">Highly Suspicious</span>',
        "likely_plagiarism": '<span class="badge badge-likely">Likely Plagiarism</span>',
        "possibly_similar": '<span class="badge badge-possible">Possibly Similar</span>',
        "no_strong_evidence": '<span class="badge badge-none">No Strong Evidence</span>',
    }
    return mapping.get(risk, f'<span class="badge badge-none">{html.escape(str(risk))}</span>')


def highlight_passage_pair(submitted_text: str, source_text: str, precomputed_spans: dict | None = None) -> tuple[str, str]:
    """Render alignment-based highlights consistently for both submitted and source passages."""
    spans = precomputed_spans or compute_aligned_highlight_spans(submitted_text, source_text)
    sub_html = render_highlighted_html(submitted_text, spans.get("submitted", []))
    src_html = render_highlighted_html(source_text, spans.get("source", []))
    return sub_html, src_html


def build_markdown_report(report: dict) -> str:
    """Generate a clean human-readable Markdown summary report for download."""
    summary = report.get("summary", {})
    lines = [
        "# Explainable Semantic Plagiarism Detection Report",
        "",
        f"- **Submitted Document:** {report.get('filename', 'Unknown')}",
    ]
    if report.get("reference_filename"):
        lines.append(f"- **Reference Document:** {report.get('reference_filename')}")
    lines.extend([
        f"- **Status:** {report.get('status', 'completed')}",
        f"- **Detection Method:** {summary.get('detection_method', 'hybrid_minilm')} ({summary.get('model_name', 'all-MiniLM-L6-v2')})",
        f"- **Hybrid Weight (alpha):** {summary.get('alpha', 0.60)}",
        f"- **Detection Threshold:** {float(summary.get('threshold', 0.50)) * 100:.1f}%",
        f"- **Overall Risk:** {summary.get('overall_risk', 'no_strong_evidence')}",
        f"- **Total Sentences / Passages:** {summary.get('total_passages', 0)}",
        f"- **Sources Found / Retrieved:** {summary.get('sources_found', 0)} / {summary.get('sources_retrieved', 0)}",
        f"- **Flagged Matches:** {summary.get('suspicious_matches', 0)}",
        f"- **Peak Similarity:** {float(summary.get('highest_similarity', 0.0)) * 100:.1f}%",
        "",
        "## Flagged Passages",
        "",
    ])
    matches = report.get("matches", [])
    if not matches:
        lines.append("No passages exceeded the detection threshold.")
    for idx, match in enumerate(matches, start=1):
        sim = match.get("similarity", {})
        src = match.get("source", {})
        det = match.get("detection", {})
        lines.extend([
            f"### Match #{idx} — {match.get('risk')} ({match.get('match_type')})",
            f"- **Page:** {match.get('page') or 'N/A'}",
            f"- **Source:** {src.get('title', 'Unknown')} ({src.get('url') or 'Local Reference'})",
            f"- **Lexical (TF-IDF):** {sim.get('tfidf', 0) * 100:.1f}% | "
            f"**Semantic (SBERT):** {sim.get('sbert', 0) * 100:.1f}% | "
            f"**Hybrid:** {sim.get('combined', 0) * 100:.1f}% | "
            f"**Threshold:** {det.get('threshold', summary.get('threshold', 0.5)) * 100:.1f}%",
            f"- **Submitted Passage:** {match.get('submitted_passage')}",
            f"- **Matched Source Passage:** {match.get('matched_passage')}",
            f"- **Explanation:** {match.get('explanation')}",
            "",
        ])
    return "\n".join(lines)


# -------------------------------------------------------------
# Sidebar: Diagnostics & Configurable Detection Parameters
# -------------------------------------------------------------
health, health_err = request_backend("GET", "/api/health")
defaults = (health or {}).get("defaults", {})

with st.sidebar:
    st.markdown("### System Status")
    if health_err:
        st.error("Backend Server Offline")
        st.caption(health_err)
        st.code("PYTHONPATH=. .venv/bin/python backend/app.py", language="bash")
    else:
        st.success(f"Backend Online (`{health.get('status', 'healthy')}`)")
        models_info = health.get("models", {})
        storage_label = (
            "Cloud Persistent (Supabase)"
            if health.get("persistent_history")
            else "In-Memory Fallback (not persistent)"
        )
        st.caption(
            f"History: {storage_label} | "
            f"MiniLM: {'Ready' if models_info.get('all-MiniLM-L6-v2') else 'Not cached'} | "
            f"MPNet: {'Ready' if models_info.get('all-mpnet-base-v2') else 'Not cached'}"
        )
        if not health.get("cloud_history_configured"):
            st.warning(
                "Cloud history credentials (`SUPABASE_URL`, `SUPABASE_KEY`) are not configured. "
                "Using temporary in-memory history that clears on restart."
            )
        st.caption(
            f"Tavily Search: {'Configured' if health.get('tavily_configured') else 'Key Needed'} | "
            f"Firecrawl Scrape: {'Configured' if health.get('firecrawl_configured') else 'Key Needed'}"
        )
        with st.expander("Private History Access Key"):
            user_token = st.text_input(
                "Personal key (scopes your cloud history)",
                value=st.session_state.get("history_token", ""),
                type="password",
                help="Enter the same private key after restart to view only your own cloud analysis history.",
            )
            if user_token != st.session_state.get("history_token", ""):
                st.session_state["history_token"] = user_token
                st.session_state.pop("history", None)

    st.divider()
    st.markdown("### Detection Settings")
    supported_methods = defaults.get("supported_methods", list(METHOD_LABELS.keys()))
    default_method = defaults.get("detection_method", "hybrid_minilm")
    method_idx = supported_methods.index(default_method) if default_method in supported_methods else 0

    selected_method = st.selectbox(
        "Similarity Approach",
        options=supported_methods,
        index=method_idx,
        format_func=lambda m: METHOD_LABELS.get(m, m),
    )

    if selected_method.startswith("hybrid_"):
        selected_alpha = st.slider(
            "Semantic Weight (α in H = α·M + (1−α)·L)",
            min_value=0.0,
            max_value=1.0,
            value=float(defaults.get("alpha", 0.60)),
            step=0.05,
        )
    elif selected_method == "tfidf_only":
        selected_alpha = 0.0
        st.caption("Lexical-only mode active (α = 0.00).")
    else:
        selected_alpha = 1.0
        st.caption("Semantic-only mode active (α = 1.00).")

    selected_threshold = st.slider(
        "Detection Threshold",
        min_value=0.25,
        max_value=0.90,
        value=float(defaults.get("threshold", 0.50)),
        step=0.05,
    )

    with st.expander("API Key Setup (.env)"):
        st.code("TAVILY_API_KEY=\nFIRECRAWL_API_KEY=", language="ini")


# -------------------------------------------------------------
# Hero Header & Document Upload
# -------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🔍 Explainable Semantic Plagiarism Detection</div>
        <div>
            Compare a submitted document (<b>PDF</b>, <b>DOCX</b>, or <b>TXT</b>, max 10 MB) against public web sources
            or an optional local reference document using dual lexical (<b>TF-IDF</b>) and semantic (<b>Sentence-BERT</b>) analysis
            with transparent scoring and passage-level explanations.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

comparison_mode = st.radio(
    "Analysis Mode",
    options=["Web Source Discovery (One Document)", "Compare Against Local Reference Document (Two Documents)"],
    horizontal=True,
)

col_up, col_sample = st.columns([3, 1])
with col_up:
    uploaded_file = st.file_uploader(
        "Upload Submitted Document (PDF, DOCX, TXT — Max 10 MB)",
        type=["pdf", "docx", "txt"],
    )
with col_sample:
    st.markdown("<br>", unsafe_allow_html=True)
    use_sample = st.button("Load Sample (`test.pdf`)", use_container_width=True)

reference_file = None
if comparison_mode.startswith("Compare Against"):
    reference_file = st.file_uploader(
        "Upload Reference Source Document (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        key="reference_doc",
    )

file_name, file_bytes, file_type = None, None, None
if use_sample and SAMPLE_FILE.exists():
    file_name = "test.pdf"
    file_bytes = SAMPLE_FILE.read_bytes()
    file_type = "application/pdf"
    st.info(f"Loaded sample file: **{file_name}** ({len(file_bytes) / 1024:.1f} KB)")
elif uploaded_file:
    file_name = uploaded_file.name
    file_bytes = uploaded_file.getvalue()
    file_type = uploaded_file.type or "application/octet-stream"
    st.success(f"Ready: **{file_name}** ({len(file_bytes) / 1024:.1f} KB)")

current_doc_sha256 = hashlib.sha256(file_bytes).hexdigest() if file_bytes else None
if current_doc_sha256 and st.session_state.get("active_doc_sha256") != current_doc_sha256:
    st.session_state["active_doc_sha256"] = current_doc_sha256
    if not st.session_state.get("inspected_from_history"):
        st.session_state.pop("latest_report", None)

can_analyze = bool(file_bytes and file_name) and (
    comparison_mode.startswith("Web") or reference_file is not None
)

if can_analyze and st.button("🚀 Run Plagiarism Analysis", type="primary", use_container_width=True):
    st.session_state.pop("latest_report", None)
    st.session_state["inspected_from_history"] = False
    with st.status("Running plagiarism analysis…", expanded=True) as status_box:
        st.write("Computing document SHA-256, extracting text, and building multi-granularity spans…")
        if comparison_mode.startswith("Web"):
            st.write("Discovering web & academic sources (in-memory deduplication only) and aligning passages…")
        else:
            st.write("Comparing multi-granularity spans against reference document…")

        files_payload = {"document": (file_name, file_bytes, file_type)}
        if reference_file is not None:
            files_payload["reference_document"] = (
                reference_file.name,
                reference_file.getvalue(),
                reference_file.type or "application/octet-stream",
            )

        form_data = {
            "detection_method": selected_method,
            "alpha": str(selected_alpha),
            "threshold": str(selected_threshold),
        }

        start = time.time()
        payload, error = request_backend("POST", "/api/analyze", files=files_payload, data=form_data)
        elapsed = time.time() - start

        if error:
            status_box.update(label=f"Analysis failed ({elapsed:.1f}s)", state="error")
            st.error(error)
        else:
            status_box.update(label=f"Analysis complete in {elapsed:.1f}s", state="complete")
            st.session_state["latest_report"] = payload
            st.session_state.pop("history", None)


# -------------------------------------------------------------
# Results Presentation
# -------------------------------------------------------------
if "latest_report" in st.session_state:
    report = st.session_state["latest_report"]
    summary = report.get("summary", {})
    matches = report.get("matches", [])
    all_comparisons = report.get("all_comparisons", [])
    doc_sentences = report.get("document_sentences", [])
    sources = report.get("sources", [])
    warnings = report.get("warnings", [])

    st.divider()
    st.markdown(f"### 📊 Analysis Summary: `{report.get('filename')}`")
    doc_sha = report.get("document_sha256") or ""
    st.caption(
        f"Analysis ID: **#{report.get('analysis_id', 'N/A')}** | "
        f"SHA-256: `{doc_sha[:12]}…` | "
        f"Method: **{METHOD_LABELS.get(summary.get('detection_method', ''), summary.get('detection_method', 'hybrid_minilm'))}** | "
        f"α = **{summary.get('alpha', 0.60)}** | "
        f"Threshold = **{float(summary.get('threshold', 0.50)) * 100:.1f}%**"
    )

    for w in warnings:
        st.warning(w)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sources Discovered", summary.get("sources_found", 0))
    k2.metric("Sources Fetched", summary.get("sources_fetched", summary.get("sources_retrieved", 0)))
    k3.metric("Readable Sources", summary.get("sources_readable", summary.get("sources_retrieved", 0)))
    k4.metric("Unique Source Docs", summary.get("unique_source_documents", 0))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Candidate Matches", summary.get("candidate_matches", summary.get("suspicious_matches", 0)))
    m2.metric("Aligned Passages", summary.get("confirmed_aligned_passages", summary.get("suspicious_matches", 0)))
    highest_sim = float(summary.get("highest_similarity", 0.0))
    m3.metric("Peak Similarity", f"{highest_sim * 100:.1f}%")
    tel = report.get("telemetry", {})
    m4.metric(
        "Queries / Providers",
        f"{len(tel.get('queries_generated', []))} / {len(tel.get('providers_used', [])) or 1}",
    )

    st.markdown(f"**Overall Assessment:** {format_risk_badge(summary.get('overall_risk', 'no_strong_evidence'))}", unsafe_allow_html=True)

    tab_matches, tab_doc, tab_sources, tab_eval, tab_export = st.tabs([
        f"🎯 Passage Matches ({len(matches)})",
        "🖍️ Highlighted Document",
        f"🌐 Sources ({len(sources)})",
        "📈 Benchmark Metrics (PAN 2013)",
        "📥 Download Report",
    ])

    with tab_matches:
        if not matches:
            st.info(
                f"No passages exceeded the detection threshold ({float(summary.get('threshold', 0.50)) * 100:.1f}%). "
                f"Peak similarity observed: {highest_sim * 100:.1f}%."
            )

        show_all = st.checkbox(
            "Show all evaluated candidates (including below-threshold & negation hard-negatives)",
            value=(len(matches) == 0 and bool(all_comparisons)),
        )
        display_list = all_comparisons if (show_all and all_comparisons) else matches

        if not display_list:
            st.write("No candidate comparisons available.")
        else:
            for idx, match in enumerate(display_list, start=1):
                risk = match.get("risk", "no_strong_evidence")
                mtype = match.get("match_type", "low_similarity")
                plevel = match.get("paraphrase_level", "")
                sim = match.get("similarity", {})
                det = match.get("detection", {})
                source = match.get("source", {})
                terms = match.get("matched_terms", [])

                header = (
                    f"Match #{idx}: {risk.replace('_', ' ').title()} | {mtype} "
                    f"(Hybrid: {sim.get('combined', 0) * 100:.1f}% vs Threshold: {det.get('threshold', summary.get('threshold', 0.5)) * 100:.1f}%)"
                )
                with st.expander(header, expanded=(idx <= 2)):
                    hb1, hb2 = st.columns([2, 1])
                    with hb1:
                        st.markdown(
                            f"{format_risk_badge(risk)} &nbsp; "
                            f'<span class="badge-type">{html.escape(mtype)}</span> &nbsp; '
                            f'<span class="badge-type">{html.escape(plevel)}</span>',
                            unsafe_allow_html=True,
                        )
                    with hb2:
                        if source.get("url"):
                            st.markdown(f"**Source:** [{source.get('title', 'Source')}]({source.get('url')})")
                        else:
                            st.markdown(f"**Source:** {source.get('title', 'Local Reference')}")

                    s1, s2, s3, s4, s5 = st.columns(5)
                    s1.metric("Lexical (TF-IDF)", f"{sim.get('tfidf', 0) * 100:.1f}%")
                    s2.metric("Containment", f"{sim.get('containment', 0) * 100:.1f}%")
                    s3.metric("Semantic (SBERT)", f"{sim.get('sbert', 0) * 100:.1f}%")
                    s4.metric("Hybrid Score (H)", f"{sim.get('combined', 0) * 100:.1f}%")
                    s5.metric("Threshold", f"{det.get('threshold', summary.get('threshold', 0.5)) * 100:.1f}%")

                    sub_html, src_html = highlight_passage_pair(
                        match.get("submitted_passage", ""),
                        match.get("matched_passage", ""),
                        match.get("highlight_spans"),
                    )
                    p1, p2 = st.columns(2)
                    with p1:
                        offset_note = (
                            f" · Chars {match.get('char_start')}–{match.get('char_end')}"
                            if match.get("char_start") is not None
                            else ""
                        )
                        merged_note = (
                            f" · Merged {match.get('merged_window_count')} windows"
                            if (match.get("merged_window_count") or 1) > 1
                            else ""
                        )
                        st.caption(f"Submitted Passage (Page {match.get('page') or 'N/A'}{offset_note}{merged_note})")
                        st.markdown(
                            f'<div class="passage-box">{sub_html}</div>',
                            unsafe_allow_html=True,
                        )
                    with p2:
                        st.caption("Matched Source Passage")
                        st.markdown(
                            f'<div class="passage-box source-box">{src_html}</div>',
                            unsafe_allow_html=True,
                        )

                    st.info(f"**Why flagged / decision:** {match.get('explanation')}")

    with tab_doc:
        if not doc_sentences:
            st.info("Document sentence map is available for newly analyzed documents.")
        else:
            st.caption("Passages flagged above threshold are highlighted inline by risk level.")
            pages_grouped: dict[int, list[str]] = {}
            for item in doc_sentences:
                page = int(item.get("page_number") or 1)
                raw_sent = item.get("text", "")
                escaped_sent = html.escape(raw_sent)
                if item.get("flagged"):
                    risk = item.get("risk", "possibly_similar")
                    cls = {
                        "highly_suspicious": "doc-highlight-high",
                        "likely_plagiarism": "doc-highlight-likely",
                    }.get(risk, "doc-highlight-possible")
                    score_pct = float(item.get("combined_score", 0.0)) * 100
                    spans_list = []
                    for sp in item.get("matched_spans") or []:
                        if sp and sp in raw_sent and sp != raw_sent:
                            idx = raw_sent.find(sp)
                            spans_list.append({"start": idx, "end": idx + len(sp)})
                    if spans_list:
                        inner = render_highlighted_html(raw_sent, spans_list, css_class=cls)
                        rendered = f'{inner} <b>[{score_pct:.0f}%]</b>'
                    else:
                        src_name = html.escape(str(item.get("source_title") or "Source"))
                        rendered = f'<span class="{cls}" title="Score: {score_pct:.1f}% | {src_name}">{escaped_sent} <b>[{score_pct:.0f}%]</b></span>'
                else:
                    rendered = escaped_sent
                pages_grouped.setdefault(page, []).append(rendered)

            for page_num, chunks in sorted(pages_grouped.items()):
                st.markdown(f"**Page {page_num}**")
                st.markdown(
                    f'<div class="passage-box">{" ".join(chunks)}</div>',
                    unsafe_allow_html=True,
                )

    with tab_sources:
        if not sources:
            st.info("No external sources retrieved.")
        else:
            df_sources = pd.DataFrame([
                {
                    "Source Title": s.get("title"),
                    "URL": s.get("url") or "Local File",
                    "Status": s.get("retrieval_status"),
                    "Relevance": f"{float(s.get('search_score', 0)) * 100:.1f}%",
                    "Notes": s.get("error") or "Extracted cleanly",
                }
                for s in sources
            ])
            st.dataframe(df_sources, use_container_width=True)

    with tab_eval:
        if not EVAL_REPORT_PATH.is_file():
            st.info("Run `PYTHONPATH=. .venv/bin/python evaluation/evaluate.py` to generate PAN 2013 benchmark results.")
        else:
            eval_data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
            ds = eval_data.get("dataset", {})
            st.caption(
                f"Dataset: **{ds.get('name')}** | Validation pairs: **{ds.get('validation_pair_count')}** | "
                f"Held-out Test pairs: **{ds.get('test_pair_count')}**"
            )
            rows = []
            for m_key, m_val in eval_data.get("approaches", {}).items():
                tm = m_val["test_metrics"]
                tv = m_val["tuned_on_validation"]
                cm = tm["confusion_matrix"]
                rows.append({
                    "Approach": METHOD_LABELS.get(m_key, m_key),
                    "Tuned α": tv["alpha"],
                    "Threshold": tv["threshold"],
                    "Accuracy": f"{tm['accuracy'] * 100:.2f}%",
                    "Precision": f"{tm['precision'] * 100:.2f}%",
                    "Recall": f"{tm['recall'] * 100:.2f}%",
                    "F1-Score": f"{tm['f1_score'] * 100:.2f}%",
                    "TP / FP / TN / FN": f"{cm['tp']} / {cm['fp']} / {cm['tn']} / {cm['fn']}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            hn_data = eval_data.get("hard_negatives", {})
            if hn_data:
                st.markdown("#### Hard-Negative False Positive Behaviour (Ablation)")
                hn_rows = []
                for m_key, hv in hn_data.items():
                    hn_rows.append({
                        "Approach": METHOD_LABELS.get(m_key, m_key),
                        "Hard-Negatives Tested": hv["total_hard_negatives"],
                        "FPR Without Guard": f"{hv['without_polarity_guard']['false_positive_rate'] * 100:.1f}% ({hv['without_polarity_guard']['false_positives']} FP)",
                        "FPR With Polarity Guard": f"{hv['with_polarity_guard']['false_positive_rate'] * 100:.1f}% ({hv['with_polarity_guard']['false_positives']} FP)",
                    })
                st.dataframe(pd.DataFrame(hn_rows), use_container_width=True)

    with tab_export:
        md_text = build_markdown_report(report)
        c_dl1, c_dl2 = st.columns(2)
        c_dl1.download_button(
            "📥 Download Summary Report (.md)",
            data=md_text,
            file_name=f"plagiarism_report_{int(time.time())}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        c_dl2.download_button(
            "📥 Download Full Evidence JSON (.json)",
            data=json.dumps(report, indent=2),
            file_name=f"plagiarism_evidence_{int(time.time())}.json",
            mime="application/json",
            use_container_width=True,
        )
        st.markdown(md_text)


# -------------------------------------------------------------
# Analysis History Section
# -------------------------------------------------------------
st.divider()
h1, h2, h3 = st.columns([3, 1, 1])
with h1:
    st.markdown("### 📚 Analysis History")
with h2:
    if st.button("🔄 Refresh", use_container_width=True):
        st.session_state.pop("history", None)
with h3:
    with st.popover("🗑️ Clear History", use_container_width=True):
        st.warning("Clear your saved analysis history entries?")
        if st.button("Confirm Delete All", type="primary", use_container_width=True):
            _, del_err = request_backend("DELETE", "/api/history")
            if del_err:
                st.error(del_err)
            else:
                st.session_state.pop("history", None)
                st.session_state.pop("latest_report", None)
                st.rerun()

if "history" not in st.session_state:
    hist_payload, hist_err = request_backend("GET", "/api/history")
    if hist_err:
        st.caption(hist_err)
    else:
        st.session_state["history"] = hist_payload.get("analyses", [])

history_list = st.session_state.get("history", [])
if not history_list:
    st.info("No saved document analyses in history.")
else:
    for item in history_list:
        c_id, c_name, c_method, c_risk, c_btn, c_del = st.columns([1, 3, 2, 2, 2, 1])
        c_id.markdown(f"**#{item.get('id')}**")
        c_name.markdown(f"📄 **{item.get('filename') or item.get('submitted_document')}**")
        c_method.caption(item.get("detection_method", "hybrid_minilm"))
        c_risk.markdown(format_risk_badge(item.get("overall_risk", "no_strong_evidence")), unsafe_allow_html=True)
        if c_btn.button("Inspect", key=f"inspect_{item.get('id')}", use_container_width=True):
            detail_res, detail_err = request_backend("GET", f"/api/history/{item.get('id')}")
            if detail_err:
                st.error(detail_err)
            elif detail_res.get("analysis"):
                st.session_state["inspected_from_history"] = True
                st.session_state["latest_report"] = detail_res["analysis"]
                st.rerun()
        if c_del.button("🗑️", key=f"del_{item.get('id')}", help=f"Delete #{item.get('id')}"):
            _, err = request_backend("DELETE", f"/api/history/{item.get('id')}")
            if err:
                st.error(err)
            else:
                st.session_state.pop("history", None)
                st.rerun()

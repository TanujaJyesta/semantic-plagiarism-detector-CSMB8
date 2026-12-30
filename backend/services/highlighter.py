"""Alignment-based character-span highlighting separated from similarity scoring."""

from __future__ import annotations

import html
import re
from difflib import SequenceMatcher

from backend.services.nlp_utils import extract_content_lemmas


_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize_with_offsets(text: str) -> list[dict]:
    """Return lowercase word tokens paired with exact original character offsets."""
    return [
        {"norm": m.group(0).lower(), "start": m.start(), "end": m.end()}
        for m in _WORD_TOKEN_RE.finditer(text)
    ]


def _merge_char_spans(spans: list[tuple[int, int]], text: str, max_gap: int = 3) -> list[tuple[int, int]]:
    """Merge overlapping or punctuation/whitespace-adjacent character spans."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s[0], s[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        elif start - prev_end <= max_gap:
            gap_text = text[prev_end:start]
            if re.fullmatch(r"[\s,.;:!?\"'()\-–—/]+", gap_text):
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))
        else:
            merged.append((start, end))

    # Extend trailing sentence punctuation cleanly when the final word is included.
    final: list[tuple[int, int]] = []
    for start, end in merged:
        if end < len(text) and text[end] in ".,;:!?\"')":
            end += 1
        final.append((start, end))
    return final


def compute_aligned_highlight_spans(
    submitted_text: str,
    source_text: str,
    min_contiguous_tokens: int = 3,
) -> dict[str, list[dict]]:
    """Compute exact matching character spans for both submitted and source passages.

    1. Exact / near-exact matches: aligns full contiguous runs including connecting words
       and punctuation.
    2. Short copied phrases in longer paragraphs: aligns the exact embedded span without
       highlighting surrounding unrelated text.
    3. Paraphrased matches: highlights only actual verbatim sub-spans (>= 2 tokens) or
       shared content lemmas without artificially highlighting unmatched words.
    """
    if not submitted_text or not source_text:
        return {"submitted": [], "source": []}

    sub_tokens = _tokenize_with_offsets(submitted_text)
    src_tokens = _tokenize_with_offsets(source_text)
    if not sub_tokens or not src_tokens:
        return {"submitted": [], "source": []}

    sub_words = [t["norm"] for t in sub_tokens]
    src_words = [t["norm"] for t in src_tokens]

    # Exact token-sequence match -> highlight entire passage cleanly.
    if sub_words == src_words:
        return {
            "submitted": [{"start": 0, "end": len(submitted_text), "kind": "exact"}],
            "source": [{"start": 0, "end": len(source_text), "kind": "exact"}],
        }

    matcher = SequenceMatcher(None, sub_words, src_words, autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]

    sub_spans: list[tuple[int, int]] = []
    src_spans: list[tuple[int, int]] = []

    # Bridge 1-token minor differences between adjacent matching runs (e.g., hyphenation/article tweaks).
    bridged_blocks: list[tuple[int, int, int, int]] = []  # (sub_i, sub_end, src_i, src_end)
    for b in blocks:
        s_i, r_i, size = b.a, b.b, b.size
        if not bridged_blocks:
            bridged_blocks.append((s_i, s_i + size, r_i, r_i + size))
            continue
        p_s_i, p_s_end, p_r_i, p_r_end = bridged_blocks[-1]
        sub_gap = s_i - p_s_end
        src_gap = r_i - p_r_end
        # Bridge only tiny 0-1 token formatting/article gaps between multi-token matching runs.
        if 0 <= sub_gap <= 1 and 0 <= src_gap <= 1 and size >= 2 and (p_s_end - p_s_i) >= 2:
            bridged_blocks[-1] = (p_s_i, s_i + size, p_r_i, r_i + size)
        else:
            bridged_blocks.append((s_i, s_i + size, r_i, r_i + size))

    has_contiguous_match = False
    for s_i, s_end, r_i, r_end in bridged_blocks:
        span_len = max(s_end - s_i, r_end - r_i)
        if span_len >= min_contiguous_tokens or (
            span_len >= 2 and (s_end - s_i) == (r_end - r_i) and len(sub_words) <= 12
        ):
            has_contiguous_match = True
            sub_spans.append((sub_tokens[s_i]["start"], sub_tokens[s_end - 1]["end"]))
            src_spans.append((src_tokens[r_i]["start"], src_tokens[r_end - 1]["end"]))

    # If the match covers >= 85% of a passage, include leading/trailing punctuation cleanly.
    merged_sub = _merge_char_spans(sub_spans, submitted_text, max_gap=4)
    merged_src = _merge_char_spans(src_spans, source_text, max_gap=4)

    # For paraphrased or partial matches without long verbatim runs, highlight shared content lemmas
    # + 2-token verbatim anchors, never highlighting unmatched words.
    if not has_contiguous_match:
        for s_i, s_end, r_i, r_end in bridged_blocks:
            if (s_end - s_i) >= 2:
                sub_spans.append((sub_tokens[s_i]["start"], sub_tokens[s_end - 1]["end"]))
                src_spans.append((src_tokens[r_i]["start"], src_tokens[r_end - 1]["end"]))

        shared_lemmas = set(extract_content_lemmas(submitted_text)) & set(extract_content_lemmas(source_text))
        if len(shared_lemmas) >= 2:
            for tok in sub_tokens:
                if tok["norm"] in shared_lemmas or any(tok["norm"].startswith(lem[:4]) and len(lem) >= 4 for lem in shared_lemmas):
                    if tok["norm"] in shared_lemmas or len(tok["norm"]) >= 4:
                        # Confirm exact lemma match via extract_content_lemmas on single token when ambiguous
                        if tok["norm"] in shared_lemmas or set(extract_content_lemmas(tok["norm"])) & shared_lemmas:
                            sub_spans.append((tok["start"], tok["end"]))
            for tok in src_tokens:
                if tok["norm"] in shared_lemmas or (len(tok["norm"]) >= 4 and set(extract_content_lemmas(tok["norm"])) & shared_lemmas):
                    src_spans.append((tok["start"], tok["end"]))

        merged_sub = _merge_char_spans(sub_spans, submitted_text, max_gap=1)
        merged_src = _merge_char_spans(src_spans, source_text, max_gap=1)

    kind = "contiguous" if has_contiguous_match else "partial"
    return {
        "submitted": [{"start": s, "end": e, "kind": kind} for s, e in merged_sub],
        "source": [{"start": s, "end": e, "kind": kind} for s, e in merged_src],
    }


def render_highlighted_html(text: str, spans: list[dict], css_class: str = "term-hit") -> str:
    """Render safely HTML-escaped text with `<mark>` tags around aligned character spans."""
    if not text:
        return ""
    if not spans:
        return html.escape(text)

    ordered = sorted(spans, key=lambda item: (int(item["start"]), int(item["end"])))
    parts: list[str] = []
    cursor = 0
    for item in ordered:
        start = max(cursor, int(item["start"]))
        end = min(len(text), int(item["end"]))
        if end <= start:
            continue
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        parts.append(f'<mark class="{html.escape(css_class)}">{html.escape(text[start:end])}</mark>')
        cursor = end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return "".join(parts)

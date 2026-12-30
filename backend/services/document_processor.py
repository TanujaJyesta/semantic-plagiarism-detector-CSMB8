"""Document text extraction, cleanup, spaCy sentence splitting, and overlapping passages."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf
from docx import Document

from backend.services.academic_filter import classify_academic_noise, is_reference_heading
from backend.services.exceptions import DocumentProcessingError
from backend.services.nlp_utils import segment_sentences


def clean_extracted_text(text: str) -> str:
    """Clean extraction artifacts (hyphenated line wraps, stray spaces) while keeping wording."""
    if not text:
        return ""
    # Rejoin words split across PDF line breaks with a soft or hard hyphen.
    cleaned = text.replace("\u00ad", "")
    cleaned = re.sub(r"(?<=[A-Za-z])-\s*\r?\n\s*(?=[A-Za-z])", "", cleaned)
    # Normalize bullet symbols into clean sentence spacing.
    cleaned = re.sub(r"[\u2022\u25cf\u25aa\uf0b7]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def normalize_text(text: str) -> str:
    """Collapse extra whitespace while preserving original words and punctuation."""
    return clean_extracted_text(text)


def _find_span_in_raw(raw_text: str, cleaned_sentence: str, search_from: int = 0) -> tuple[int, int]:
    """Locate the original character span in raw text corresponding to a cleaned sentence."""
    if not cleaned_sentence:
        return search_from, search_from

    direct = raw_text.find(cleaned_sentence, search_from)
    if direct != -1:
        return direct, direct + len(cleaned_sentence)

    # Allow arbitrary whitespace, soft hyphens, bullets, and hyphenated line breaks between tokens.
    tokens = re.findall(r"\S+", cleaned_sentence)
    if not tokens:
        return search_from, search_from

    escaped_parts = []
    for tok in tokens:
        # Allow optional PDF hyphenated line wrap inside alphabetic words.
        if tok.isalpha() and len(tok) >= 4:
            chars = [re.escape(ch) for ch in tok]
            escaped_parts.append(r"(?:\u00ad|-\s*\r?\n\s*)?".join(chars))
        else:
            escaped_parts.append(re.escape(tok))

    gap = r"(?:\s|\u00ad|[\u2022\u25cf\u25aa\uf0b7])+"
    pattern = gap.join(escaped_parts)
    try:
        match = re.search(pattern, raw_text[search_from:])
        if match:
            return search_from + match.start(), search_from + match.end()
    except re.error:
        pass

    # Fallback: anchor on first and last word tokens.
    first_match = re.search(re.escape(tokens[0]), raw_text[search_from:])
    if first_match:
        start = search_from + first_match.start()
        end_search = raw_text.find(tokens[-1], start)
        if end_search != -1:
            return start, end_search + len(tokens[-1])
        return start, start + len(cleaned_sentence)

    return search_from, min(len(raw_text), search_from + len(cleaned_sentence))


def _strip_repeated_headers_footers(pages: list[dict]) -> list[dict]:
    """Remove short header/footer lines repeated across 3+ PDF pages."""
    if len(pages) < 3:
        return pages
    edge_counts: Counter[str] = Counter()
    for p in pages:
        lines = [ln.strip() for ln in p["text"].splitlines() if ln.strip()]
        if lines:
            edge_counts[lines[0]] += 1
            if len(lines) > 1:
                edge_counts[lines[-1]] += 1
    repeated = {ln for ln, cnt in edge_counts.items() if cnt >= 3 and len(ln) <= 120}
    if not repeated:
        return pages
    cleaned_pages = []
    for p in pages:
        kept = [ln for ln in p["text"].splitlines() if ln.strip() not in repeated]
        joined = clean_extracted_text("\n".join(kept))
        if joined:
            cleaned_pages.append({"page_number": p["page_number"], "text": joined})
    return cleaned_pages


def extract_pdf_text(file_path) -> list[dict]:
    """Extract text from a PDF while preserving page numbers and raising clear errors."""
    path = Path(file_path)
    if not path.is_file():
        raise DocumentProcessingError("The PDF file could not be found.")
    document = None
    try:
        document = pymupdf.open(path)
        if getattr(document, "needs_pass", False):
            raise DocumentProcessingError("The uploaded PDF is password-protected and cannot be read.")
        raw_pages = []
        for page_number, page in enumerate(document, start=1):
            raw_text = page.get_text("text").strip()
            if raw_text:
                raw_pages.append({"page_number": page_number, "text": raw_text})
        stripped = _strip_repeated_headers_footers(raw_pages)
        return [
            {
                "page_number": p["page_number"],
                "raw_text": p["text"],
                "text": clean_extracted_text(p["text"]),
            }
            for p in stripped
            if clean_extracted_text(p["text"])
        ]
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError("The uploaded PDF appears corrupted or unreadable.") from exc
    finally:
        if document is not None:
            document.close()


def _paragraph_has_page_break(paragraph) -> bool:
    """Check DOCX XML runs for explicit or rendered page breaks."""
    xml = getattr(paragraph._element, "xml", "")
    return 'w:type="page"' in xml or "lastRenderedPageBreak" in xml


def extract_docx_text(file_path) -> list[dict]:
    """Extract paragraphs and table text from a DOCX file, tracking page breaks when present."""
    path = Path(file_path)
    if not path.is_file():
        raise DocumentProcessingError("The DOCX file could not be found.")
    try:
        document = Document(path)
    except Exception as exc:
        raise DocumentProcessingError("The uploaded DOCX appears corrupted or unreadable.") from exc

    pages: list[dict] = []
    current_page = 1
    current_chunks: list[str] = []

    for paragraph in document.paragraphs:
        if _paragraph_has_page_break(paragraph) and current_chunks:
            pages.append({"page_number": current_page, "text": "\n".join(current_chunks)})
            current_chunks = []
            current_page += 1
        text = clean_extracted_text(paragraph.text)
        if text:
            current_chunks.append(text)

    seen_cells: set[str] = set()
    for table in document.tables:
        for row in table.rows:
            row_cells = []
            for cell in row.cells:
                cell_text = clean_extracted_text(cell.text)
                if cell_text and cell_text not in seen_cells:
                    seen_cells.add(cell_text)
                    row_cells.append(cell_text)
            if row_cells:
                current_chunks.append(" ".join(row_cells))

    if current_chunks:
        pages.append({"page_number": current_page, "text": "\n".join(current_chunks)})

    return pages


def extract_txt_text(file_path) -> list[dict]:
    """Extract text from a TXT file safely across encodings, rejecting binary files."""
    path = Path(file_path)
    if not path.is_file():
        raise DocumentProcessingError("The TXT file could not be found.")
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise DocumentProcessingError("The uploaded TXT file could not be read.") from exc

    if not raw_bytes:
        return []
    if b"\x00" in raw_bytes[:4096]:
        raise DocumentProcessingError("The uploaded TXT file appears to contain binary data.")

    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        return []
    return [{"page_number": 1, "text": text}]


def extract_text(file_path) -> list[dict]:
    """Detect file type and extract page-tagged text."""
    extension = Path(file_path).suffix.lower()
    if extension == ".pdf":
        return extract_pdf_text(file_path)
    if extension == ".docx":
        return extract_docx_text(file_path)
    if extension == ".txt":
        return extract_txt_text(file_path)
    raise ValueError("Unsupported file format. Please upload PDF, DOCX, or TXT.")


def split_sentences(text: str) -> list[str]:
    """Split text into individual sentences using spaCy with regex fallback."""
    return segment_sentences(text)


def process_document(file_path) -> list[dict]:
    """Extract page-tagged sentences with exact character offsets and academic noise tags."""
    pages = extract_text(file_path)
    sentences: list[dict] = []
    sentence_id = 1
    doc_offset = 0
    in_references_section = False

    for page in pages:
        raw_page = page.get("raw_text", page["text"])
        cleaned_page = normalize_text(page["text"])
        page_sentences = split_sentences(cleaned_page)
        cursor = 0
        for sentence in page_sentences:
            char_start, char_end = _find_span_in_raw(raw_page, sentence, cursor)
            cursor = char_end

            if is_reference_heading(sentence):
                in_references_section = True
            noise_info = classify_academic_noise(sentence, in_references_section=in_references_section)

            sentences.append({
                "sentence_id": sentence_id,
                "page_number": page["page_number"],
                "char_start": char_start,
                "char_end": char_end,
                "doc_char_start": doc_offset + char_start,
                "doc_char_end": doc_offset + char_end,
                "raw_text_span": raw_page[char_start:char_end],
                "section": "references" if in_references_section else "body",
                "is_academic_noise": noise_info["is_noise"],
                "noise_reason": noise_info["reason"],
                "text": sentence,
            })
            sentence_id += 1
        doc_offset += len(raw_page) + 1

    return sentences


def build_overlapping_passages(
    sentences: list[dict],
    window_size: int = 2,
    stride: int = 1,
) -> list[dict]:
    """Group sentences into overlapping passages while preserving character offsets."""
    if not sentences:
        return []
    window = max(1, int(window_size))
    step = max(1, int(stride))
    if window == 1 or len(sentences) <= 1:
        return [
            {
                "passage_id": idx + 1,
                "position": sent["sentence_id"],
                "page": sent["page_number"],
                "page_number": sent["page_number"],
                "start_sentence_id": sent["sentence_id"],
                "end_sentence_id": sent["sentence_id"],
                "sentence_ids": [sent["sentence_id"]],
                "char_start": sent.get("char_start", 0),
                "char_end": sent.get("char_end", len(sent["text"])),
                "doc_char_start": sent.get("doc_char_start", 0),
                "doc_char_end": sent.get("doc_char_end", len(sent["text"])),
                "granularity": "sentence",
                "text": sent["text"],
            }
            for idx, sent in enumerate(sentences)
        ]

    passages: list[dict] = []
    seen_texts: set[str] = set()
    for start in range(0, len(sentences), step):
        chunk = sentences[start : start + window]
        if not chunk:
            break
        joined = " ".join(item["text"] for item in chunk).strip()
        if not joined or joined in seen_texts:
            continue
        seen_texts.add(joined)
        passages.append({
            "passage_id": len(passages) + 1,
            "position": chunk[0]["sentence_id"],
            "page": chunk[0]["page_number"],
            "page_number": chunk[0]["page_number"],
            "start_sentence_id": chunk[0]["sentence_id"],
            "end_sentence_id": chunk[-1]["sentence_id"],
            "sentence_ids": [item["sentence_id"] for item in chunk],
            "char_start": chunk[0].get("char_start", 0),
            "char_end": chunk[-1].get("char_end", len(joined)),
            "doc_char_start": chunk[0].get("doc_char_start", 0),
            "doc_char_end": chunk[-1].get("doc_char_end", len(joined)),
            "granularity": "paragraph",
            "text": joined,
        })
        if start + window >= len(sentences):
            break
    return passages


def build_subsentence_windows(
    sentences: list[dict],
    window_words: int = 10,
    stride_words: int = 4,
    min_sentence_words: int = 13,
) -> list[dict]:
    """Create overlapping sub-sentence word windows with exact character offsets."""
    windows: list[dict] = []
    seen_spans: set[tuple[int, int, str]] = set()
    win = max(6, int(window_words))
    step = max(2, int(stride_words))

    for sent in sentences:
        text = sent["text"]
        token_matches = list(re.finditer(r"\S+", text))
        if len(token_matches) < min_sentence_words:
            continue

        base_start = sent.get("char_start", 0)
        doc_base = sent.get("doc_char_start", base_start)
        for idx in range(0, len(token_matches), step):
            slice_tokens = token_matches[idx : idx + win]
            if len(slice_tokens) < max(6, win // 2):
                break
            rel_start = slice_tokens[0].start()
            rel_end = slice_tokens[-1].end()
            sub_text = text[rel_start:rel_end].strip()
            key = (sent["page_number"], base_start + rel_start, sub_text)
            if not sub_text or key in seen_spans:
                continue
            seen_spans.add(key)
            windows.append({
                "passage_id": len(windows) + 1,
                "position": sent["sentence_id"],
                "page": sent["page_number"],
                "page_number": sent["page_number"],
                "start_sentence_id": sent["sentence_id"],
                "end_sentence_id": sent["sentence_id"],
                "sentence_ids": [sent["sentence_id"]],
                "char_start": base_start + rel_start,
                "char_end": base_start + rel_end,
                "doc_char_start": doc_base + rel_start,
                "doc_char_end": doc_base + rel_end,
                "parent_sentence_text": text,
                "granularity": "subsentence",
                "text": sub_text,
            })
            if idx + win >= len(token_matches):
                break
    return windows

"""Document extraction and overlapping passage construction."""
from pathlib import Path
import re
import fitz
from docx import Document

def extract_text(file_path: str) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with fitz.open(path) as pdf:
            return "\n".join(page.get_text("text") for page in pdf)
    if suffix == ".docx":
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raise ValueError("Only PDF and DOCX files are supported.")

def split_sentences(text: str) -> list[str]:
    """Simple sentence splitter; spaCy can replace this in a later iteration."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]

def make_passages(sentences: list[str], window_size: int = 3, stride: int = 1) -> list[str]:
    if window_size < 1 or stride < 1:
        raise ValueError("window_size and stride must be positive.")
    if len(sentences) < window_size:
        return [" ".join(sentences)] if sentences else []
    return [" ".join(sentences[i:i + window_size])
            for i in range(0, len(sentences) - window_size + 1, stride)]

def document_to_passages(file_path: str, window_size: int = 3, stride: int = 1) -> list[str]:
    return make_passages(split_sentences(extract_text(file_path)), window_size, stride)

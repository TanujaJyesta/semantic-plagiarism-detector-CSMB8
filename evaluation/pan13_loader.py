"""PAN 2013 Text Alignment corpus parser for clean validation/test pair extraction."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationPair:
    pair_id: str
    source_text: str
    suspicious_text: str
    label: int  # 1 = plagiarism, 0 = non-plagiarism
    category: str
    obfuscation: str
    obfuscation_degree: float | None = None


def _clean_span(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_meaningful_slice(raw_text: str, target_chars: int = 420) -> str:
    """Take a bounded contiguous paragraph/sentence slice from a non-plagiarized document."""
    cleaned = _clean_span(raw_text)
    if len(cleaned) <= target_chars:
        return cleaned
    midpoint = len(cleaned) // 3
    snippet = cleaned[midpoint : midpoint + target_chars]
    # Trim to clean word boundaries.
    if " " in snippet:
        snippet = snippet.split(" ", 1)[1]
    if " " in snippet:
        snippet = snippet.rsplit(" ", 1)[0]
    return snippet.strip()


def _parse_plagiarism_features(xml_path: Path) -> tuple[str | None, list[dict]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    susp_ref = root.attrib.get("reference")
    features: list[dict] = []
    for elem in root.findall("feature"):
        if elem.attrib.get("name") == "plagiarism":
            features.append(elem.attrib)
    return susp_ref, features


def _derive_doc_names_from_xml(xml_path: Path) -> tuple[str, str] | None:
    stem = xml_path.stem
    match = re.match(r"^(suspicious-document\d+)-(source-document\d+)$", stem)
    if not match:
        return None
    return f"{match.group(1)}.txt", f"{match.group(2)}.txt"


def load_pan13_corpus(
    corpus_dir: str | Path,
    max_per_category: int = 40,
    max_chars_per_passage: int = 550,
) -> list[EvaluationPair]:
    """Load stratified positive and negative passage pairs from a PAN 2013 corpus directory."""
    root = Path(corpus_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"PAN 2013 corpus directory not found: {root}")

    src_dir = root / "src"
    susp_dir = root / "susp"
    pairs: list[EvaluationPair] = []

    # 1. Negative pairs: 01-no-plagiarism
    no_plag_dir = root / "01-no-plagiarism"
    neg_count = 0
    if no_plag_dir.is_dir():
        for xml_file in sorted(no_plag_dir.glob("*.xml")):
            if neg_count >= max_per_category:
                break
            names = _derive_doc_names_from_xml(xml_file)
            if not names:
                continue
            susp_name, src_name = names
            susp_path = susp_dir / susp_name
            src_path = src_dir / src_name
            if not susp_path.is_file() or not src_path.is_file():
                continue
            susp_slice = _extract_meaningful_slice(susp_path.read_text(encoding="utf-8", errors="replace"), max_chars_per_passage)
            src_slice = _extract_meaningful_slice(src_path.read_text(encoding="utf-8", errors="replace"), max_chars_per_passage)
            if len(susp_slice) < 50 or len(src_slice) < 50:
                continue
            neg_count += 1
            pairs.append(EvaluationPair(
                pair_id=f"neg_{xml_file.stem}",
                source_text=src_slice,
                suspicious_text=susp_slice,
                label=0,
                category="no_plagiarism",
                obfuscation="none",
            ))

    # 2. Positive pairs across PAN 2013 obfuscation folders
    positive_folders = [
        ("02-no-obfuscation", "exact_copying"),
        ("03-random-obfuscation", "random_obfuscation"),
        ("04-translation-obfuscation", "heavy_paraphrasing"),
        ("05-summary-obfuscation", "summary_obfuscation"),
    ]

    for folder_name, base_category in positive_folders:
        folder = root / folder_name
        if not folder.is_dir():
            continue
        collected = 0
        for xml_file in sorted(folder.glob("*.xml")):
            if collected >= max_per_category:
                break
            try:
                susp_ref, features = _parse_plagiarism_features(xml_file)
            except ET.ParseError:
                continue
            if not susp_ref or not features:
                continue
            susp_path = susp_dir / susp_ref
            if not susp_path.is_file():
                continue
            susp_full = susp_path.read_text(encoding="utf-8", errors="replace")

            for feat_idx, feat in enumerate(features):
                if collected >= max_per_category:
                    break
                src_ref = feat.get("source_reference")
                if not src_ref:
                    continue
                src_path = src_dir / src_ref
                if not src_path.is_file():
                    continue
                try:
                    this_off = int(feat["this_offset"])
                    this_len = int(feat["this_length"])
                    src_off = int(feat["source_offset"])
                    src_len = int(feat["source_length"])
                except (KeyError, ValueError):
                    continue

                src_full = src_path.read_text(encoding="utf-8", errors="replace")
                susp_span = _clean_span(susp_full[this_off : this_off + this_len])[:max_chars_per_passage]
                src_span = _clean_span(src_full[src_off : src_off + src_len])[:max_chars_per_passage]
                if len(susp_span) < 40 or len(src_span) < 40:
                    continue

                obf = feat.get("obfuscation", feat.get("type", "unknown"))
                degree_raw = feat.get("obfuscation_degree")
                degree = float(degree_raw) if degree_raw is not None else None

                if base_category == "random_obfuscation":
                    if degree is not None and degree <= 0.35:
                        category = "light_paraphrasing"
                    else:
                        category = "moderate_paraphrasing"
                elif base_category == "summary_obfuscation":
                    category = "heavy_paraphrasing"
                else:
                    category = base_category

                collected += 1
                pairs.append(EvaluationPair(
                    pair_id=f"{folder_name}_{xml_file.stem}_{feat_idx}",
                    source_text=src_span,
                    suspicious_text=susp_span,
                    label=1,
                    category=category,
                    obfuscation=obf,
                    obfuscation_degree=degree,
                ))

    return pairs

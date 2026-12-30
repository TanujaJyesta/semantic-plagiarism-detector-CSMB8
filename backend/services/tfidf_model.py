"""Lexical TF-IDF cosine similarity and IDF-weighted asymmetric containment."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.services.academic_filter import strip_non_content_markers


GENERIC_ACADEMIC_TOKENS = {
    "paper", "study", "propose", "proposed", "approach", "method", "methods",
    "result", "results", "show", "shows", "shown", "table", "figure", "fig", "section",
    "introduction", "conclusion", "abstract", "author", "authors", "based", "using",
    "however", "therefore", "moreover", "furthermore", "experiment", "experiments",
    "experimental", "work", "existing", "system", "research", "various", "several",
    "additional", "techniques", "technique", "et", "al",
}

GENERIC_DOMAIN_TOKENS = {
    "cosine", "similarity", "tfidf", "idf", "bert", "sbert", "minilm", "mpnet",
    "machine", "learning", "deep", "neural", "network", "networks", "natural",
    "language", "processing", "classification", "preprocessing", "dataset", "datasets",
    "accuracy", "precision", "recall", "score", "scores", "model", "models",
    "algorithm", "algorithms", "embedding", "embeddings", "vector", "vectors",
    "transformer", "transformers", "training", "testing", "validation", "evaluation",
    "detection", "plagiarism", "data", "feature", "features", "extraction", "analysis",
}

GENERIC_ACADEMIC_BOILERPLATE = (
    "in this paper we",
    "the rest of this paper is organized",
    "experimental results show that",
    "all rights reserved",
    "this paper is organized as follows",
)


def is_generic_boilerplate(text: str) -> bool:
    """Reject pure academic boilerplate phrases that should never trigger matches alone."""
    lower = " ".join(text.lower().split())
    if any(phrase in lower for phrase in GENERIC_ACADEMIC_BOILERPLATE):
        meaningful = extract_meaningful_tokens(text)
        return len(meaningful) < 7
    return False


def extract_meaningful_tokens(text: str) -> list[str]:
    """Return non-stopword alphanumeric tokens excluding citations, DOIs, URLs, and filler."""
    clean = strip_non_content_markers(text)
    raw = re.findall(r"[a-z0-9]{3,}", clean.lower())
    return [
        tok for tok in raw
        if tok not in ENGLISH_STOP_WORDS and tok not in GENERIC_ACADEMIC_TOKENS
    ]


def extract_distinctive_tokens(text: str) -> list[str]:
    """Return meaningful tokens excluding generic ML/NLP domain terminology."""
    return [tok for tok in extract_meaningful_tokens(text) if tok not in GENERIC_DOMAIN_TOKENS]


def calculate_tfidf_similarity(source_sentences, submitted_sentences, ngram_range: tuple[int, int] = (1, 2)):
    """Calculate pairwise TF-IDF cosine similarity between source and submitted items."""
    source_texts = [str(sentence.get("tfidf_text", sentence.get("text", ""))) for sentence in source_sentences]
    submitted_texts = [str(sentence.get("tfidf_text", sentence.get("text", ""))) for sentence in submitted_sentences]

    if not source_texts or not submitted_texts:
        return np.zeros((len(source_texts), len(submitted_texts)))

    all_texts = source_texts + submitted_texts
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, sublinear_tf=True)
    try:
        tfidf_matrix = vectorizer.fit_transform(all_texts)
    except ValueError:
        return np.zeros((len(source_texts), len(submitted_texts)))

    source_count = len(source_texts)
    source_matrix = tfidf_matrix[:source_count]
    submitted_matrix = tfidf_matrix[source_count:]
    return cosine_similarity(source_matrix, submitted_matrix)


def compute_asymmetric_containment(
    source_passages: list[dict],
    student_passages: list[dict],
    min_meaningful_tokens: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute IDF-weighted containment of shorter source passages inside student passages.

    Returns:
        containment_matrix: shape (len(source_passages), len(student_passages))
        shared_token_counts: integer matrix of shared meaningful tokens
    """
    n_src = len(source_passages)
    n_stu = len(student_passages)
    if n_src == 0 or n_stu == 0:
        return np.zeros((n_src, n_stu)), np.zeros((n_src, n_stu), dtype=int)

    src_tokens = [set(extract_meaningful_tokens(str(p.get("text", "")))) for p in source_passages]
    stu_tokens = [set(extract_meaningful_tokens(str(p.get("text", "")))) for p in student_passages]

    # Compute smooth IDF across all passages in the comparison batch.
    df: Counter[str] = Counter()
    all_sets = src_tokens + stu_tokens
    total_docs = len(all_sets)
    for tok_set in all_sets:
        for tok in tok_set:
            df[tok] += 1

    idf = {
        tok: math.log((1.0 + total_docs) / (1.0 + freq)) + 1.0
        for tok, freq in df.items()
    }

    containment = np.zeros((n_src, n_stu), dtype=float)
    shared_counts = np.zeros((n_src, n_stu), dtype=int)

    for i, s_set in enumerate(src_tokens):
        if len(s_set) < max(3, min_meaningful_tokens - 1):
            continue
        if is_generic_boilerplate(str(source_passages[i].get("text", ""))):
            continue
        src_weight = sum(idf[t] for t in s_set)
        if src_weight <= 0:
            continue
        for j, u_set in enumerate(stu_tokens):
            if len(u_set) < max(3, min_meaningful_tokens - 1):
                continue
            overlap = s_set & u_set
            shared_counts[i, j] = len(overlap)
            if len(overlap) < min_meaningful_tokens:
                continue
            stu_weight = sum(idf[t] for t in u_set)
            if stu_weight <= 0:
                continue
            overlap_weight = sum(idf[t] for t in overlap)
            # Bidirectional containment: detects both short-source-in-long-submitted
            # and short-submitted-in-long-source without distorting full-text TF-IDF.
            cont_src = overlap_weight / src_weight
            cont_stu = overlap_weight / stu_weight
            containment[i, j] = min(1.0, max(cont_src, cont_stu))

    return containment, shared_counts

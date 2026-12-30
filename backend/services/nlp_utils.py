"""Lightweight shared spaCy NLP utilities for segmentation, lemmas, and polarity checks."""

from __future__ import annotations

import logging
import re
import threading
from functools import lru_cache

import spacy


LOGGER = logging.getLogger(__name__)

_NLP = None
_NLP_MODE = None
_NLP_LOCK = threading.Lock()

NEGATION_TOKENS = {
    "not", "n't", "never", "no", "none", "neither", "nor", "nothing",
    "nowhere", "hardly", "barely", "scarcely", "without", "cannot", "can't",
    "won't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't",
    "weren't", "hasn't", "haven't", "hadn't", "shouldn't", "wouldn't", "couldn't",
}

NEGATIVE_VERBS_AND_MODIFIERS = {
    "fail", "lack", "prevent", "avoid", "contradict", "refute", "disprove",
    "deny", "reject", "impossible", "unlikely", "incorrect", "false", "untrue",
    "ineffective", "harmful", "worsen", "reduce", "decrease",
}

ANTONYM_PAIRS = (
    ({"increase", "improve", "boost", "enhance", "raise", "strengthen", "promote", "accelerate"},
     {"decrease", "worsen", "reduce", "lower", "weaken", "hinder", "slow", "impair", "harm"}),
    ({"beneficial", "effective", "helpful", "safe", "healthy", "positive", "accurate", "true", "valid"},
     {"harmful", "ineffective", "unhelpful", "unsafe", "unhealthy", "negative", "inaccurate", "false", "invalid"}),
    ({"allow", "enable", "support", "confirm", "prove", "cause"},
     {"prevent", "prohibit", "block", "refute", "disprove", "contradict"}),
    ({"always", "frequently", "often"},
     {"never", "rarely", "seldom"}),
)


def get_nlp(model_name: str = "en_core_web_sm"):
    """Load and cache the spaCy pipeline once per process, safely across threads."""
    global _NLP, _NLP_MODE
    if _NLP is not None:
        return _NLP
    with _NLP_LOCK:
        if _NLP is not None:
            return _NLP
        try:
            _NLP = spacy.load(model_name, disable=["ner"])
            _NLP_MODE = model_name
            LOGGER.info("Loaded spaCy model '%s'", model_name)
        except Exception:
            _NLP = spacy.blank("en")
            if "sentencizer" not in _NLP.pipe_names:
                _NLP.add_pipe("sentencizer")
            _NLP_MODE = "blank_en"
            LOGGER.warning("spaCy model '%s' unavailable; using blank English sentencizer.", model_name)
        return _NLP


def segment_sentences(text: str) -> list[str]:
    """Split text into sentences using spaCy, preserving original wording."""
    cleaned = text.strip()
    if not cleaned:
        return []
    nlp = get_nlp()
    doc = nlp(cleaned)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    if sentences:
        return sentences
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]


@lru_cache(maxsize=4096)
def extract_content_lemmas(text: str) -> tuple[str, ...]:
    """Extract normalized alphanumeric non-stopword lemmas for explainability & overlap."""
    cleaned = text.strip()
    if not cleaned:
        return ()
    nlp = get_nlp()
    doc = nlp(cleaned)
    lemmas: list[str] = []
    for token in doc:
        if token.is_space or token.is_punct or token.is_stop:
            continue
        lemma = (token.lemma_ or token.text).lower().strip()
        if len(lemma) >= 2 and re.search(r"[a-z0-9]", lemma):
            lemmas.append(lemma)
    return tuple(lemmas)


def _negated_predicates_and_flags(text: str) -> tuple[int, set[str], set[str]]:
    """Return negation cue count, negated head lemmas, and all content lemmas."""
    nlp = get_nlp()
    doc = nlp(text.strip())
    negation_count = 0
    negated_heads: set[str] = set()
    content_lemmas: set[str] = set()

    for token in doc:
        lower = token.text.lower()
        lemma = (token.lemma_ or lower).lower()
        if token.dep_ == "neg" or lower in NEGATION_TOKENS:
            negation_count += 1
            if token.head is not None and token.head != token:
                head_lemma = (token.head.lemma_ or token.head.text).lower()
                negated_heads.add(head_lemma)
                # Also record direct object/complement of negated auxiliary/verb.
                for child in token.head.children:
                    if child.dep_ in {"acomp", "attr", "dobj", "obj", "xcomp", "ccomp", "amod"}:
                        negated_heads.add((child.lemma_ or child.text).lower())
        if not token.is_space and not token.is_punct and re.search(r"[a-z0-9]", lemma):
            if not token.is_stop:
                content_lemmas.add(lemma)

    return negation_count, negated_heads, content_lemmas


def detect_polarity_conflict(text_a: str, text_b: str) -> dict:
    """Detect whether two high-overlap texts express opposite polarity or negation."""
    neg_a, heads_a, lemmas_a = _negated_predicates_and_flags(text_a)
    neg_b, heads_b, lemmas_b = _negated_predicates_and_flags(text_b)

    shared_lemmas = lemmas_a & lemmas_b
    # 1. Explicit negation mismatch (one side negates a shared predicate/concept or odd parity)
    if (neg_a % 2) != (neg_b % 2) and len(shared_lemmas) >= 2:
        negated_shared = (heads_a | heads_b) & shared_lemmas
        if negated_shared or (neg_a == 0) != (neg_b == 0):
            return {
                "has_conflict": True,
                "conflict_type": "negation_mismatch",
                "reason": (
                    "Polarity mismatch detected: one passage contains a negation "
                    "not present in the compared passage despite shared terminology."
                ),
            }

    # 2. Antonym verb/adjective opposition alongside shared context words
    if len(shared_lemmas) >= 2:
        for group_pos, group_neg in ANTONYM_PAIRS:
            a_pos = bool(lemmas_a & group_pos)
            a_neg = bool(lemmas_a & group_neg)
            b_pos = bool(lemmas_b & group_pos)
            b_neg = bool(lemmas_b & group_neg)
            if (a_pos and b_neg and not a_neg and not b_pos) or (a_neg and b_pos and not a_pos and not b_neg):
                return {
                    "has_conflict": True,
                    "conflict_type": "antonym_opposition",
                    "reason": (
                        "Semantic contradiction detected: the passages use opposing terms "
                        "about a shared topic."
                    ),
                }

    return {"has_conflict": False, "conflict_type": None, "reason": ""}

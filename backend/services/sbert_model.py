"""Lazy multi-model Sentence-BERT loader with bounded embedding cache."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict

import numpy as np
from huggingface_hub import try_to_load_from_cache
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from backend.services.exceptions import ModelUnavailableError


# Default baseline model; MPNet ("all-mpnet-base-v2") is also supported lazily.
MODEL_NAME = "all-MiniLM-L6-v2"
MPNET_MODEL_NAME = "all-mpnet-base-v2"
SUPPORTED_SBERT_MODELS = (MODEL_NAME, MPNET_MODEL_NAME)

_MODELS: dict[str, SentenceTransformer] = {}
_MODEL_ERRORS: dict[str, Exception] = {}
_EMBEDDING_CACHE: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
_MODEL_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
MAX_CACHED_EMBEDDINGS = 2048

LOGGER = logging.getLogger(__name__)


def get_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Return the process-cached CPU SBERT model, loading safely once across threads."""
    if model_name in _MODELS:
        return _MODELS[model_name]
    with _MODEL_LOCK:
        if model_name in _MODELS:
            return _MODELS[model_name]
        if model_name in _MODEL_ERRORS:
            raise ModelUnavailableError(f"SBERT model '{model_name}' is unavailable.") from _MODEL_ERRORS[model_name]
        try:
            try:
                model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
            except Exception:
                model = SentenceTransformer(model_name, device="cpu")
            _MODELS[model_name] = model
            return model
        except Exception as exc:
            _MODEL_ERRORS[model_name] = exc
            LOGGER.exception("Could not initialize SBERT model '%s'", model_name)
            raise ModelUnavailableError(f"SBERT model '{model_name}' could not be initialized.") from exc


def sbert_available(model_name: str = MODEL_NAME) -> bool:
    """Report whether the model is loaded or cached locally without forcing a download."""
    if model_name in _MODELS:
        return True
    if model_name in _MODEL_ERRORS:
        return False
    repo_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    try:
        cached = try_to_load_from_cache(repo_id=repo_id, filename="config.json")
        return isinstance(cached, str)
    except Exception:
        return False


def clear_embedding_cache() -> None:
    """Free cached sentence embeddings when needed on low-RAM machines."""
    with _CACHE_LOCK:
        _EMBEDDING_CACHE.clear()


def _cache_get(model_name: str, text: str) -> np.ndarray | None:
    key = (model_name, text)
    with _CACHE_LOCK:
        vec = _EMBEDDING_CACHE.get(key)
        if vec is not None:
            _EMBEDDING_CACHE.move_to_end(key)
        return vec


def _cache_put(model_name: str, text: str, vector: np.ndarray) -> None:
    key = (model_name, text)
    with _CACHE_LOCK:
        _EMBEDDING_CACHE[key] = vector
        _EMBEDDING_CACHE.move_to_end(key)
        if len(_EMBEDDING_CACHE) > MAX_CACHED_EMBEDDINGS:
            _EMBEDDING_CACHE.popitem(last=False)


def generate_embeddings(sentences, model_name: str = MODEL_NAME, batch_size: int = 32):
    """Generate L2-normalized SBERT embeddings with batching and per-text caching."""
    texts = [str(sentence["text"]) for sentence in sentences]
    if not texts:
        return np.empty((0, 0))

    cached_vectors: dict[int, np.ndarray] = {}
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    unique_missing_positions: dict[str, int] = {}

    for idx, text in enumerate(texts):
        vec = _cache_get(model_name, text)
        if vec is not None:
            cached_vectors[idx] = vec
        else:
            missing_indices.append(idx)
            if text not in unique_missing_positions:
                unique_missing_positions[text] = len(missing_texts)
                missing_texts.append(text)

    if missing_texts:
        model = get_model(model_name)
        encoded = model.encode(
            missing_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        local_encoded: dict[str, np.ndarray] = {}
        for text, vec in zip(missing_texts, encoded):
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            local_encoded[text] = arr
            _cache_put(model_name, text, arr)
        for idx in missing_indices:
            cached_vectors[idx] = local_encoded[texts[idx]]

    ordered = [np.asarray(cached_vectors[i], dtype=np.float32).reshape(-1) for i in range(len(texts))]
    return np.stack(ordered, axis=0)


def calculate_sbert_similarity(source_sentences, submitted_sentences, model_name: str = MODEL_NAME):
    """Calculate pairwise semantic cosine similarity between source and submitted texts."""
    if not source_sentences or not submitted_sentences:
        return np.zeros((len(source_sentences), len(submitted_sentences)))

    source_embeddings = generate_embeddings(source_sentences, model_name=model_name)
    submitted_embeddings = generate_embeddings(submitted_sentences, model_name=model_name)
    return cosine_similarity(source_embeddings, submitted_embeddings)

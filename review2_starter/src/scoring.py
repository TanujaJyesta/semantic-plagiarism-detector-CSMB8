"""Lexical, semantic and hybrid passage-pair scoring."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

def fit_tfidf(train_texts: list[str]):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), norm="l2")
    vectorizer.fit(train_texts)
    return vectorizer

def tfidf_scores(vectorizer, left: list[str], right: list[str]) -> np.ndarray:
    x = vectorizer.transform(left)
    y = vectorizer.transform(right)
    return cosine_similarity(x, y).diagonal()

def sbert_scores(model, left: list[str], right: list[str]) -> np.ndarray:
    a = model.encode(left, convert_to_numpy=True, normalize_embeddings=True)
    b = model.encode(right, convert_to_numpy=True, normalize_embeddings=True)
    return np.clip(np.sum(a * b, axis=1), 0.0, 1.0)

def hybrid_scores(lexical: np.ndarray, semantic: np.ndarray, alpha: float) -> np.ndarray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    return alpha * semantic + (1.0 - alpha) * lexical

def binary_metrics(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "threshold": float(threshold),
    }

def select_alpha_threshold(y_true, lexical, semantic,
                           alphas=None, thresholds=None) -> dict:
    """Select alpha and threshold on validation data only."""
    alphas = np.arange(0.0, 1.01, 0.1) if alphas is None else alphas
    thresholds = np.arange(0.1, 1.0, 0.01) if thresholds is None else thresholds
    best = None
    for alpha in alphas:
        scores = hybrid_scores(lexical, semantic, float(alpha))
        for threshold in thresholds:
            result = binary_metrics(y_true, scores, float(threshold))
            candidate = {"alpha": float(alpha), **result}
            if best is None or candidate["f1"] > best["f1"]:
                best = candidate
    return best

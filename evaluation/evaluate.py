"""Reproducible evaluation suite: validation tuning, 5-method test comparison, and hard-negatives."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from backend.config import DETECTION_METHODS
from backend.services.nlp_utils import detect_polarity_conflict
from backend.services.sbert_model import MODEL_NAME, MPNET_MODEL_NAME, generate_embeddings
from backend.services.tfidf_model import calculate_tfidf_similarity
from backend.services.preprocessing import normalize_for_tfidf
from evaluation.pan13_loader import EvaluationPair, load_pan13_corpus


DEFAULT_PAN13_DIR = Path("/Users/munagalajagadeeswar/Downloads/pan13-text-alignment-test-and-training")
DEFAULT_HARD_NEGATIVES = Path(__file__).resolve().parent.parent / "data" / "eval" / "hard_negatives.json"
DEFAULT_REPORT_PATH = Path(__file__).resolve().parent.parent / "results" / "evaluation_report.json"


def _pair_tfidf_scores(pairs: list[EvaluationPair]) -> np.ndarray:
    """Compute diagonal TF-IDF cosine similarity for each pair cleanly."""
    scores = np.zeros(len(pairs), dtype=float)
    for idx, pair in enumerate(pairs):
        src = [{"tfidf_text": normalize_for_tfidf(pair.source_text)}]
        susp = [{"tfidf_text": normalize_for_tfidf(pair.suspicious_text)}]
        scores[idx] = float(calculate_tfidf_similarity(src, susp)[0][0])
    return scores


def _pair_sbert_scores(pairs: list[EvaluationPair], model_name: str) -> np.ndarray:
    """Batch-encode source and suspicious passages once and return diagonal cosine similarities."""
    if not pairs:
        return np.zeros(0, dtype=float)
    src_items = [{"text": pair.source_text} for pair in pairs]
    susp_items = [{"text": pair.suspicious_text} for pair in pairs]
    src_emb = generate_embeddings(src_items, model_name=model_name, batch_size=32)
    susp_emb = generate_embeddings(susp_items, model_name=model_name, batch_size=32)
    # Embeddings are L2-normalized, so row-wise dot product equals cosine similarity.
    return np.sum(src_emb * susp_emb, axis=1)


def _precompute_signals(pairs: list[EvaluationPair], use_mpnet: bool = True) -> dict[str, np.ndarray]:
    signals: dict[str, np.ndarray] = {
        "tfidf": _pair_tfidf_scores(pairs),
        "minilm": _pair_sbert_scores(pairs, MODEL_NAME),
        "labels": np.array([pair.label for pair in pairs], dtype=int),
    }
    if use_mpnet:
        signals["mpnet"] = _pair_sbert_scores(pairs, MPNET_MODEL_NAME)
    return signals


def _combine_scores(method: str, signals: dict[str, np.ndarray], alpha: float) -> np.ndarray:
    if method == "tfidf_only":
        return signals["tfidf"]
    if method == "minilm_only":
        return signals["minilm"]
    if method == "mpnet_only":
        return signals["mpnet"]
    if method == "hybrid_minilm":
        return alpha * signals["minilm"] + (1.0 - alpha) * signals["tfidf"]
    if method == "hybrid_mpnet":
        return alpha * signals["mpnet"] + (1.0 - alpha) * signals["tfidf"]
    raise ValueError(f"Unsupported method: {method}")


def _tune_on_validation(method: str, val_signals: dict[str, np.ndarray]) -> tuple[float, float, float]:
    """Select best alpha (for hybrids) and threshold exclusively on validation pairs."""
    y_val = val_signals["labels"]
    alphas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] if method.startswith("hybrid_") else (
        [0.0] if method == "tfidf_only" else [1.0]
    )
    thresholds = np.round(np.arange(0.25, 0.86, 0.025), 4)

    best_f1 = -1.0
    best_alpha = alphas[0]
    best_threshold = 0.50

    for alpha in alphas:
        scores = _combine_scores(method, val_signals, alpha)
        for threshold in thresholds:
            preds = (scores >= threshold).astype(int)
            score_f1 = float(f1_score(y_val, preds, zero_division=0))
            if score_f1 > best_f1:
                best_f1 = score_f1
                best_alpha = float(alpha)
                best_threshold = float(threshold)

    return best_alpha, best_threshold, round(best_f1, 4)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "total_samples": int(len(y_true)),
    }


def _category_breakdown(pairs: list[EvaluationPair], preds: np.ndarray) -> dict[str, dict]:
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for pair, pred in zip(pairs, preds):
        grouped[pair.category].append((pair.label, int(pred)))

    breakdown: dict[str, dict] = {}
    for category, items in sorted(grouped.items()):
        total = len(items)
        correct = sum(1 for y, p in items if y == p)
        flagged = sum(1 for _y, p in items if p == 1)
        breakdown[category] = {
            "count": total,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "flagged_rate": round(flagged / total, 4) if total else 0.0,
        }
    return breakdown


def _evaluate_hard_negatives(
    hard_neg_path: Path,
    tuned_params: dict[str, tuple[float, float]],
    methods: list[str],
) -> dict:
    raw = json.loads(hard_neg_path.read_text(encoding="utf-8"))
    pairs = [
        EvaluationPair(
            pair_id=item["id"],
            source_text=item["text_a"],
            suspicious_text=item["text_b"],
            label=int(item["label"]),
            category=item.get("type", "hard_negative"),
            obfuscation="hard_negative",
        )
        for item in raw
    ]
    signals = _precompute_signals(pairs, use_mpnet=("mpnet_only" in methods or "hybrid_mpnet" in methods))
    conflicts = [detect_polarity_conflict(p.source_text, p.suspicious_text) for p in pairs]

    results: dict[str, dict] = {}
    for method in methods:
        alpha, threshold = tuned_params[method]
        scores = _combine_scores(method, signals, alpha)
        raw_preds = (scores >= threshold).astype(int)
        guarded_preds = np.array([
            0 if conflicts[i]["has_conflict"] else int(raw_preds[i])
            for i in range(len(pairs))
        ])
        total = len(pairs)
        raw_fp = int(np.sum(raw_preds == 1))
        guarded_fp = int(np.sum(guarded_preds == 1))
        results[method] = {
            "total_hard_negatives": total,
            "threshold_used": threshold,
            "alpha_used": alpha,
            "without_polarity_guard": {
                "false_positives": raw_fp,
                "false_positive_rate": round(raw_fp / total, 4) if total else 0.0,
            },
            "with_polarity_guard": {
                "false_positives": guarded_fp,
                "false_positive_rate": round(guarded_fp / total, 4) if total else 0.0,
            },
        }
    return results


def run_evaluation(
    pan13_root: Path = DEFAULT_PAN13_DIR,
    hard_negatives_path: Path = DEFAULT_HARD_NEGATIVES,
    output_path: Path = DEFAULT_REPORT_PATH,
    max_per_category: int = 35,
    include_mpnet: bool = True,
) -> dict:
    """Run validation-tuned 5-method evaluation on PAN 2013 + hard-negative ablation."""
    train_corpus = pan13_root / "pan13-text-alignment-training-corpus-2013-01-21"
    test_corpus = pan13_root / "pan13-text-alignment-test-corpus2-2013-01-21"

    val_pairs = load_pan13_corpus(train_corpus, max_per_category=max_per_category)
    test_pairs = load_pan13_corpus(test_corpus, max_per_category=max_per_category)
    if not val_pairs or not test_pairs:
        raise RuntimeError("PAN 2013 validation or test pairs could not be loaded.")

    methods = list(DETECTION_METHODS) if include_mpnet else ["tfidf_only", "minilm_only", "hybrid_minilm"]

    val_signals = _precompute_signals(val_pairs, use_mpnet=include_mpnet)
    test_signals = _precompute_signals(test_pairs, use_mpnet=include_mpnet)
    y_test = test_signals["labels"]

    approach_results: dict[str, dict] = {}
    tuned_params: dict[str, tuple[float, float]] = {}

    for method in methods:
        alpha, threshold, val_f1 = _tune_on_validation(method, val_signals)
        tuned_params[method] = (alpha, threshold)

        test_scores = _combine_scores(method, test_signals, alpha)
        test_preds = (test_scores >= threshold).astype(int)
        metrics = _compute_metrics(y_test, test_preds)
        breakdown = _category_breakdown(test_pairs, test_preds)

        approach_results[method] = {
            "tuned_on_validation": {
                "alpha": alpha,
                "threshold": threshold,
                "validation_f1": val_f1,
            },
            "test_metrics": metrics,
            "by_paraphrase_category": breakdown,
        }

    hard_neg_report = (
        _evaluate_hard_negatives(hard_negatives_path, tuned_params, methods)
        if hard_negatives_path.is_file()
        else {}
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "PAN 2013 Text Alignment Corpus",
            "validation_source": str(train_corpus.name),
            "test_source": str(test_corpus.name),
            "validation_pair_count": len(val_pairs),
            "test_pair_count": len(test_pairs),
            "max_per_category": max_per_category,
            "note": "Thresholds and alpha were tuned strictly on the training/validation split; test metrics are from held-out test-corpus2.",
        },
        "approaches": approach_results,
        "hard_negatives": hard_neg_report,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate 5 plagiarism detection approaches on PAN 2013.")
    parser.add_argument("--pan13-dir", type=Path, default=DEFAULT_PAN13_DIR)
    parser.add_argument("--max-per-category", type=int, default=40)
    parser.add_argument("--skip-mpnet", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    report = run_evaluation(
        pan13_root=args.pan13_dir,
        max_per_category=args.max_per_category,
        include_mpnet=not args.skip_mpnet,
        output_path=args.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

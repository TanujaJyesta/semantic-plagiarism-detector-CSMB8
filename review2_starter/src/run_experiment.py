"""Run a controlled pairwise experiment from a prepared CSV file.

CSV columns: left_text,right_text,label,split
split values: train,validation,test
label: 1=plagiarised, 0=not plagiarised
"""
import argparse
import json
from pathlib import Path
import pandas as pd
from sentence_transformers import SentenceTransformer
from scoring import fit_tfidf, tfidf_scores, sbert_scores, hybrid_scores
from scoring import binary_metrics, select_alpha_threshold

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Prepared pairwise dataset CSV")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    required = {"left_text", "right_text", "label", "split"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    if not set(data["split"]).issuperset({"train", "validation", "test"}):
        raise ValueError("CSV must contain train, validation and test rows.")

    train = data[data.split == "train"]
    val = data[data.split == "validation"]
    test = data[data.split == "test"]

    # Fit the lexical vocabulary on training text only to avoid test leakage.
    vectorizer = fit_tfidf(
        train.left_text.astype(str).tolist() + train.right_text.astype(str).tolist()
    )
    model = SentenceTransformer(args.model)

    def scores(frame):
        left = frame.left_text.astype(str).tolist()
        right = frame.right_text.astype(str).tolist()
        return (
            tfidf_scores(vectorizer, left, right),
            sbert_scores(model, left, right),
        )

    val_l, val_m = scores(val)
    chosen = select_alpha_threshold(val.label.tolist(), val_l, val_m)
    test_l, test_m = scores(test)
    alpha, threshold = chosen["alpha"], chosen["threshold"]
    test_h = hybrid_scores(test_l, test_m, alpha)

    report = {
        "selection": "alpha and threshold selected on validation only",
        "model": args.model,
        "validation_choice": chosen,
        "test_metrics": {
            "tfidf_only": binary_metrics(test.label, test_l, threshold),
            "sbert_only": binary_metrics(test.label, test_m, threshold),
            "hybrid": binary_metrics(test.label, test_h, threshold),
        },
        "note": "Threshold is selected on validation for hybrid; report separately tuned single-model baselines in a full protocol.",
    }
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiment_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame({
        "left_text": test.left_text,
        "right_text": test.right_text,
        "label": test.label,
        "tfidf_score": test_l,
        "sbert_score": test_m,
        "hybrid_score": test_h,
        "prediction": (test_h >= threshold).astype(int),
    }).to_csv(out / "test_predictions.csv", index=False)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

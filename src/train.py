"""Train the hybrid detector and evaluate it.

Usage:
    python -m src.train                     # uses/generates demo data
    python -m src.train --data data/my.csv  # your CSV with feature columns
                                            # and an optional `label` column

Training is unsupervised: the model only ever learns from normal traffic.
Labels, when present, are used only to report evaluation metrics.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from src.generate_sample_data import FEATURES, generate
from src.model import HybridAnomalyDetector


def load_data(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    print(f"{path} not found — generating synthetic demo data instead.")
    data = generate()
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sample_traffic.csv")
    parser.add_argument("--model-out", default="models/hybrid_detector.pkl")
    parser.add_argument("--metrics-out", default="results/metrics.json")
    args = parser.parse_args()

    data = load_data(Path(args.data))
    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        raise SystemExit(f"Dataset is missing feature columns: {missing}")

    has_labels = "label" in data.columns
    normal = data[data["label"] == 0] if has_labels else data
    train_normal, val_normal = train_test_split(normal, test_size=0.25, random_state=42)

    detector = HybridAnomalyDetector(feature_names=FEATURES)
    detector.fit(
        train_normal[FEATURES].to_numpy(dtype=float),
        val_normal[FEATURES].to_numpy(dtype=float),
    )
    print(f"Hybrid-score threshold (95th pct of normal): {detector.threshold:.3f}")

    metrics: dict = {"threshold": detector.threshold, "rows": int(len(data))}
    if has_labels:
        scores = detector.anomaly_score(data[FEATURES].to_numpy(dtype=float))
        predictions = (scores > detector.threshold).astype(int)
        print("\nClassification report (labels used for evaluation only):")
        print(classification_report(data["label"], predictions, target_names=["normal", "attack"]))
        print("Confusion matrix [[TN, FP], [FN, TP]]:")
        print(confusion_matrix(data["label"], predictions))
        metrics["roc_auc"] = float(roc_auc_score(data["label"], scores))
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")

    model_path = Path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as fh:
        pickle.dump(detector, fh)
    print(f"\nSaved model to {model_path}")

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()

"""Score new network-traffic rows with a trained hybrid detector.

Usage:
    python -m src.predict --data data/sample_traffic.csv --output results/predictions.csv
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV with the feature columns")
    parser.add_argument("--model", default="models/hybrid_detector.pkl")
    parser.add_argument("--output", default="results/predictions.csv")
    args = parser.parse_args()

    with Path(args.model).open("rb") as fh:
        detector = pickle.load(fh)

    data = pd.read_csv(args.data)
    missing = [c for c in detector.feature_names if c not in data.columns]
    if missing:
        raise SystemExit(f"Input is missing feature columns: {missing}")

    x = data[detector.feature_names].to_numpy(dtype=float)
    data["anomaly_score"] = detector.anomaly_score(x)
    data["prediction"] = detector.predict(x)  # 1 = anomalous, 0 = normal

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)
    flagged = int(data["prediction"].sum())
    print(f"Flagged {flagged} of {len(data)} rows as anomalous. Wrote {output}")


if __name__ == "__main__":
    main()

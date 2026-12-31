"""Evaluate a trained SENTINEL-X model on a labeled CSV.

Usage:
    python scripts/evaluate.py --data data/samples/demo_transactions.csv
    python scripts/evaluate.py --data <csv> --model models/sentinelx_xgb.joblib

Metrics on synthetic demo data are NOT real-world performance; they only
show the pipeline runs end to end. Real evaluation needs the real labeled
Kaggle creditcardfraud CSV supplied by the operator.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import ROOT
from src.data.loader import validate
from src.models.predict import Predictor
from src.models.train import evaluate

DISCLAIMER = (
    "SYNTHETIC-DEMO NOTICE: if the input is demo data, these metrics are "
    "inflated by design and must never be quoted as real performance."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Labeled CSV (creditcardfraud schema)")
    parser.add_argument(
        "--model",
        default=str(ROOT / "models/sentinelx_xgb.joblib"),
        help="Trained model bundle path",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold (default: threshold stored in the bundle)",
    )
    args = parser.parse_args(argv)

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"error: data file not found: {data_path}", file=sys.stderr)
        return 2
    try:
        predictor = Predictor(args.model)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    df = pd.read_csv(data_path)
    validate(df)
    probs = predictor.score_batch(df)
    threshold = predictor.threshold if args.threshold is None else args.threshold
    metrics = evaluate(df["Class"].values, probs, threshold)
    print(json.dumps({"rows": len(df), "model_version": predictor.version, **metrics}, indent=2))
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

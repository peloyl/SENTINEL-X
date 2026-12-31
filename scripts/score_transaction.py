"""Score transactions from a CSV/JSON file through the SENTINEL-X pipeline.

Usage:
    python scripts/score_transaction.py --input transactions.csv
    python scripts/score_transaction.py --input transactions.json --model models/sentinelx_xgb.joblib

Input rows use the creditcardfraud schema (Time, Amount, V1..V28). Output is
JSON per row: model score, triggered rules, final risk, recommendation and
plain-language reasoning. Velocity history is unavailable for single-file
input and is reported as such, never simulated.

SENTINEL-X is a synthetic-demo MVP: scores come from a model trained on
synthetic demo data and must not be read as real-world performance.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT  # noqa: E402
from src.models.predict import Predictor  # noqa: E402
from src.reasoning.engine import generate_reasoning  # noqa: E402
from src.risk.engine import aggregate  # noqa: E402
from src.rules.engine import RuleEngine  # noqa: E402

DISCLAIMER = (
    "Synthetic-demo MVP: model trained on synthetic demo data; "
    "scores are not real-world performance evidence."
)
FEATURES = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]


def load_rows(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        rows = data if isinstance(data, list) else [data]
    elif path.suffix.lower() == ".csv":
        import pandas as pd

        rows = pd.read_csv(path).to_dict("records")
    else:
        raise ValueError(f"Unsupported input type: {path.suffix} (use .csv or .json)")
    cleaned = []
    for row in rows:
        missing = [f for f in ("Time", "Amount") if f not in row]
        if missing:
            raise ValueError(f"Row is missing required field(s): {', '.join(missing)}")
        cleaned.append({f: float(row.get(f, 0.0)) for f in FEATURES})
    return cleaned


def score_rows(rows: list[dict], predictor, rule_engine) -> list[dict]:
    results = []
    for row in rows:
        model_score = predictor.score(row)
        feats = {**row, "hour": int((row["Time"] // 3600) % 24)}
        rule_result = rule_engine.evaluate(feats)
        # No per-user history in a single file: velocity is unavailable,
        # so aggregate() renormalizes weights without it.
        velocity = {"available": False, "simulated": False, "score": 0.0}
        risk = aggregate(
            model_score, rule_result["score"], 0.0, velocity_available=False
        )
        reasoning = generate_reasoning(
            risk, {"contributions": []}, rule_result, velocity, row["Amount"]
        )
        results.append(
            {
                "model_score": model_score,
                "rule_score": rule_result["score"],
                "triggered_rules": rule_result["triggered"],
                "final_score": risk["final_score"],
                "risk_level": risk["level"],
                "recommendation": risk["recommendation"],
                "velocity_available": False,
                "reasoning": reasoning,
                "disclaimer": DISCLAIMER,
            }
        )
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV or JSON file of transactions")
    parser.add_argument(
        "--model",
        default=str(ROOT / "models/sentinelx_xgb.joblib"),
        help="Trained model bundle (default: models/sentinelx_xgb.joblib)",
    )
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 2
    if not Path(args.model).exists():
        print(
            "Trained model not found. Run: python scripts/train_model.py",
            file=sys.stderr,
        )
        return 2
    try:
        rows = load_rows(input_path)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2

    predictor = Predictor(args.model)
    rule_engine = RuleEngine(ROOT / "configs/rules.yaml")
    print(json.dumps(score_rows(rows, predictor, rule_engine), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

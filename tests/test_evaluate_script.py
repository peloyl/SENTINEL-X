"""scripts/evaluate.py on synthetic demo data (metrics are not real)."""
import json

from scripts.evaluate import main
from src.data.loader import generate_synthetic_demo
from src.models.train import train_all


def test_evaluate_script_runs(tmp_path, capsys):
    df = generate_synthetic_demo(600)
    train_all(df, tmp_path / "models")
    csv_path = tmp_path / "demo.csv"
    df.to_csv(csv_path, index=False)

    rc = main(
        [
            "--data",
            str(csv_path),
            "--model",
            str(tmp_path / "models/sentinelx_xgb.joblib"),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    metrics = json.loads(out.split("SYNTHETIC-DEMO NOTICE")[0])
    assert metrics["rows"] == 600
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert "SYNTHETIC-DEMO NOTICE" in out


def test_evaluate_script_missing_data(tmp_path):
    rc = main(["--data", str(tmp_path / "nope.csv")])
    assert rc == 2

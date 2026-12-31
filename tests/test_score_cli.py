import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from score_transaction import DISCLAIMER, load_rows, main, score_rows  # noqa: E402

from src.config import ROOT  # noqa: E402
from src.rules.engine import RuleEngine  # noqa: E402


class FakePredictor:
    def score(self, row):
        return 0.9 if row["Amount"] > 1000 else 0.1


def _row(amount=50.0):
    row = {"Time": 3600.0, "Amount": amount}
    row.update({f"V{i}": 0.0 for i in range(1, 29)})
    return row


def test_score_rows_shape_and_disclaimer():
    engine = RuleEngine(ROOT / "configs/rules.yaml")
    [result] = score_rows([_row()], FakePredictor(), engine)
    assert result["model_score"] == 0.1
    assert result["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert result["velocity_available"] is False
    assert "UNAVAILABLE" in result["reasoning"]
    assert result["disclaimer"] == DISCLAIMER


def test_score_rows_high_amount_scores_higher():
    engine = RuleEngine(ROOT / "configs/rules.yaml")
    low, high = score_rows([_row(10.0), _row(5000.0)], FakePredictor(), engine)
    assert high["final_score"] > low["final_score"]


def test_load_rows_json_and_csv(tmp_path):
    j = tmp_path / "tx.json"
    j.write_text(json.dumps([_row(), _row(2000.0)]))
    assert len(load_rows(j)) == 2
    c = tmp_path / "tx.csv"
    c.write_text("Time,Amount\n3600,50\n")
    [row] = load_rows(c)
    assert row["Amount"] == 50.0 and row["V28"] == 0.0


def test_load_rows_missing_field_raises(tmp_path):
    j = tmp_path / "bad.json"
    j.write_text(json.dumps([{"Time": 1.0}]))
    with pytest.raises(ValueError, match="Amount"):
        load_rows(j)


def test_main_missing_input_exits_2(tmp_path):
    assert main(["--input", str(tmp_path / "nope.csv")]) == 2


def test_main_missing_model_exits_2(tmp_path):
    j = tmp_path / "tx.json"
    j.write_text(json.dumps([_row()]))
    assert main(["--input", str(j), "--model", str(tmp_path / "nope.joblib")]) == 2

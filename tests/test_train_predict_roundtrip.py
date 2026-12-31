"""Train/predict roundtrip on synthetic demo data.

Verifies the bundle contract (model, calibrator, preprocessor, threshold,
features, version) survives save/load. Demo metrics are not real
performance and are deliberately not asserted here.
"""
import json

import pandas as pd
import pytest

from src.data.loader import generate_synthetic_demo
from src.models.predict import Predictor
from src.models.train import train_all


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    df = generate_synthetic_demo(800)
    report = train_all(df, out)
    return df, out, report


def test_bundle_roundtrip_scores_in_range(trained):
    df, out, _ = trained
    pred = Predictor(out / "sentinelx_xgb.joblib")
    probs = pred.score_batch(df.head(50))
    assert len(probs) == 50
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
    single = pred.score(df.iloc[0].to_dict())
    assert 0.0 <= single <= 1.0
    assert pred.version
    assert 0.0 <= pred.threshold <= 1.0
    assert pred.features


def test_empty_batch_scores_empty(trained):
    _, out, _ = trained
    pred = Predictor(out / "sentinelx_xgb.joblib")
    assert len(pred.score_batch(pd.DataFrame())) == 0


def test_missing_bundle_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_model"):
        Predictor(tmp_path / "missing.joblib")


def test_evaluation_report_written(trained):
    _, out, report = trained
    on_disk = json.loads((out / "evaluation_report.json").read_text())
    assert on_disk["dataset_rows"] == report["dataset_rows"] == 800
    assert on_disk["train_rows"] + on_disk["valid_rows"] + on_disk["test_rows"] == 800
    assert (out / "sentinelx_lr.joblib").exists()

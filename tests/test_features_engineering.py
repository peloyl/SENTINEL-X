import numpy as np
import pandas as pd

from src.features.engineering import (
    FEATURES,
    MODEL_FEATURES,
    Preprocessor,
    add_features,
)


def _df(times, amounts):
    data = {f: [0.0] * len(times) for f in FEATURES}
    data["Time"] = times
    data["Amount"] = amounts
    return pd.DataFrame(data)


def test_hour_wraps_at_24():
    out = add_features(_df([0, 3600, 86400, 90000], [1, 1, 1, 1]))
    assert list(out["hour"]) == [0, 1, 0, 1]


def test_log_amount_clips_negative():
    out = add_features(_df([0, 0], [-5.0, 0.0]))
    assert list(out["log_amount"]) == [0.0, 0.0]


def test_preprocessor_transform_shape_and_columns():
    train = _df([0, 3600, 7200], [10.0, 20.0, 30.0])
    X, full = Preprocessor().fit(train).transform(train)
    assert list(X.columns) == MODEL_FEATURES
    assert len(X) == 3 and "amount_z" in full.columns


def test_preprocessor_constant_amount_std_fallback():
    train = _df([0, 3600], [50.0, 50.0])
    prep = Preprocessor().fit(train)
    assert prep.amount_std_ == 1.0
    _, full = prep.transform(train)
    assert np.allclose(full["amount_z"], 0.0)

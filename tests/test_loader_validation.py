"""Validation error tests for src/data/loader.py (synthetic data only)."""
import pytest

from src.data.loader import generate_synthetic_demo, validate


def _demo():
    return generate_synthetic_demo(500)


def test_valid_demo_passes():
    info = validate(_demo())
    assert info["rows"] == 500
    assert set(info["class_counts"]) <= {0, 1}


def test_missing_class_column_is_a_clear_error():
    df = _demo().drop(columns=["Class"])
    with pytest.raises(ValueError, match="Missing columns.*Class"):
        validate(df)


def test_missing_amount_column_is_a_clear_error():
    df = _demo().drop(columns=["Amount"])
    with pytest.raises(ValueError, match="Missing columns.*Amount"):
        validate(df)


def test_negative_amount_is_a_clear_error():
    df = _demo()
    df.loc[df.index[0], "Amount"] = -5.0
    with pytest.raises(ValueError, match="Amount must be non-negative"):
        validate(df)


def test_unexpected_class_value_is_a_clear_error():
    df = _demo()
    df.loc[df.index[0], "Class"] = 2
    with pytest.raises(ValueError, match="Class must contain only 0"):
        validate(df)


def test_non_numeric_column_is_a_clear_error():
    df = _demo()
    df["V1"] = "not-a-number"
    with pytest.raises(ValueError, match="Non-numeric columns.*V1"):
        validate(df)

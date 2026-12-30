"""Tests for PSI drift monitoring (src/monitoring/drift.py).

PSI measures data drift only, not concept drift. All data here is
synthetic and generated in-test; nothing here is a performance claim.
"""
import numpy as np
import pandas as pd

from src.monitoring.drift import drift_report, psi


def _normal(seed=0, n=5000, mean=0.0, std=1.0):
    return np.random.default_rng(seed).normal(mean, std, n)


def test_psi_identical_distribution_is_near_zero():
    sample = _normal()
    assert psi(sample, sample.copy()) < 1e-9


def test_psi_same_distribution_different_sample_is_small():
    assert psi(_normal(seed=1), _normal(seed=2)) < 0.1


def test_psi_shifted_distribution_is_large():
    assert psi(_normal(mean=0.0), _normal(mean=2.0)) > 0.25


def test_psi_constant_feature_returns_zero():
    # Fewer than 3 unique quantile edges: documented degenerate case.
    assert psi(np.ones(100), np.ones(100)) == 0.0


def test_drift_report_statuses():
    reference = pd.DataFrame(
        {"stable_f": _normal(seed=3), "shifted_f": _normal(seed=4)}
    )
    current = pd.DataFrame(
        {"stable_f": _normal(seed=5), "shifted_f": _normal(seed=6, mean=2.0)}
    )
    report = {row["feature"]: row for row in drift_report(
        reference, current, ["stable_f", "shifted_f"]
    )}
    assert report["stable_f"]["status"] == "stable"
    assert report["stable_f"]["psi"] < 0.1
    assert report["shifted_f"]["status"] == "significant"
    assert report["shifted_f"]["psi"] > 0.25


def test_drift_report_moderate_band():
    reference = pd.DataFrame({"f": _normal(seed=7)})
    # A modest mean shift lands in the 0.1-0.25 "moderate" band.
    current = pd.DataFrame({"f": _normal(seed=8, mean=0.45)})
    (row,) = drift_report(reference, current, ["f"])
    assert 0.1 < row["psi"] <= 0.25
    assert row["status"] == "moderate"


def test_drift_report_ignores_nan_rows():
    reference = pd.DataFrame({"f": _normal(seed=9)})
    current_values = _normal(seed=10)
    current_values[:50] = np.nan
    current = pd.DataFrame({"f": current_values})
    (row,) = drift_report(reference, current, ["f"])
    assert row["status"] == "stable"

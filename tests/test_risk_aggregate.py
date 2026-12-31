import pytest

from src.risk.engine import aggregate


def test_velocity_unavailable_renormalizes_weights():
    r = aggregate(1.0, 0.0, 1.0, weights=(0.6, 0.2, 0.2), velocity_available=False)
    assert r["weights"]["velocity"] == 0.0
    assert r["final_score"] == pytest.approx(0.75)


def test_zero_weights_fall_back_to_model_only():
    r = aggregate(0.42, 1.0, 1.0, weights=(0.0, 0.0, 0.0))
    assert r["final_score"] == pytest.approx(0.42)
    assert r["weights"] == {"model": 1.0, "rule": 0.0, "velocity": 0.0}


def test_threshold_boundaries_are_inclusive():
    assert aggregate(0.65, 0.0, 0.0, weights=(1, 0, 0),
                     thresholds=(0.35, 0.65))["level"] == "HIGH"
    assert aggregate(0.35, 0.0, 0.0, weights=(1, 0, 0),
                     thresholds=(0.35, 0.65))["level"] == "MEDIUM"
    assert aggregate(0.34, 0.0, 0.0, weights=(1, 0, 0),
                     thresholds=(0.35, 0.65))["level"] == "LOW"


def test_components_echo_inputs():
    r = aggregate(0.1, 0.2, 0.3)
    assert r["components"] == {"model": 0.1, "rule": 0.2, "velocity": 0.3}
    assert sum(r["weights"].values()) == pytest.approx(1.0)

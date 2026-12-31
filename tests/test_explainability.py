"""Explainability fallback ranking (importance-based, no SHAP required).

Contributions are model attributions, not probabilities or causal proof.
"""
import numpy as np
import pandas as pd

from src.explainability.shap_explainer import ShapExplainer

FEATURES = ["Amount", "V14", "V17", "hour"]


class _FakeModel:
    feature_importances_ = np.array([0.1, 0.6, 0.25, 0.05])


class _BareModel:
    pass


def _row():
    return pd.DataFrame([{"Amount": 1.0, "V14": -4.0, "V17": 1.0, "hour": 3.0}])


def test_fallback_contributions_ranked_by_magnitude():
    expl = ShapExplainer(_FakeModel(), FEATURES)
    expl._explainer = None  # force deterministic fallback path
    result = expl.explain(_row())
    assert result["method"] == "importance_fallback"
    magnitudes = [abs(c["shap_value"]) for c in result["contributions"]]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert result["contributions"][0]["feature"] == "V14"
    assert {c["feature"] for c in result["contributions"]} == set(FEATURES)


def test_global_importance_ranking():
    expl = ShapExplainer(_FakeModel(), FEATURES)
    ranked = expl.global_importance()
    assert [r["feature"] for r in ranked] == ["V14", "V17", "Amount", "hour"]
    assert ranked[0]["importance"] == 0.6


def test_global_importance_without_importances():
    expl = ShapExplainer(_BareModel(), FEATURES)
    assert expl.global_importance() == []


def test_fallback_zero_row_gives_zero_contributions():
    expl = ShapExplainer(_FakeModel(), FEATURES)
    expl._explainer = None
    zero = pd.DataFrame([{f: 0.0 for f in FEATURES}])
    result = expl.explain(zero)
    assert all(c["shap_value"] == 0.0 for c in result["contributions"])
    assert result["base_value"] == 0.0

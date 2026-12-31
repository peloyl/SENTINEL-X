from src.reasoning.engine import evidence_labels, generate_reasoning
from src.velocity.engine import VelocityEngine


def test_velocity_empty_history_unavailable():
    r = VelocityEngine().score([], 1000.0)
    assert r["available"] is False and r["score"] == 0.0 and r["count_in_window"] == 0


def test_velocity_window_boundaries_inclusive():
    v = VelocityEngine(window_minutes=10, high_count=5)
    r = v.score([400.0, 399.0, 1000.0, 1001.0], 1000.0)
    assert r["count_in_window"] == 2 and r["available"] is True


def test_velocity_score_capped_at_one():
    v = VelocityEngine(window_minutes=10, high_count=2)
    assert v.score([990.0, 995.0, 999.0], 1000.0)["score"] == 1.0


def test_simulated_velocity_labelled_not_available():
    r = VelocityEngine(high_count=5).simulated_score(5)
    assert r["simulated"] is True and r["available"] is False and r["score"] == 1.0


def _risk():
    return {"level": "HIGH", "final_score": 0.9, "recommendation": "Escalate.",
            "components": {"model": 0.8, "rule": 0.5, "velocity": 0.0}}


def test_reasoning_unavailable_velocity_makes_no_behavioural_claim():
    text = generate_reasoning(_risk(), {"contributions": []}, {"triggered": []},
                              {"available": False}, 10.0)
    assert "UNAVAILABLE" in text and "No rule indicators" in text


def test_reasoning_simulated_velocity_disclosed():
    text = generate_reasoning(_risk(), {"contributions": []}, {"triggered": []},
                              {"available": False, "simulated": True}, 10.0)
    assert "SIMULATED" in text


def test_evidence_labels_separate_sources():
    labels = evidence_labels(
        {"contributions": [{"feature": "V1", "shap_value": 0.1}]},
        {"triggered": [{"rule_id": "R1"}]},
        {"available": False, "simulated": True})
    assert labels["model_derived"] == ["V1"]
    assert labels["rule_derived"] == ["R1"]
    assert labels["observed_behavioral"] == []
    assert "device" in labels["unavailable"]

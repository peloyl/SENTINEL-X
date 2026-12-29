import pytest
from fastapi.testclient import TestClient

from api.main import app, get_db, get_predictor
from src.audit.db import AuditDB
from src.data.loader import generate_synthetic_demo
from src.models.predict import Predictor
from src.models.train import train_all


@pytest.fixture()
def api_client(tmp_path):
    df = generate_synthetic_demo(600)
    train_all(df, tmp_path / "models")
    pred = Predictor(tmp_path / "models/sentinelx_xgb.joblib")
    db = AuditDB(tmp_path / "audit.db")

    app.dependency_overrides[get_predictor] = lambda: pred
    app.dependency_overrides[get_db] = lambda: db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_health_with_and_without_model(tmp_path):
    db = AuditDB(tmp_path / "empty.db")
    app.dependency_overrides[get_predictor] = lambda: None
    app.dependency_overrides[get_db] = lambda: db
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is False
        r_score = client.post("/score", json={"Time": 100.0, "Amount": 50.0})
        assert r_score.status_code == 503
    app.dependency_overrides.clear()


def test_score_and_velocity(api_client):
    payload = {"transaction_id": 101, "Time": 3600.0, "Amount": 6000.0, "V14": -5.0}
    r = api_client.post("/score", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["velocity_available"] is False
    assert data["rule_score"] > 0
    assert any(rule["rule_id"] == "R002" for rule in data["triggered_rules"])
    assert 0.0 <= data["final_score"] <= 1.0

    # With velocity timestamps
    payload["velocity_timestamps"] = [3500.0, 3510.0, 3520.0, 3530.0, 3540.0]
    r2 = api_client.post("/score", json=payload)
    assert r2.status_code == 200
    assert r2.json()["velocity_available"] is True
    assert r2.json()["velocity_score"] == 1.0


def test_explain_endpoint(api_client):
    r = api_client.post("/explain", json={"Time": 7200.0, "Amount": 1200.0, "V14": -4.0})
    assert r.status_code == 200
    data = r.json()
    assert len(data["top_contributions"]) > 0
    assert "UNAVAILABLE" in data["reasoning"]
    assert "model_derived" in data["evidence"]


def test_decision_feedback_and_audit_verify(api_client):
    r_dec = api_client.post(
        "/decision",
        json={
            "transaction_id": 101,
            "action": "Confirm Fraud",
            "previous_risk": "HIGH",
            "comment": "API analyst review",
        },
    )
    assert r_dec.status_code == 200
    assert r_dec.json()["chain_valid"] is True

    r_fb = api_client.post(
        "/feedback",
        json={"transaction_id": 101, "verified_label": 1},
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["verified_label"] == 1

    r_ver = api_client.get("/audit/verify")
    assert r_ver.status_code == 200
    assert r_ver.json()["valid"] is True and r_ver.json()["total_events"] == 1


def test_validation_errors(api_client):
    bad_amt = api_client.post("/score", json={"Time": 10.0, "Amount": -5.0})
    assert bad_amt.status_code == 422

    bad_action = api_client.post(
        "/decision", json={"transaction_id": 1, "action": "InvalidAction"}
    )
    assert bad_action.status_code == 422

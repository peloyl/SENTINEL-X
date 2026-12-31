"""API edge cases: validation bounds and missing-model behaviour.

All payloads are synthetic; no real transaction data is used.
"""
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_db, get_predictor
from src.audit.db import AuditDB


@pytest.fixture()
def no_model_client(tmp_path):
    app.dependency_overrides[get_predictor] = lambda: None
    app.dependency_overrides[get_db] = lambda: AuditDB(tmp_path / "audit.db")
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_negative_time_rejected(no_model_client):
    r = no_model_client.post("/score", json={"Time": -1.0, "Amount": 10.0})
    assert r.status_code == 422


def test_missing_amount_rejected(no_model_client):
    r = no_model_client.post("/score", json={"Time": 10.0})
    assert r.status_code == 422


def test_feedback_label_out_of_range_rejected(no_model_client):
    r = no_model_client.post(
        "/feedback", json={"transaction_id": 1, "verified_label": 2}
    )
    assert r.status_code == 422


def test_explain_without_model_is_503(no_model_client):
    r = no_model_client.post("/explain", json={"Time": 10.0, "Amount": 10.0})
    assert r.status_code == 503
    assert "train_model" in r.json()["detail"]


def test_unknown_route_is_404(no_model_client):
    assert no_model_client.get("/no-such-route").status_code == 404


def test_health_shape_without_model(no_model_client):
    data = no_model_client.get("/health").json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is False
    assert data["model_version"] is None
    assert data["rules_version"]

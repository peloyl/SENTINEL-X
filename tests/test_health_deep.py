"""GET /health/deep diagnostics (synthetic-demo flag stays explicit)."""
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_db, get_predictor
from src.audit.db import AuditDB


@pytest.fixture()
def client(tmp_path):
    db = AuditDB(tmp_path / "audit.db")
    db.save_decision(1, "Confirm Fraud", "HIGH", "seed event")
    app.dependency_overrides[get_predictor] = lambda: None
    app.dependency_overrides[get_db] = lambda: db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health_deep_reports_components(client):
    r = client.get("/health/deep")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["synthetic_demo"] is True
    assert data["model_loaded"] is False
    assert data["rules_loaded"] >= 1
    assert data["database_reachable"] is True
    assert data["audit_chain_valid"] is True
    assert data["audit_events"] == 1
    assert data["project_version"]


def test_plain_health_unchanged(client):
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert "rules_version" in data

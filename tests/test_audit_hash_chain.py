"""Audit hash-chain integrity: genesis link, chaining and tamper detection."""
import sqlite3

from src.audit.db import AuditDB


def _db(tmp_path):
    return AuditDB(tmp_path / "audit.db")


def test_empty_chain_is_valid(tmp_path):
    result = _db(tmp_path).verify_audit_chain()
    assert result == {"valid": True, "total_events": 0, "broken_at_id": None}


def test_chain_links_from_genesis(tmp_path):
    db = _db(tmp_path)
    db.save_decision(1, "Confirm Fraud", "HIGH", "first")
    db.save_decision(2, "Mark as Legitimate", "LOW", "second")
    events = db.audit_events().sort_values("id")
    assert events.iloc[0]["prev_hash"] == "GENESIS"
    assert events.iloc[1]["prev_hash"] == events.iloc[0]["row_hash"]
    assert db.verify_audit_chain()["valid"] is True
    assert db.verify_audit_chain()["total_events"] == 2


def test_tampered_detail_breaks_chain(tmp_path):
    db = _db(tmp_path)
    db.save_decision(1, "Confirm Fraud", "HIGH", "original")
    with sqlite3.connect(db.path) as c:
        c.execute("UPDATE audit_events SET detail='edited' WHERE id=1")
    result = db.verify_audit_chain()
    assert result["valid"] is False
    assert result["broken_at_id"] == 1


def test_tampered_prev_hash_breaks_chain(tmp_path):
    db = _db(tmp_path)
    db.save_decision(1, "Confirm Fraud", "HIGH", "first")
    db.save_decision(2, "Escalate for Review", "MEDIUM", "second")
    with sqlite3.connect(db.path) as c:
        c.execute("UPDATE audit_events SET prev_hash='FORGED' WHERE id=2")
    result = db.verify_audit_chain()
    assert result["valid"] is False
    assert result["broken_at_id"] == 2


def test_counts_reflect_decisions(tmp_path):
    db = _db(tmp_path)
    db.save_decision(1, "Confirm Fraud", "HIGH")
    db.save_decision(2, "Confirm Fraud", "HIGH")
    db.save_decision(3, "Escalate for Review", "MEDIUM")
    counts = db.counts()
    assert counts["decisions"] == 3
    assert counts["confirmed_fraud"] == 2
    assert counts["escalated"] == 1
    assert counts["legitimate"] == 0

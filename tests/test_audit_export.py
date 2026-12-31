import csv

import pytest

from src.audit.db import AuditDB


def _db(tmp_path):
    db = AuditDB(tmp_path / "audit.db")
    db.save_decision(1, "Confirm Fraud", "HIGH", "looks bad")
    db.save_decision(2, "Mark as Legitimate", "LOW", "")
    return db


def test_export_decisions_csv(tmp_path):
    db = _db(tmp_path)
    out = tmp_path / "decisions.csv"
    assert db.export_decisions_csv(out) == 2
    rows = list(csv.DictReader(out.open()))
    assert [r["action"] for r in rows] == ["Confirm Fraud", "Mark as Legitimate"]
    assert rows[0]["comment"] == "looks bad"


def test_export_audit_events_csv_includes_hash_chain(tmp_path):
    db = _db(tmp_path)
    out = tmp_path / "events.csv"
    assert db.export_audit_events_csv(out) == 2
    rows = list(csv.DictReader(out.open()))
    assert rows[0]["prev_hash"] == "GENESIS"
    assert rows[1]["prev_hash"] == rows[0]["row_hash"]


def test_export_empty_table_writes_header_only(tmp_path):
    db = AuditDB(tmp_path / "audit.db")
    out = tmp_path / "feedback.csv"
    assert db.export_csv("feedback", out) == 0
    assert out.read_text().strip().startswith("id,transaction_id")


def test_export_rejects_non_whitelisted_table(tmp_path):
    db = _db(tmp_path)
    with pytest.raises(ValueError, match="not exportable"):
        db.export_csv("sqlite_master", tmp_path / "x.csv")
    with pytest.raises(ValueError, match="not exportable"):
        db.export_csv("analyst_decisions; DROP TABLE feedback", tmp_path / "x.csv")

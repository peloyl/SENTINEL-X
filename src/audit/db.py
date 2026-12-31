
import csv
import hashlib
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _compute_hash(prev_hash: str, tx_id: int, event: str, detail: str, created_at: str) -> str:
    payload = f"{prev_hash}|{tx_id}|{event}|{detail}|{created_at}".encode()
    return hashlib.sha256(payload).hexdigest()


class AuditDB:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init(self):
        with self._conn() as c:
            c.executescript(
                """
            CREATE TABLE IF NOT EXISTS transactions(id INTEGER PRIMARY KEY, amount REAL, time REAL, source TEXT);
            CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id INTEGER, model_score REAL, final_score REAL, risk_level TEXT, model_version TEXT, created_at TEXT);
            CREATE TABLE IF NOT EXISTS analyst_decisions(id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id INTEGER, action TEXT, previous_risk TEXT, comment TEXT, created_at TEXT);
            CREATE TABLE IF NOT EXISTS audit_events(id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id INTEGER, event TEXT, detail TEXT, created_at TEXT, prev_hash TEXT, row_hash TEXT);
            CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id INTEGER, verified_label INTEGER, source TEXT, created_at TEXT);
            CREATE TABLE IF NOT EXISTS model_versions(version TEXT PRIMARY KEY, report TEXT, created_at TEXT);
            """
            )
            cols = {r[1] for r in c.execute("PRAGMA table_info(audit_events)").fetchall()}
            if "prev_hash" not in cols:
                c.execute("ALTER TABLE audit_events ADD COLUMN prev_hash TEXT")
            if "row_hash" not in cols:
                c.execute("ALTER TABLE audit_events ADD COLUMN row_hash TEXT")

    def log_prediction(self, tx_id, model_score, final_score, level, version):
        with self._conn() as c:
            c.execute(
                "INSERT INTO predictions(transaction_id,model_score,final_score,risk_level,model_version,created_at) VALUES(?,?,?,?,?,?)",
                (tx_id, model_score, final_score, level, version, _now()),
            )

    def save_decision(self, tx_id, action, previous_risk, comment=""):
        ts = _now()
        comment = comment or ""
        with self._conn() as c:
            c.execute(
                "INSERT INTO analyst_decisions(transaction_id,action,previous_risk,comment,created_at) VALUES(?,?,?,?,?)",
                (tx_id, action, previous_risk, comment, ts),
            )
            row = c.execute(
                "SELECT row_hash FROM audit_events ORDER BY id DESC LIMIT 1"
            ).fetchone()
            prev_hash = row[0] if row and row[0] else "GENESIS"
            row_hash = _compute_hash(prev_hash, int(tx_id), action, comment, ts)
            c.execute(
                "INSERT INTO audit_events(transaction_id,event,detail,created_at,prev_hash,row_hash) VALUES(?,?,?,?,?,?)",
                (tx_id, action, comment, ts, prev_hash, row_hash),
            )

    def verify_audit_chain(self) -> dict:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id, transaction_id, event, detail, created_at, prev_hash, row_hash FROM audit_events ORDER BY id ASC"
            ).fetchall()
        expected_prev = "GENESIS"
        for row_id, tx_id, event, detail, created_at, prev_hash, row_hash in rows:
            if prev_hash != expected_prev:
                return {"valid": False, "total_events": len(rows), "broken_at_id": row_id}
            expected_hash = _compute_hash(prev_hash, int(tx_id), event, detail or "", created_at)
            if row_hash != expected_hash:
                return {"valid": False, "total_events": len(rows), "broken_at_id": row_id}
            expected_prev = row_hash
        return {"valid": True, "total_events": len(rows), "broken_at_id": None}

    def save_feedback(self, tx_id, verified_label, source="manual_verified"):
        with self._conn() as c:
            c.execute(
                "INSERT INTO feedback(transaction_id,verified_label,source,created_at) VALUES(?,?,?,?)",
                (tx_id, verified_label, source, _now()),
            )

    def decisions(self):
        import pandas as pd

        with self._conn() as c:
            return pd.read_sql("SELECT * FROM analyst_decisions ORDER BY created_at DESC", c)

    def audit_events(self):
        import pandas as pd

        with self._conn() as c:
            return pd.read_sql("SELECT * FROM audit_events ORDER BY created_at DESC", c)

    def counts(self):
        with self._conn() as c:
            return {
                "decisions": c.execute("SELECT COUNT(*) FROM analyst_decisions").fetchone()[0],
                "confirmed_fraud": c.execute(
                    "SELECT COUNT(*) FROM analyst_decisions WHERE action='Confirm Fraud'"
                ).fetchone()[0],
                "legitimate": c.execute(
                    "SELECT COUNT(*) FROM analyst_decisions WHERE action='Mark as Legitimate'"
                ).fetchone()[0],
                "escalated": c.execute(
                    "SELECT COUNT(*) FROM analyst_decisions WHERE action='Escalate for Review'"
                ).fetchone()[0],
            }

    # Tables that may be exported; whitelist keeps export_csv from becoming
    # an arbitrary-SQL surface.
    EXPORTABLE_TABLES = (
        "transactions",
        "predictions",
        "analyst_decisions",
        "audit_events",
        "feedback",
        "model_versions",
    )

    def export_csv(self, table, path) -> int:
        """Export one whitelisted table to CSV, oldest first.

        Returns the number of data rows written. The audit store is
        application-level (hash-chained events), not tamper-proof storage.
        """
        if table not in self.EXPORTABLE_TABLES:
            raise ValueError(
                f"Table {table!r} is not exportable; "
                f"choose one of {', '.join(self.EXPORTABLE_TABLES)}"
            )
        with self._conn() as c:
            cursor = c.execute(f"SELECT * FROM {table} ORDER BY rowid ASC")
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            writer.writerows(rows)
        return len(rows)

    def export_decisions_csv(self, path) -> int:
        return self.export_csv("analyst_decisions", path)

    def export_audit_events_csv(self, path) -> int:
        return self.export_csv("audit_events", path)

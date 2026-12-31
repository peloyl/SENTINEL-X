"""SENTINEL-X REST API (FastAPI)
Run: uvicorn api.main:app --reload
"""
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.audit.db import AuditDB
from src.config import ROOT, get_settings
from src.explainability.shap_explainer import ShapExplainer
from src.models.predict import Predictor
from src.reasoning.engine import evidence_labels, generate_reasoning
from src.risk.engine import aggregate
from src.rules.engine import RuleEngine
from src.velocity.engine import VelocityEngine

app = FastAPI(
    title="SENTINEL-X API",
    description="Financial Fraud Detection, Reasoning & Intelligence REST API",
    version="1.1.0",
)


# --- Pydantic Schemas ---
class TransactionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    transaction_id: int | None = None
    Time: float = Field(ge=0.0)
    Amount: float = Field(ge=0.0)
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0
    velocity_timestamps: list[float] | None = None


class ScoreResponse(BaseModel):
    model_score: float
    rule_score: float
    velocity_score: float
    final_score: float
    risk_level: str
    recommendation: str
    triggered_rules: list[dict]
    weights: dict[str, float]
    velocity_available: bool
    model_version: str


class ExplainResponse(ScoreResponse):
    shap_method: str
    top_contributions: list[dict]
    reasoning: str
    evidence: dict


class DecisionRequest(BaseModel):
    transaction_id: int
    action: Literal["Mark as Legitimate", "Confirm Fraud", "Escalate for Review"]
    previous_risk: str = "UNKNOWN"
    comment: str = ""


class FeedbackRequest(BaseModel):
    transaction_id: int
    verified_label: int = Field(ge=0, le=1)
    source: str = "manual_verified"


# --- Dependency Providers ---
@lru_cache(maxsize=1)
def _cached_predictor(model_path: str) -> Predictor | None:
    p = Path(model_path)
    return Predictor(p) if p.exists() else None


def get_predictor() -> Predictor | None:
    return _cached_predictor(str(ROOT / "models/sentinelx_xgb.joblib"))


@lru_cache(maxsize=1)
def _cached_rule_engine(rules_path: str) -> RuleEngine:
    return RuleEngine(rules_path)


def get_rule_engine() -> RuleEngine:
    return _cached_rule_engine(str(ROOT / "configs/rules.yaml"))


def get_db() -> AuditDB:
    cfg = get_settings()
    return AuditDB(ROOT / cfg.database.path)


def _require_predictor(pred: Predictor | None) -> Predictor:
    if pred is None:
        raise HTTPException(
            status_code=503,
            detail="Trained model not found. Run: python scripts/train_model.py",
        )
    return pred


def _score_core(
    tx: TransactionRequest,
    pred: Predictor,
    rule_engine: RuleEngine,
):
    cfg = get_settings()
    row = tx.model_dump(exclude={"transaction_id", "velocity_timestamps"})
    ms = pred.score(row)
    feats = {**row, "hour": int((row["Time"] // 3600) % 24)}
    r = rule_engine.evaluate(feats)
    ve = VelocityEngine(
        window_minutes=cfg.velocity.window_minutes,
        high_count=cfg.velocity.high_count,
    )
    v = ve.score(tx.velocity_timestamps or [], row["Time"])
    risk = aggregate(ms, r["score"], v["score"], velocity_available=v["available"])
    return row, ms, r, v, risk


# --- Endpoints ---
@app.get("/health")
def health(
    pred: Predictor | None = Depends(get_predictor),
    rule_engine: RuleEngine = Depends(get_rule_engine),
):
    return {
        "status": "ok",
        "model_loaded": pred is not None,
        "model_version": pred.version if pred is not None else None,
        "rules_version": rule_engine.version,
    }


@app.get("/health/deep")
def health_deep(
    pred: Predictor | None = Depends(get_predictor),
    rule_engine: RuleEngine = Depends(get_rule_engine),
    db: AuditDB = Depends(get_db),
):
    """Operator diagnostics beyond liveness: DB reachability, audit-chain
    validity, rule count and versions. The demo flag is explicit so nobody
    mistakes synthetic-demo scores for real-world performance."""
    cfg = get_settings()
    try:
        chain = db.verify_audit_chain()
        db_ok = True
    except Exception:
        chain = {"valid": False, "total_events": 0, "broken_at_id": None}
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "synthetic_demo": True,
        "project_version": cfg.project.version,
        "model_loaded": pred is not None,
        "model_version": pred.version if pred is not None else None,
        "rules_version": rule_engine.version,
        "rules_loaded": len(rule_engine.rules),
        "database_reachable": db_ok,
        "audit_chain_valid": chain["valid"],
        "audit_events": chain["total_events"],
    }


@app.post("/score", response_model=ScoreResponse)
def score_transaction(
    tx: TransactionRequest,
    pred: Predictor | None = Depends(get_predictor),
    rule_engine: RuleEngine = Depends(get_rule_engine),
    db: AuditDB = Depends(get_db),
):
    active_pred = _require_predictor(pred)
    _, ms, r, v, risk = _score_core(tx, active_pred, rule_engine)
    if tx.transaction_id is not None:
        db.log_prediction(
            tx.transaction_id, ms, risk["final_score"], risk["level"], active_pred.version
        )
    return ScoreResponse(
        model_score=ms,
        rule_score=r["score"],
        velocity_score=v["score"],
        final_score=risk["final_score"],
        risk_level=risk["level"],
        recommendation=risk["recommendation"],
        triggered_rules=r["triggered"],
        weights=risk["weights"],
        velocity_available=v["available"],
        model_version=active_pred.version,
    )


@app.post("/explain", response_model=ExplainResponse)
def explain_transaction(
    tx: TransactionRequest,
    pred: Predictor | None = Depends(get_predictor),
    rule_engine: RuleEngine = Depends(get_rule_engine),
):
    active_pred = _require_predictor(pred)
    row, ms, r, v, risk = _score_core(tx, active_pred, rule_engine)
    X, _ = active_pred.pre.transform(pd.DataFrame([row]))
    expl = ShapExplainer(active_pred.model, active_pred.features)
    shap_res = expl.explain(X[active_pred.features])
    reasoning = generate_reasoning(risk, shap_res, r, v, row["Amount"])
    ev = evidence_labels(shap_res, r, v)
    return ExplainResponse(
        model_score=ms,
        rule_score=r["score"],
        velocity_score=v["score"],
        final_score=risk["final_score"],
        risk_level=risk["level"],
        recommendation=risk["recommendation"],
        triggered_rules=r["triggered"],
        weights=risk["weights"],
        velocity_available=v["available"],
        model_version=active_pred.version,
        shap_method=shap_res["method"],
        top_contributions=shap_res["contributions"][:10],
        reasoning=reasoning,
        evidence=ev,
    )


@app.post("/decision")
def save_decision(req: DecisionRequest, db: AuditDB = Depends(get_db)):
    db.save_decision(req.transaction_id, req.action, req.previous_risk, req.comment)
    chain = db.verify_audit_chain()
    return {
        "status": "saved",
        "transaction_id": req.transaction_id,
        "action": req.action,
        "chain_valid": chain["valid"],
        "total_events": chain["total_events"],
    }


@app.post("/feedback")
def save_feedback(req: FeedbackRequest, db: AuditDB = Depends(get_db)):
    db.save_feedback(req.transaction_id, req.verified_label, req.source)
    return {
        "status": "saved",
        "transaction_id": req.transaction_id,
        "verified_label": req.verified_label,
    }


@app.get("/audit/verify")
def verify_audit(db: AuditDB = Depends(get_db)):
    return db.verify_audit_chain()

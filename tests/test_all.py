
from pathlib import Path

import pandas as pd

from src.audit.db import AuditDB
from src.data.loader import generate_synthetic_demo, validate
from src.features.engineering import MODEL_FEATURES, Preprocessor
from src.reasoning.engine import generate_reasoning
from src.risk.engine import aggregate
from src.rules.engine import RuleEngine
from src.velocity.engine import VelocityEngine

ROOT=Path(__file__).resolve().parents[1]

def test_validation_and_demo_labels():
    df=generate_synthetic_demo(2000); info=validate(df); assert info["rows"]==2000 and 0<info["fraud_rate"]<0.05

def test_preprocessing_no_leakage_shape():
    df=generate_synthetic_demo(1000); pre=Preprocessor().fit(df.iloc[:800]); X,_=pre.transform(df.iloc[800:])
    assert list(X.columns)==MODEL_FEATURES and len(X)==200

def test_rule_engine():
    e=RuleEngine(ROOT/"configs/rules.yaml"); r=e.evaluate({"Amount":6000,"V14":0,"V17":0,"V10":0,"hour":12})
    assert r["score"]>0 and any(t["rule_id"]=="R002" for t in r["triggered"])

def test_risk_aggregation():
    assert aggregate(1,1,1)["level"]=="HIGH" and aggregate(0,0,0)["level"]=="LOW"
    assert abs(aggregate(0.5,0.5,0.5)["final_score"]-0.5)<1e-9

def test_velocity_unavailable_is_honest():
    v=VelocityEngine().score([], 1000); assert v["available"] is False and v["score"]==0.0
    v2=VelocityEngine().simulated_score(5); assert v2["simulated"] is True

def test_reasoning_mentions_unavailable():
    risk=aggregate(0.9,1.0,0.0); txt=generate_reasoning(risk,{"contributions":[{"feature":"V14","shap_value":-1.2}]},{"triggered":[]},{"available":False},2000)
    assert "UNAVAILABLE" in txt and "HIGH" in txt

def test_audit_db(tmp_path):
    db=AuditDB(tmp_path/"t.db"); db.save_decision(7,"Confirm Fraud","HIGH","checked")
    assert db.counts()["confirmed_fraud"]==1 and len(db.audit_events())==1
    db.save_feedback(7,1); db.log_prediction(7,0.9,0.8,"HIGH","xgb-v1")

def test_model_train_and_shap(tmp_path):
    from src.models.train import train_all
    df=generate_synthetic_demo(6000); rep=train_all(df, tmp_path)
    assert rep["xgboost_test"]["pr_auc"]>0.5
    import pandas as pd

    from src.explainability.shap_explainer import ShapExplainer
    from src.models.predict import Predictor
    p=Predictor(tmp_path/"sentinelx_xgb.joblib"); s=p.score(df.iloc[0].to_dict()); assert 0<=s<=1
    batch=p.score_batch(df.head(5)); assert len(batch)==5 and abs(float(batch[0])-s)<1e-9
    X,_=p.pre.transform(pd.DataFrame([df.iloc[0].to_dict()])); res=ShapExplainer(p.model,p.features).explain(X[p.features])
    assert len(res["contributions"])==len(p.features)


def test_pydantic_settings():
    from src.config import get_settings
    cfg = get_settings()
    assert cfg.project.name == "SENTINEL-X"
    assert cfg.risk.weights.model + cfg.risk.weights.rule + cfg.risk.weights.velocity > 0


def test_risk_renormalization_when_velocity_unavailable():
    res = aggregate(0.8, 0.4, 0.0, weights=(0.6, 0.2, 0.2), velocity_available=False)
    assert res["velocity_available"] is False
    assert abs(res["weights"]["velocity"]) < 1e-9
    assert abs(res["weights"]["model"] - 0.75) < 1e-9
    assert abs(res["final_score"] - 0.7) < 1e-9


def test_audit_hash_chain_and_tamper_detection(tmp_path):
    db_path = tmp_path / "audit.db"
    db = AuditDB(db_path)
    db.save_decision(1, "Confirm Fraud", "HIGH", "first")
    db.save_decision(2, "Mark as Legitimate", "LOW", "second")
    res = db.verify_audit_chain()
    assert res["valid"] is True and res["total_events"] == 2
    import sqlite3
    with sqlite3.connect(db_path) as c:
        c.execute("UPDATE audit_events SET detail='tampered' WHERE id=1")
    tampered = db.verify_audit_chain()
    assert tampered["valid"] is False and tampered["broken_at_id"] == 1


def test_drift_psi_and_report():
    import numpy as np

    from src.monitoring.drift import drift_report, psi
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"Amount": rng.normal(100, 10, 500)})
    same = pd.DataFrame({"Amount": rng.normal(100, 10, 500)})
    shifted = pd.DataFrame({"Amount": rng.normal(200, 10, 500)})
    assert psi(ref["Amount"].values, same["Amount"].values) < 0.1
    assert psi(ref["Amount"].values, shifted["Amount"].values) > 0.25
    rep = drift_report(ref, shifted, ["Amount"])
    assert rep[0]["status"] == "significant"


def test_rule_engine_edge_cases(tmp_path):
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(
        "version: v-test\nrules:\n"
        "  - id: R_BETWEEN\n    feature: hour\n    condition: between\n    threshold: [0, 5]\n    severity: 0.5\n    template: 'h={value}'\n"
        "  - id: R_DISABLED\n    feature: Amount\n    condition: '>'\n    threshold: 1\n    severity: 1.0\n    enabled: false\n    template: 'a={value}'\n"
    )
    e = RuleEngine(rules_file)
    r1 = e.evaluate({"hour": 3, "Amount": 100})
    assert len(r1["triggered"]) == 1 and r1["triggered"][0]["rule_id"] == "R_BETWEEN"
    r2 = e.evaluate({"hour": None, "Amount": 100})
    assert r2["score"] == 0.0 and r2["triggered"] == []


def test_edge_case_bugfixes(tmp_path):
    import math

    import numpy as np

    from src.models.predict import Predictor
    from src.models.train import train_all
    from src.monitoring.drift import psi

    # 1. Preprocessor on single-row DataFrame should not produce NaN amount_std_
    single = generate_synthetic_demo(100).iloc[:1]
    pre = Preprocessor().fit(single)
    assert not math.isnan(pre.amount_std_) and pre.amount_std_ == 1.0

    # 2. psi on empty arrays should return 0.0 without IndexError
    assert psi(np.array([]), np.array([1.0, 2.0])) == 0.0
    assert psi(np.array([1.0, 2.0]), np.array([])) == 0.0

    # 3. AuditDB.save_decision with comment=None should keep hash chain valid
    db = AuditDB(tmp_path / "none_comment.db")
    db.save_decision(10, "Escalate for Review", "MEDIUM", None)
    assert db.verify_audit_chain()["valid"] is True

    # 4. Predictor.score_batch on empty DataFrame should return empty array
    df = generate_synthetic_demo(500)
    train_all(df, tmp_path / "m")
    p = Predictor(tmp_path / "m/sentinelx_xgb.joblib")
    empty_scores = p.score_batch(df.iloc[0:0])
    assert len(empty_scores) == 0

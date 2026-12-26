
import json
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from xgboost import XGBClassifier
from src.config import get_settings
from src.features.engineering import Preprocessor, MODEL_FEATURES


def split_time_aware(df, test_size=0.2, valid_size=0.2, seed=42):
    d = df.sort_values("Time").reset_index(drop=True)
    n = len(d)
    n_test = int(n * test_size)
    n_valid = int(n * valid_size)
    test = d.iloc[n - n_test :]
    rest = d.iloc[: n - n_test]
    valid = rest.iloc[len(rest) - n_valid :]
    train = rest.iloc[: len(rest) - n_valid]
    return train, valid, test


def evaluate(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "threshold": float(thr),
    }


def pick_threshold(y, p, cost_fn: float | None = None, cost_fp: float | None = None):
    if cost_fn is not None and cost_fp is not None:
        best_thr, best_cost = 0.5, float("inf")
        for thr in np.linspace(0.05, 0.9, 18):
            pred = (p >= thr).astype(int)
            fn = int(((y == 1) & (pred == 0)).sum())
            fp = int(((y == 0) & (pred == 1)).sum())
            cost = fn * cost_fn + fp * cost_fp
            if cost < best_cost:
                best_thr, best_cost = float(thr), float(cost)
        return best_thr

    best = (0.5, 0.0)
    for thr in np.linspace(0.05, 0.9, 18):
        f = f1_score(y, (p >= thr).astype(int), zero_division=0)
        if f > best[1]:
            best = (float(thr), float(f))
    return best[0]


def _fit_calibrator(probs: np.ndarray, y: np.ndarray):
    if len(np.unique(y)) < 2:
        return None
    cal = LogisticRegression(max_iter=1000)
    cal.fit(probs.reshape(-1, 1), y)
    return cal


def _apply_calibrator(calibrator, probs: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return probs
    return calibrator.predict_proba(probs.reshape(-1, 1))[:, 1]


def train_all(df, out_dir: Path, seed: int | None = None, use_smote: bool = False, calibrate: bool = True):
    cfg = get_settings()
    seed = cfg.data.random_state if seed is None else seed
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train, valid, test = split_time_aware(
        df, test_size=cfg.data.test_size, valid_size=cfg.data.valid_size, seed=seed
    )
    pre = Preprocessor().fit(train)
    Xtr, _ = pre.transform(train)
    Xva, _ = pre.transform(valid)
    Xte, _ = pre.transform(test)
    ytr, yva, yte = train["Class"].values, valid["Class"].values, test["Class"].values

    if use_smote:
        from imblearn.over_sampling import SMOTE
        Xtr, ytr = SMOTE(random_state=seed).fit_resample(Xtr, ytr)  # inside training pipeline only

    spw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(Xtr, ytr)

    xgb_cfg = cfg.model.xgboost
    xgb = XGBClassifier(
        n_estimators=xgb_cfg.n_estimators,
        max_depth=xgb_cfg.max_depth,
        learning_rate=xgb_cfg.learning_rate,
        subsample=xgb_cfg.subsample,
        colsample_bytree=xgb_cfg.colsample_bytree,
        scale_pos_weight=spw,
        eval_metric=xgb_cfg.eval_metric,
        random_state=seed,
        n_jobs=2,
    )
    xgb.fit(Xtr, ytr)

    raw_va = xgb.predict_proba(Xva)[:, 1]
    raw_te = xgb.predict_proba(Xte)[:, 1]
    calibrator = _fit_calibrator(raw_va, yva) if calibrate else None
    cal_va = _apply_calibrator(calibrator, raw_va)
    cal_te = _apply_calibrator(calibrator, raw_te)

    thr = pick_threshold(yva, cal_va)
    lr_thr = pick_threshold(yva, lr.predict_proba(Xva)[:, 1])
    model_version = cfg.project.model_version
    report = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "test_rows": int(len(test)),
        "scale_pos_weight": spw,
        "calibrated": calibrator is not None,
        "chosen_threshold": thr,
        "logistic_regression_test": evaluate(yte, lr.predict_proba(Xte)[:, 1], lr_thr),
        "xgboost_valid": evaluate(yva, cal_va, thr),
        "xgboost_test": evaluate(yte, cal_te, thr),
        "features": MODEL_FEATURES,
        "model_version": model_version,
        "smote_used": bool(use_smote),
    }
    joblib.dump(
        {
            "model": xgb,
            "calibrator": calibrator,
            "preprocessor": pre,
            "threshold": thr,
            "features": MODEL_FEATURES,
            "version": model_version,
        },
        out_dir / "sentinelx_xgb.joblib",
    )
    joblib.dump(
        {"model": lr, "preprocessor": pre, "features": MODEL_FEATURES, "version": "lr-v1"},
        out_dir / "sentinelx_lr.joblib",
    )
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2))
    return report

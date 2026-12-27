
# SENTINEL-X Architecture
```text
Data (Kaggle or labeled SYNTHETIC demo) -> Loader/Validation -> Features (fit on train only)
 -> Logistic Regression (baseline) + XGBoost (primary + validation Platt calibration) -> SHAP Explainer
 -> YAML Rule Engine + Velocity Engine (available/simulated/unavailable)
 -> Risk Aggregation (Pydantic-validated config, dynamic weight re-normalization) -> Reasoning Engine (deterministic templates)
 -> Streamlit Dashboard (5 pages + PSI Drift UI) -> SQLite WAL (SHA-256 hash-chained audit/decisions/feedback)
```
Modules communicate via plain dicts/DataFrames. No external APIs. Model, rule and reasoning evidence are kept separate.


# SENTINEL-X
**Financial Fraud Detection, Reasoning & Intelligence Platform** — *Detect the Pattern. Explain the Risk.*

[![tests](https://github.com/peloyl/SENTINEL-X/actions/workflows/tests.yml/badge.svg)](https://github.com/peloyl/SENTINEL-X/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Problem
Fraud is rare (~0.2-0.4%), costly, and black-box model scores alone do not help an analyst decide. SENTINEL-X combines ML, rules, risk aggregation and deterministic reasoning so every flag comes with an explanation and an audit trail.

## Key Features
- Time-aware training, leakage-safe preprocessing, Logistic Regression baseline vs XGBoost primary
- PR-AUC-first evaluation, validation-set Platt probability calibration, F1 or cost-sensitive thresholding, `scale_pos_weight` (SMOTE optional experiment)
- SHAP local/global explanations (kept separate from behavioral evidence)
- YAML rule engine + deterministic reasoning engine (no LLM, no paid API) + Pydantic-validated configuration (`src/config.py`)
- Hybrid risk: `0.6*model + 0.2*rule + 0.2*velocity` (configurable, with automatic weight re-normalization when velocity is unavailable)
- Redesigned 5-page Streamlit dashboard (SOC dark theme, risk gauge, two-tone SHAP, in-app PSI drift monitoring), SQLite WAL + SHA-256 hash-chained audit log, Docker & CI support

## Tech Stack
Python 3.12 (3.11+), pandas, NumPy, scikit-learn, XGBoost, SHAP, imbalanced-learn, Pydantic, FastAPI, Uvicorn, Streamlit, Plotly, SQLite, PyYAML, Docker, pytest, ruff.

## Architecture
See `docs/architecture.md`.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Setup
Real data: download https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place `creditcard.csv` in `data/raw/`.
Without it, the app uses **SYNTHETIC demo data** (generated, clearly labeled everywhere) so the full pipeline still runs.

## Train
```bash
python scripts/generate_demo_data.py   # only if no real dataset
python scripts/train_model.py          # writes models/*.joblib + models/evaluation_report.json
```

## Run Dashboard
```bash
streamlit run app/main.py
```

Or with Docker:
```bash
docker build -t sentinel-x .
docker run -p 8501:8501 sentinel-x
```

## Run REST API (FastAPI)
```bash
uvicorn api.main:app --reload
```
Interactive Swagger docs are served at `/docs` (`GET /health`, `POST /score`, `POST /explain`, `POST /decision`, `POST /feedback`, `GET /audit/verify`).

## Tests & Lint
```bash
ruff check src app api tests --select E9,F63,F7,F82
pytest -q
```

## Evaluation Methodology
See `docs/model_evaluation.md`. Metrics in the report are produced by the actual training run on your machine/dataset.

## Screenshots
Actual screenshots of the running dashboard (synthetic demo data, labeled in-app):

**Overview**
![Overview](docs/images/overview.png)

**Transaction Investigation (SHAP contributions)**
![Investigation](docs/images/transaction_investigation.png)

**Analyst Workflow**
![Analyst Workflow](docs/images/analyst_workflow.png)

**Reports & Analytics**
![Reports](docs/images/reports_and_analytics.png)

**Audit Logs**
![Audit Logs](docs/images/audit_logs.png)

## Limitations
See `docs/limitations.md` - including: no real IP/device/geo/90-day history in the source dataset, synthetic demo labeling, non-validated risk weights, application-level (not regulatory-certified) audit.

## Roadmap
IEEE-CIS migration, per-user velocity on real histories, LightGBM comparison, verified-feedback retraining pipeline.

## License
MIT (see LICENSE).

# Contributing to SENTINEL-X

Thanks for your interest in contributing!

## Setup
```bash
git clone https://github.com/peloyl/SENTINEL-X.git
cd SENTINEL-X
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_demo_data.py
python scripts/train_model.py
streamlit run app/main.py
```

## Rules of the road
- Run `pytest -q` before opening a PR - all tests must pass (CI runs them too).
- Keep modules decoupled: data, features, models, explainability, reasoning, rules, risk, velocity, audit, monitoring.
- Never commit datasets, trained model files, or the SQLite database.
- Never hardcode metrics or predictions into the dashboard; every number must come from real application data or be labeled as a demonstration.
- Keep model-derived, rule-derived, observed, simulated, and unavailable evidence clearly separated in explanations.
- Fit preprocessing on training data only; resample only inside the training pipeline.

## Pull requests
Use the PR template, describe what changed and how you tested it, and keep PRs focused.

## Development

```bash
pip install -r requirements.txt   # pinned versions CI is verified with
python scripts/generate_demo_data.py   # synthetic demo dataset
python scripts/train_model.py          # train + save model bundle
pytest -q                              # full test suite
ruff check src app api scripts tests   # lint (config in pyproject.toml)
streamlit run app/main.py              # analyst dashboard
uvicorn api.main:app --reload          # REST API
python scripts/score_transaction.py --input transactions.csv   # CLI scoring
```

Layout: `src/` holds the decoupled modules (data, features, models,
explainability, reasoning, rules, risk, velocity, audit, monitoring),
`app/` the Streamlit dashboard, `api/` the FastAPI service, `configs/`
the YAML settings and rules, and `tests/` the pytest suite.

## Synthetic-demo limitation

SENTINEL-X is a synthetic-demo MVP. The bundled demo data is generated,
not observed, and the model is trained on it — demo metrics (however
strong they look) are **not** real-world performance evidence and must
never be quoted as such. The hybrid risk weights are initial values,
not validated optima. Real evaluation requires a real labeled dataset
(e.g. the Kaggle creditcardfraud CSV placed in `data/raw/`) and a
separately reported evaluation run.

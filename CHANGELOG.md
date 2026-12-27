# Changelog

All notable changes to SENTINEL-X are documented here.

## [1.1.0] - 2026-12-27

### Added
- Pydantic-validated configuration schema (`src/config.py`) wired into training, risk aggregation, and UI
- Validation-set Platt probability calibration (`train.py`) and batch scoring (`Predictor.score_batch`)
- Dynamic risk weight re-normalization when velocity history is unavailable
- SQLite WAL mode and SHA-256 hash-chained tamper-evident `audit_events` with `verify_audit_chain()`
- In-app PSI Data Drift Monitoring and confusion matrix heatmap on the Reports & Analytics page
- SOC-themed UI redesign (`Inter` / `JetBrains Mono`, risk gauge, two-tone SHAP chart, `column_config` progress bars)
- `Dockerfile`, `.dockerignore`, and CI lint (`ruff`) + coverage (`pytest --cov`) checks

### Fixed
- Handled single-row `NaN` std in `Preprocessor`, empty DataFrame in `score_batch` and `psi`, `None` audit comments, independent baseline threshold, and model-version cache key in `scored_sample`

## [1.0.0] - 2026-11-21

### Added

- Modular fraud-detection pipeline (XGBoost and Logistic Regression)
- SHAP-based explanations for flagged transactions
- YAML rule engine with hybrid risk scoring
- 5-page Streamlit analyst dashboard
- SQLite audit log for predictions and explanations

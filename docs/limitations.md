
# Limitations
- Kaggle dataset has no user identity, device, IP or geo; velocity/behavioral claims are therefore unavailable or clearly-labeled simulations.
- Default demo data is SYNTHETIC (generated in src/data/loader.py) until the real Kaggle CSV is placed in data/raw/.
- Risk weights 0.6/0.2/0.2 are initial configuration, not validated optima.
- SHAP explains the model, not causality or real-world fraud proof.
- Audit log is SHA-256 hash-chained and append-only at the application level (`verify_audit_chain()` detects row tampering), but is not hardware-enforced or regulatory-certified.
- Analyst decisions are not ground truth; only verified feedback may be used for retraining, and retraining is manual.
- Monitoring PSI detects data drift, not concept drift without labeled history.

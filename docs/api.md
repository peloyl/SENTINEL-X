# SENTINEL-X REST API

FastAPI service in `api/main.py`. Run locally:

```bash
uvicorn api.main:app --reload
```

Interactive OpenAPI docs are served at `/docs` by FastAPI itself.

> **Synthetic-demo scope:** SENTINEL-X is a demonstration MVP. The bundled
> demo data is synthetic, demo metrics are inflated by design, and scores
> must never be quoted as real-world fraud-detection performance.

## Endpoints

### `GET /health`

Liveness plus model/rules versions. `model_loaded` is `false` (and
`model_version` is `null`) until a trained bundle exists at
`models/sentinelx_xgb.joblib`.

### `GET /health/deep`

Deeper readiness check: model presence, rule count, audit-database
reachability and audit-chain validity, project/model/rules versions, and
the synthetic-demo flag. Use `/health` for load-balancer liveness and
`/health/deep` for operator diagnostics.

### `POST /score`

Score one transaction. Body fields follow the creditcardfraud schema:
`Time` and `Amount` are required (both `>= 0`); `V1`–`V28` default to
`0.0`. Optional `transaction_id` logs the prediction to the audit DB;
optional `velocity_timestamps` (epoch-style seconds matching `Time`)
enables the velocity component — without it, `velocity_available` is
`false` and the hybrid weights renormalize instead of inventing behavior.

Returns model/rule/velocity scores, the hybrid `final_score`,
`risk_level`, `recommendation`, `triggered_rules`, effective `weights`,
and `model_version`. Returns `503` when no trained model exists and
`422` on validation errors (e.g. negative `Amount`).

### `POST /explain`

Everything `/score` returns, plus SHAP `top_contributions`,
`shap_method`, plain-language `reasoning`, and `evidence` labels that
separate model-derived, rule-derived, observed, simulated, and
unavailable evidence. SHAP values are model contributions, not
probabilities and not causal proof.

### `POST /decision`

Record an analyst decision (`Mark as Legitimate`, `Confirm Fraud`, or
`Escalate for Review`) for a `transaction_id`. Decisions append to the
hash-chained audit log; the response reports `chain_valid` and
`total_events` after the write.

### `POST /feedback`

Record a verified label (`0` or `1`) for a transaction, kept separate
from analyst decisions so feedback quality can be audited.

### `GET /audit/verify`

Recompute the audit hash chain and report `valid`, `total_events`, and
`broken_at_id`. The chain is application-level tamper evidence, not
tamper-proof storage.

## Errors

- `422` — request validation failed (missing/out-of-range fields,
  unknown decision action, feedback label outside `0..1`).
- `503` — trained model bundle missing; run
  `python scripts/train_model.py` first.

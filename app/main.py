"""SENTINEL-X - Financial Fraud Detection, Reasoning & Intelligence Platform
Run: streamlit run app/main.py
"""
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="SENTINEL-X", layout="wide", page_icon="🛡️")

from app.components.style import RISK_COLORS, apply_style, style_plotly  # noqa: E402

apply_style()

st.sidebar.markdown("## 🛡️ SENTINEL-X")
st.sidebar.caption("Detect the Pattern. Explain the Risk.")
page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Transaction Investigation",
        "Analyst Workflow",
        "Reports & Analytics",
        "Audit Logs",
    ],
)


@st.cache_data
def load_data():
    from src.data.loader import load_dataset
    return load_dataset(
        ROOT / "data/raw/creditcard.csv", ROOT / "data/samples/demo_transactions.csv"
    )


@st.cache_resource
def get_predictor():
    p = ROOT / "models/sentinelx_xgb.joblib"
    if not p.exists():
        return None
    from src.models.predict import Predictor
    return Predictor(p)


@st.cache_resource
def get_explainer(_model, features):
    from src.explainability.shap_explainer import ShapExplainer
    return ShapExplainer(_model, features)


df, source = load_data()
pred = get_predictor()

st.sidebar.divider()
st.sidebar.caption("SYSTEM TELEMETRY")
st.sidebar.info(f"Data source: `{source}`")
if pred is None:
    st.sidebar.warning("No trained model. Run: `python scripts/train_model.py`")
else:
    st.sidebar.success(f"Model active: `{pred.version}`")


@st.cache_data
def scored_sample(n=2000, model_version="none"):
    if pred is None:
        return None
    from src.risk.engine import aggregate
    from src.rules.engine import RuleEngine
    from src.velocity.engine import VelocityEngine

    re_ = RuleEngine(ROOT / "configs/rules.yaml")
    ve = VelocityEngine()
    sample = df.head(n).copy()
    model_scores = pred.score_batch(sample)
    hours = ((sample["Time"] // 3600) % 24).astype(int)
    scores = []
    for idx, (_, row) in enumerate(sample.iterrows()):
        ms = float(model_scores[idx])
        r = re_.evaluate({**row.to_dict(), "hour": int(hours.iloc[idx])})
        v = ve.score([], row.Time)
        a = aggregate(ms, r["score"], v["score"], velocity_available=v["available"])
        scores.append((ms, a["final_score"], a["level"]))
    sample["model_score"] = [s[0] for s in scores]
    sample["final_score"] = [s[1] for s in scores]
    sample["risk_level"] = [s[2] for s in scores]
    return sample


scored = scored_sample(model_version=pred.version if pred is not None else "none")

# Top Command Bar
model_badge = pred.version if pred is not None else "NO MODEL"
st.markdown(
    f"""
    <div class="sx-header">
        <div>
            <div class="sx-title">🛡️ SENTINEL-X Intelligence Console</div>
            <div class="sx-subtitle">Hybrid ML + Deterministic Rules + SHAP Explainability</div>
        </div>
        <div class="sx-pills">
            <span class="sx-pill">DATA: {html.escape(str(source).upper())}</span>
            <span class="sx-pill">MODEL: {html.escape(str(model_badge))}</span>
            <span class="sx-pill">ROWS: {len(df):,}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


if page == "Overview":
    st.subheader("Executive Overview")
    if scored is None:
        st.warning("Train the model first: `python scripts/train_model.py`")
    else:
        c = st.columns(5)
        c[0].metric("Transactions (sample)", f"{len(scored):,}")
        c[1].metric("Flagged (MED + HIGH)", f"{int((scored.risk_level != 'LOW').sum()):,}")
        c[2].metric("High-Risk Alerts", f"{int((scored.risk_level == 'HIGH').sum()):,}")
        c[3].metric("Fraud Rate (labels)", f"{scored.Class.mean():.2%}")
        c[4].metric("Avg Risk Score", f"{scored.final_score.mean():.3f}")

        col_l, col_r = st.columns(2)
        with col_l:
            dist_df = scored["risk_level"].value_counts().reset_index()
            dist_df.columns = ["risk_level", "count"]
            fig_donut = px.pie(
                dist_df,
                names="risk_level",
                values="count",
                hole=0.58,
                color="risk_level",
                color_discrete_map=RISK_COLORS,
                title="Risk Level Distribution",
            )
            fig_donut.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(style_plotly(fig_donut, height=340), use_container_width=True)

        with col_r:
            fig_amt = px.histogram(
                scored,
                x="Amount",
                nbins=45,
                color="risk_level",
                color_discrete_map=RISK_COLORS,
                title="Transaction Amount by Risk Level",
            )
            st.plotly_chart(style_plotly(fig_amt, height=340), use_container_width=True)

        st.subheader("Top Suspicious Transactions")
        top_df = scored.sort_values("final_score", ascending=False).head(20)[
            ["Time", "Amount", "Class", "model_score", "final_score", "risk_level"]
        ]
        st.dataframe(
            top_df,
            use_container_width=True,
            column_config={
                "Amount": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
                "model_score": st.column_config.ProgressColumn(
                    "Model Score", min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "final_score": st.column_config.ProgressColumn(
                    "Final Risk", min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "Class": st.column_config.NumberColumn("Label", format="%d"),
            },
        )


elif page == "Transaction Investigation":
    st.subheader("Transaction Investigation")
    if pred is None:
        st.warning("Train the model first.")
    else:
        col_pick, col_idx = st.columns([2, 1])
        with col_pick:
            if scored is not None:
                top_idx = scored.sort_values("final_score", ascending=False).head(25).index.tolist()
                options = {
                    f"#{i} | Risk {scored.loc[i, 'risk_level']} ({scored.loc[i, 'final_score']:.2f}) | ${scored.loc[i, 'Amount']:,.2f}": int(i)
                    for i in top_idx
                }
                selected_label = st.selectbox("Quick-select Top Suspicious", list(options.keys()))
                default_idx = options[selected_label]
            else:
                default_idx = 0
        with col_idx:
            idx = st.number_input("Or enter dataset row index", 0, len(df) - 1, default_idx)

        row = df.iloc[int(idx)].to_dict()
        from src.reasoning.engine import evidence_labels, generate_reasoning
        from src.risk.engine import aggregate
        from src.rules.engine import RuleEngine
        from src.velocity.engine import VelocityEngine

        ms = pred.score(row)
        feats = {**row, "hour": int((row["Time"] // 3600) % 24)}
        r = RuleEngine(ROOT / "configs/rules.yaml").evaluate(feats)
        v = VelocityEngine().score([], row["Time"])
        risk = aggregate(ms, r["score"], v["score"], velocity_available=v["available"])
        lvl = risk["level"]

        c = st.columns(4)
        c[0].metric("Amount", f"${row['Amount']:,.2f}")
        c[1].metric("Model Score", f"{ms:.3f}")
        c[2].metric("Rule Score", f"{r['score']:.3f}")
        c[3].metric("Final Risk", f"{risk['final_score']:.3f}")

        gt_label = "Fraud (1)" if row["Class"] == 1 else "Legitimate (0)"
        st.markdown(
            f'<span class="sx-badge sx-badge-{lvl}">RISK: {lvl}</span> &nbsp; '
            f'**Dataset Label:** `{gt_label}` &nbsp;|&nbsp; **Model:** `{pred.version}`',
            unsafe_allow_html=True,
        )

        # Gauge + Component Breakdown
        g_col, b_col = st.columns(2)
        with g_col:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(risk["final_score"] * 100, 1),
                    number={"suffix": "%", "font": {"size": 34, "color": "#f0f6fc"}},
                    title={"text": "Composite Risk Score", "font": {"size": 15, "color": "#c9d6e3"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#8ea4bc"},
                        "bar": {"color": RISK_COLORS[lvl]},
                        "bgcolor": "#111a26",
                        "borderwidth": 1,
                        "bordercolor": "#1f2d3d",
                        "steps": [
                            {"range": [0, 35], "color": "rgba(16,185,129,0.15)"},
                            {"range": [35, 65], "color": "rgba(245,158,11,0.15)"},
                            {"range": [65, 100], "color": "rgba(239,68,68,0.15)"},
                        ],
                    },
                )
            )
            st.plotly_chart(style_plotly(fig_gauge, height=280), use_container_width=True)

        with b_col:
            comp_df = pd.DataFrame(
                [
                    {"Component": "ML Model", "Score": risk["components"]["model"], "Weight": risk["weights"]["model"]},
                    {"Component": "Rule Engine", "Score": risk["components"]["rule"], "Weight": risk["weights"]["rule"]},
                    {"Component": "Velocity", "Score": risk["components"]["velocity"], "Weight": risk["weights"]["velocity"]},
                ]
            )
            fig_comp = px.bar(
                comp_df,
                x="Component",
                y="Score",
                text=comp_df.apply(lambda x: f"{x['Score']:.2f} (w={x['Weight']:.2f})", axis=1),
                title="Risk Component Contributions",
                color="Component",
                color_discrete_sequence=["#4da3ff", "#f59e0b", "#10b981"],
            )
            fig_comp.update_yaxes(range=[0, 1.15])
            fig_comp.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig_comp, height=280), use_container_width=True)

        # SHAP Contributions (two-tone)
        X, _ = pred.pre.transform(pd.DataFrame([row]))
        expl = get_explainer(pred.model, tuple(pred.features))
        res = expl.explain(X[pred.features])
        contrib = pd.DataFrame(res["contributions"]).head(12)
        if not contrib.empty:
            contrib = contrib.iloc[::-1].copy()
            contrib["direction"] = contrib["shap_value"].apply(
                lambda x: "Increases Risk" if x >= 0 else "Decreases Risk"
            )
            fig_shap = px.bar(
                contrib,
                x="shap_value",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={"Increases Risk": "#ef4444", "Decreases Risk": "#38bdf8"},
                title=f"SHAP Feature Contributions ({res['method']})",
            )
            st.plotly_chart(style_plotly(fig_shap, height=380), use_container_width=True)
        st.caption("SHAP values are model contributions, not probabilities or causal explanations.")

        # Human-Readable Reasoning Card
        st.subheader("Reasoning Summary")
        reasoning_text = html.escape(generate_reasoning(risk, res, r, v, row["Amount"]))
        st.markdown(f'<div class="sx-card sx-card-{lvl}">{reasoning_text}</div>', unsafe_allow_html=True)

        # Triggered Rules
        st.subheader("Triggered Rules")
        if r["triggered"]:
            for t in r["triggered"]:
                st.markdown(
                    f'<div class="sx-rule"><div><span class="sx-rule-id">{html.escape(t["rule_id"])}</span>'
                    f'{html.escape(t["explanation"])}</div>'
                    f'<span class="sx-pill">sev {t["severity"]:.2f}</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("No deterministic rule indicators triggered.")

        with st.expander("Evidence Classification & Limitations"):
            st.json(evidence_labels(res, r, v))
            st.caption("Unavailable in this dataset: real IP, device, geolocation, 90-day per-user history.")


elif page == "Analyst Workflow":
    st.subheader("Analyst Workflow (Simulated — Not a Bank Payment Control)")
    from src.audit.db import AuditDB

    db = AuditDB(ROOT / "data/sentinelx.db")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        tx = st.number_input("Transaction ID / index", 0, len(df) - 1, 0)
        prev = str(scored.loc[int(tx), "risk_level"]) if scored is not None and int(tx) in scored.index else "UNKNOWN"
        st.markdown(f'Previous assessment: <span class="sx-badge sx-badge-{prev if prev in RISK_COLORS else "LOW"}">{prev}</span>', unsafe_allow_html=True)
        action = st.selectbox("Action", ["Mark as Legitimate", "Confirm Fraud", "Escalate for Review"])
        comment = st.text_input("Analyst note (optional)")
        if st.button("Save Decision", type="primary", use_container_width=True):
            db.save_decision(int(tx), action, prev, comment)
            st.success("Decision logged with SHA-256 hash chain.")
            st.rerun()
    with col_b:
        st.markdown("**Recent Analyst Decisions**")
        st.dataframe(db.decisions(), use_container_width=True)


elif page == "Reports & Analytics":
    st.subheader("Reports & Analytics")
    from src.audit.db import AuditDB
    from src.config import get_settings
    from src.monitoring.drift import drift_report

    cfg = get_settings()
    db = AuditDB(ROOT / "data/sentinelx.db")
    counts = db.counts()
    c = st.columns(4)
    c[0].metric("Analyst Decisions", counts["decisions"])
    c[1].metric("Confirmed Fraud", counts["confirmed_fraud"])
    c[2].metric("Marked Legitimate", counts["legitimate"])
    c[3].metric("Escalated", counts["escalated"])
    st.caption("Analyst actions are NOT ground truth and are never used to compute model accuracy.")

    col_rep, col_cm = st.columns(2)
    with col_rep:
        rep = ROOT / "models/evaluation_report.json"
        if rep.exists():
            st.markdown("**Model Evaluation (Test Split, Real Labels)**")
            st.json(json.loads(rep.read_text()))
        else:
            st.warning("No evaluation report yet — train the model.")

    with col_cm:
        if scored is not None:
            from sklearn.metrics import confusion_matrix

            high_thr = cfg.risk.thresholds.high
            st.markdown("**Confusion Matrix on Scored Sample**")
            pred_label = (scored.final_score >= high_thr).astype(int)
            cm = confusion_matrix(scored.Class, pred_label)
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred Legit", "Pred Fraud"],
                y=["True Legit", "True Fraud"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix (HIGH >= {high_thr:.2f})",
            )
            st.plotly_chart(style_plotly(fig_cm, height=320), use_container_width=True)

    st.subheader("Data Drift Monitoring (PSI)")
    if len(df) >= 20:
        ordered = df.sort_values("Time").reset_index(drop=True)
        mid = len(ordered) // 2
        ref_df, cur_df = ordered.iloc[:mid], ordered.iloc[mid:]
        monitored = [f for f in ["Amount", "V14", "V17", "V10", "V12", "V4"] if f in df.columns]
        drift_rows = drift_report(ref_df, cur_df, monitored)
        drift_df = pd.DataFrame(drift_rows)
        fig_drift = px.bar(
            drift_df,
            x="feature",
            y="psi",
            color="status",
            color_discrete_map={"stable": "#10b981", "moderate": "#f59e0b", "significant": "#ef4444"},
            title="Feature Population Stability Index (Early vs. Recent Window)",
        )
        fig_drift.add_hline(y=0.1, line_dash="dot", line_color="#f59e0b")
        fig_drift.add_hline(y=0.25, line_dash="dot", line_color="#ef4444")
        st.plotly_chart(style_plotly(fig_drift, height=340), use_container_width=True)
        st.dataframe(drift_df, use_container_width=True)
        st.caption("PSI detects feature distribution shift (data drift), not concept drift without labeled history.")
    else:
        st.info("Not enough rows to compute PSI drift report.")


elif page == "Audit Logs":
    st.subheader("Audit Logs")
    from src.audit.db import AuditDB

    db = AuditDB(ROOT / "data/sentinelx.db")
    chain = db.verify_audit_chain()
    if chain["valid"]:
        st.success(f"Audit hash chain verified ({chain['total_events']} events).")
    else:
        st.error(f"Audit hash chain integrity error at event ID {chain['broken_at_id']}.")
    ev = db.audit_events()
    q = st.text_input("Filter audit events (contains)")
    if q:
        ev = ev[ev.astype(str).apply(lambda r: q.lower() in " ".join(r).lower(), axis=1)]
    st.dataframe(ev, use_container_width=True)
    st.download_button("Export Audit CSV", ev.to_csv(index=False), "sentinelx_audit.csv", "text/csv")
    st.caption("SHA-256 hash-chained append-only log at application level (not regulatory-certified).")

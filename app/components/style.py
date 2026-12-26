import streamlit as st


RISK_COLORS = {
    "HIGH": "#ef4444",
    "MEDIUM": "#f59e0b",
    "LOW": "#10b981",
}


def apply_style():
    st.markdown(
        """<style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .stApp {
            background: radial-gradient(circle at 15% 10%, #101926 0%, #0b0f14 55%);
            color: #e6edf3;
        }
        section[data-testid="stSidebar"] {
            background: #0d131c;
            border-right: 1px solid #1b2636;
        }
        [data-testid="stSidebarNav"] { display: none; }

        h1, h2, h3 {
            color: #f0f6fc;
            letter-spacing: -0.01em;
            font-weight: 600;
        }

        /* KPI Metric Cards */
        .stMetric {
            background: linear-gradient(180deg, #121c29 0%, #0f1722 100%);
            border: 1px solid #1e2d3d;
            border-top: 2px solid #4da3ff;
            border-radius: 10px;
            padding: 12px 14px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
        }
        [data-testid="stMetricValue"] {
            color: #f0f6fc !important;
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.55rem !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricLabel"] {
            color: #8ea4bc !important;
            font-size: 0.78rem !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        /* Command Header */
        .sx-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: linear-gradient(90deg, #111b28 0%, #0e1621 100%);
            border: 1px solid #1e2d3d;
            border-radius: 12px;
            padding: 14px 20px;
            margin-bottom: 18px;
        }
        .sx-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #f0f6fc;
            margin: 0;
        }
        .sx-subtitle {
            font-size: 0.82rem;
            color: #8ea4bc;
            margin: 2px 0 0 0;
        }
        .sx-pills {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .sx-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            padding: 4px 10px;
            border-radius: 999px;
            background: #162231;
            border: 1px solid #26394f;
            color: #9dc4eb;
        }

        /* Risk Badges */
        .sx-badge {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 999px;
            letter-spacing: 0.04em;
        }
        .sx-badge-HIGH { background: rgba(239,68,68,0.16); color: #fca5a5; border: 1px solid rgba(239,68,68,0.45); }
        .sx-badge-MEDIUM { background: rgba(245,158,11,0.16); color: #fcd34d; border: 1px solid rgba(245,158,11,0.45); }
        .sx-badge-LOW { background: rgba(16,185,129,0.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.45); }

        /* Reasoning Callout Card */
        .sx-card {
            background: #111a26;
            border: 1px solid #1f2d3d;
            border-left: 4px solid #4da3ff;
            border-radius: 10px;
            padding: 14px 16px;
            margin: 8px 0 14px 0;
            line-height: 1.6;
            color: #dce6f1;
        }
        .sx-card-HIGH { border-left-color: #ef4444; }
        .sx-card-MEDIUM { border-left-color: #f59e0b; }
        .sx-card-LOW { border-left-color: #10b981; }

        /* Rule Pill Cards */
        .sx-rule {
            background: #131e2c;
            border: 1px solid #24364b;
            border-radius: 8px;
            padding: 10px 14px;
            margin-bottom: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .sx-rule-id {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            color: #fca5a5;
            margin-right: 10px;
        }

        div[data-testid="stExpander"] {
            background: #111a26;
            border: 1px solid #1f2d3d;
            border-radius: 10px;
        }
        </style>""",
        unsafe_allow_html=True,
    )


def style_plotly(fig, height: int | None = None):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#c9d6e3", size=12),
        title_font=dict(size=15, color="#f0f6fc"),
        margin=dict(l=16, r=16, t=44, b=16),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#9fb3c8")),
        xaxis=dict(gridcolor="#1a2636", zerolinecolor="#243447"),
        yaxis=dict(gridcolor="#1a2636", zerolinecolor="#243447"),
    )
    if height is not None:
        fig.update_layout(height=height)
    return fig

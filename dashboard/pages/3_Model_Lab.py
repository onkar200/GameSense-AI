import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.utils.db import find_col, load_table
from dashboard.utils.styles import AMBER, CYAN, RED, inject_hud_css, style_fig

st.set_page_config(page_title="Model Lab | GameSense AI", page_icon="⚙", layout="wide")
inject_hud_css()

st.markdown('<div class="hud-eyebrow">CHRONOLOGICAL HOLDOUT & STATISTICAL RIGOR</div>', unsafe_allow_html=True)
st.markdown("<h1>MODEL <span style='color:#ff4655'>LAB</span></h1>", unsafe_allow_html=True)
st.markdown(
    '<div class="hud-subtitle">Series-aware chronological validation (67 train series / 23 test series) & 3,000-resample bootstrap evaluation.</div>',
    unsafe_allow_html=True,
)

comparison = load_table("gamesense_paber_comparison.csv")
bootstrap = load_table("gamesense_paber_bootstrap_summary.csv")
validation = load_table("gamesense_validation_paber.csv")

if not comparison.empty:
    st.markdown("### Chronological Holdout Benchmark")
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    model_col = find_col(comparison, ["model"])
    metrics = [c for c in ["balanced_accuracy", "f1", "roc_auc", "pr_auc", "recall", "precision"] if c in comparison.columns]
    if model_col and metrics:
        chosen = st.selectbox("Select Evaluation Metric", metrics, index=0)
        comparison[chosen] = pd.to_numeric(comparison[chosen], errors="coerce")
        fig = px.bar(
            comparison,
            x=model_col,
            y=chosen,
            color=model_col,
            text=chosen,
            title=f"Model Comparison — {chosen.replace('_', ' ').upper()}",
        )
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        style_fig(fig, 380)
        st.plotly_chart(fig, use_container_width=True)

st.divider()
left, right = st.columns([1.1, 1], gap="large")

with left:
    st.markdown("### Bootstrap Uncertainty (GTI + PABER vs. GTI Only)")
    if not bootstrap.empty:
        for _, row in bootstrap.iterrows():
            label = str(row["metric"]).replace("_difference", "").replace("_", " ").title()
            mean_d = float(row["mean_difference"])
            lo = float(row["ci_lower"])
            hi = float(row["ci_upper"])
            frac = float(row["fraction_positive"])

            st.markdown(f"**{label}** · Mean Gain: `{mean_d:+.4f}` · 95% CI: `[{lo:+.4f}, {hi:+.4f}]` · Positive Resamples: **{frac:.1%}**")
            fig_ci = go.Figure()
            fig_ci.add_trace(go.Scatter(x=[lo, hi], y=[0, 0], mode="lines", line=dict(color=CYAN if lo > 0 else AMBER, width=8), showlegend=False))
            fig_ci.add_trace(go.Scatter(x=[mean_d], y=[0], mode="markers", marker=dict(color=RED, size=13), showlegend=False))
            fig_ci.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
            fig_ci.update_yaxes(visible=False, range=[-0.5, 0.5])
            fig_ci.update_xaxes(title="Difference (Combined − GTI Only)")
            style_fig(fig_ci, 120)
            st.plotly_chart(fig_ci, use_container_width=True)

with right:
    st.markdown("### Calibration by GTI Risk Band")
    target_col = find_col(validation, ["next_map_poor_performance", "poor_next_map_performance", "target"])
    gti_col = find_col(validation, ["gti_score", "GTI", "gti"])
    if not validation.empty and target_col and gti_col:
        tmp = validation[[target_col, gti_col]].apply(pd.to_numeric, errors="coerce").dropna()
        tmp["Band"] = pd.cut(tmp[gti_col], [-0.01, 25, 50, 75, 100], labels=["Stable", "Mild", "Elevated", "Strong"])
        cal = tmp.groupby("Band", observed=False)[target_col].mean().mul(100).reset_index(name="Next-Map Poor Rate (%)")
        fig_cal = px.bar(
            cal,
            x="Band",
            y="Next-Map Poor Rate (%)",
            color="Band",
            color_discrete_map={"Stable": CYAN, "Mild": AMBER, "Elevated": "#ff8533", "Strong": RED},
            text="Next-Map Poor Rate (%)",
        )
        fig_cal.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        style_fig(fig_cal, 390)
        st.plotly_chart(fig_cal, use_container_width=True)
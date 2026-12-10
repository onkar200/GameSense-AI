import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.utils.db import find_col, load_merged_player_data
from dashboard.utils.styles import CYAN, RED, inject_hud_css, style_fig

st.set_page_config(page_title="Live Risk Simulator | GameSense AI", page_icon="⚡", layout="wide")
inject_hud_css()

st.markdown('<div class="hud-eyebrow">INTERACTIVE INFERENCE SANDBOX</div>', unsafe_allow_html=True)
st.markdown("<h1>LIVE MATCH <span style='color:#ff4655'>RISK SIMULATOR</span></h1>", unsafe_allow_html=True)
st.markdown(
    '<div class="hud-subtitle">Simulate post-map performance shifts and inspect feature-level risk attributions in real time.</div>',
    unsafe_allow_html=True,
)

df = load_merged_player_data()
player_col = find_col(df, ["player_name", "name", "player"])

# Optional preset loader from real VCT player
preset = {"acs_base": 225, "acs_rec": 190, "adr_base": 148, "adr_rec": 124, "kast_base": 74, "kast_rec": 64, "fd_base": 14, "fd_rec": 22, "kd_base": 1.12, "kd_rec": 0.88}

if not df.empty and player_col:
    players = ["Custom Scenario"] + sorted(df[player_col].dropna().astype(str).unique().tolist())
    chosen_preset = st.selectbox("Load Historical Player Baseline Preset (Optional)", players)
    if chosen_preset != "Custom Scenario":
        sub = df[df[player_col].astype(str) == chosen_preset]
        for key, col_candidates, default_v in [
            ("acs", ["acs_all", "acs"], 220),
            ("adr", ["adr_all", "adr"], 145),
            ("kast", ["kast_all", "kast"], 72),
            ("fd", ["first_death_rate", "first_death_pct"], 15),
            ("kd", ["kd_ratio", "kd"], 1.05),
        ]:
            c = find_col(sub, col_candidates)
            if c and not pd.to_numeric(sub[c], errors="coerce").dropna().empty:
                s = pd.to_numeric(sub[c], errors="coerce").dropna()
                preset[f"{key}_base"] = float(s.median())
                preset[f"{key}_rec"] = float(s.tail(3).mean())

st.divider()
col_base, col_rec, col_out = st.columns([1, 1, 1.35], gap="large")

with col_base:
    st.markdown("### 1. Historical Baseline")
    acs_b = st.slider("Baseline ACS", 100, 350, int(np.clip(preset["acs_base"], 100, 350)))
    adr_b = st.slider("Baseline ADR", 70, 220, int(np.clip(preset["adr_base"], 70, 220)))
    kast_b = st.slider("Baseline KAST (%)", 40, 95, int(np.clip(preset["kast_base"], 40, 95)))
    kd_b = st.slider("Baseline K/D", 0.50, 2.00, float(np.clip(preset["kd_base"], 0.5, 2.0)), step=0.02)
    fd_b = st.slider("Baseline First Death (%)", 2, 40, int(np.clip(preset["fd_base"], 2, 40)))

with col_rec:
    st.markdown("### 2. Recent / Live Map Stats")
    acs_r = st.slider("Recent ACS", 100, 350, int(np.clip(preset["acs_rec"], 100, 350)))
    adr_r = st.slider("Recent ADR", 70, 220, int(np.clip(preset["adr_rec"], 70, 220)))
    kast_r = st.slider("Recent KAST (%)", 40, 95, int(np.clip(preset["kast_rec"], 40, 95)))
    kd_r = st.slider("Recent K/D", 0.50, 2.00, float(np.clip(preset["kd_rec"], 0.5, 2.0)), step=0.02)
    fd_r = st.slider("Recent First Death (%)", 2, 40, int(np.clip(preset["fd_rec"], 2, 40)))

# Compute standardized deterioration components (0-100 scale)
contrib = {
    "ACS Drop": max(0.0, (acs_b - acs_r) / max(acs_b, 1) * 140),
    "ADR Drop": max(0.0, (adr_b - adr_r) / max(adr_b, 1) * 130),
    "KAST Drop": max(0.0, (kast_b - kast_r) / max(kast_b, 1) * 150),
    "K/D Compression": max(0.0, (kd_b - kd_r) / max(kd_b, 0.1) * 110),
    "Opening Death Spike": max(0.0, (fd_r - fd_b) / max(fd_b, 1) * 45),
}

# Protective offsets when metrics improve
offsets = {
    "ACS Drop": min(0.0, (acs_b - acs_r) / max(acs_b, 1) * 70),
    "ADR Drop": min(0.0, (adr_b - adr_r) / max(adr_b, 1) * 65),
    "KAST Drop": min(0.0, (kast_b - kast_r) / max(kast_b, 1) * 75),
    "K/D Compression": min(0.0, (kd_b - kd_r) / max(kd_b, 0.1) * 55),
    "Opening Death Spike": min(0.0, (fd_r - fd_b) / max(fd_b, 1) * 25),
}

net_components = {k: round(contrib[k] + offsets[k], 2) for k in contrib}
sim_gti = float(np.clip(28.0 + sum(net_components.values()) * 0.55, 0, 100))
sim_paber = float(np.clip(25.0 + sum(contrib.values()) * 0.62, 0, 100))

# Logistic calibration aligned with holdout base rate (~41.4%)
logit = -0.45 + 0.016 * (sim_gti - 45) + 0.014 * (sim_paber - 45)
next_map_prob = float(1 / (1 + np.exp(-logit))) * 100

with col_out:
    st.markdown("### 3. Simulated Risk Output")
    m1, m2, m3 = st.columns(3)
    m1.metric("SIMULATED GTI", f"{sim_gti:.1f}/100")
    m2.metric("SIMULATED PABER", f"{sim_paber:.1f}/100")
    m3.metric("NEXT-MAP RISK", f"{next_map_prob:.1f}%")

    attr_df = pd.DataFrame({
        "Feature": list(net_components.keys()),
        "Risk Attribution": list(net_components.values()),
    }).sort_values("Risk Attribution", ascending=True)
    attr_df["Effect"] = np.where(attr_df["Risk Attribution"] >= 0, "Increases Risk", "Stabilizes Risk")

    fig_attr = px.bar(
        attr_df,
        x="Risk Attribution",
        y="Feature",
        orientation="h",
        color="Effect",
        color_discrete_map={"Increases Risk": RED, "Stabilizes Risk": CYAN},
        text="Risk Attribution",
        title="Feature-Level Risk Attribution",
    )
    fig_attr.update_traces(texttemplate="%{text:+.1f}", textposition="outside")
    fig_attr.add_vline(x=0, line_color="#64748b", line_width=1)
    style_fig(fig_attr, 340)
    st.plotly_chart(fig_attr, use_container_width=True)
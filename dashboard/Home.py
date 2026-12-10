import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.utils.db import find_col, load_merged_player_data
from dashboard.utils.styles import BAND_COLORS, CYAN, RED, inject_hud_css, style_fig

st.set_page_config(
    page_title="GameSense AI | VCT Command Center",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_hud_css()

st.markdown('<div class="hud-eyebrow">VALORANT CHAMPIONS TOUR · TACTICAL ANALYTICS HUD</div>', unsafe_allow_html=True)
st.markdown("<h1>GAMESENSE <span style='color:#ff4655'>AI</span> // COMMAND CENTER</h1>", unsafe_allow_html=True)
st.markdown(
    '<div class="hud-subtitle">Real-time deterioration watchlist · Player-adaptive baseline tracking · Holdout risk intelligence</div>',
    unsafe_allow_html=True,
)

df = load_merged_player_data()
if df.empty:
    st.error("Missing `data/features/gamesense_gti.csv`. Run `python run_pipeline.py` first.")
    st.stop()

score_col = find_col(df, ["gti_score", "GTI", "gti"])
level_col = find_col(df, ["gti_level", "gti_category", "tilt_level"])
player_col = find_col(df, ["player_name", "name", "player", "player_id"])
map_col = find_col(df, ["map_name", "map"])
role_col = find_col(df, ["player_role", "role"])
result_col = find_col(df, ["map_result", "result"])
event_col = find_col(df, ["event", "event_name"])
paber_col = find_col(df, ["paber_score", "PABER", "paber", "paber_risk_score"])

# ---------- Compact Top-Bar Global Filters ----------
f1, f2, f3, f4 = st.columns([1.3, 1.1, 1.1, 1.2])
filtered = df.copy()

with f1:
    if event_col:
        events = sorted(filtered[event_col].dropna().astype(str).unique())
        sel_events = st.multiselect("Tournament / Event", events, placeholder="All VCT Events")
        if sel_events:
            filtered = filtered[filtered[event_col].astype(str).isin(sel_events)]

with f2:
    if map_col:
        maps = sorted(filtered[map_col].dropna().astype(str).unique())
        sel_maps = st.multiselect("Map Pool", maps, placeholder="All Maps")
        if sel_maps:
            filtered = filtered[filtered[map_col].astype(str).isin(sel_maps)]

with f3:
    if role_col:
        roles = sorted(filtered[role_col].dropna().astype(str).unique())
        sel_roles = st.multiselect("Agent Role", roles, placeholder="All Roles")
        if sel_roles:
            filtered = filtered[filtered[role_col].astype(str).isin(sel_roles)]

with f4:
    gti_range = st.slider("GTI Signal Threshold", 0, 100, (0, 100))
    filtered = filtered[filtered[score_col].between(gti_range[0], gti_range[1])]

# ---------- Top HUD KPIs ----------
scores = filtered[score_col].dropna()
paber_scores = filtered[paber_col].dropna() if paber_col else pd.Series(dtype=float)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("PLAYER-MAP RECORDS", f"{len(filtered):,}")
k2.metric("ACTIVE PLAYERS", f"{filtered[player_col].nunique():,}" if player_col else "—")
k3.metric("MEAN GTI INDEX", f"{scores.mean():.1f}" if not scores.empty else "—")
k4.metric("CRITICAL SIGNALS (>75)", f"{int((scores > 75).sum()):,}")
k5.metric("MEAN PABER SCORE", f"{paber_scores.mean():.1f}" if not paber_scores.empty else "—")

st.markdown("<br>", unsafe_allow_html=True)

# ---------- Executive Priority Watchlist ----------
st.markdown("### 🚨 Priority Risk Watchlist (Top Trending Deterioration)")
st.caption("Players with ≥ 5 maps ranked by recent 3-map GTI surge relative to their historical baseline.")

if player_col and not filtered.empty:
    watchlist_rows = []
    for pname, grp in filtered.groupby(player_col):
        if len(grp) < 5:
            continue
        s = pd.to_numeric(grp[score_col], errors="coerce").dropna()
        if len(s) < 5:
            continue
        recent_3 = float(s.tail(3).mean())
        baseline = float(s.iloc[:-3].median())
        delta = recent_3 - baseline
        recent_paber = (
            float(pd.to_numeric(grp[paber_col], errors="coerce").tail(3).mean())
            if paber_col and paber_col in grp.columns
            else np.nan
        )
        watchlist_rows.append({
            "player": pname,
            "role": grp[role_col].dropna().iloc[-1] if role_col and not grp[role_col].dropna().empty else "Flex",
            "recent_gti": recent_3,
            "delta": delta,
            "recent_paber": recent_paber,
            "maps": len(s),
            "spark": s.tail(6).tolist(),
        })

    if watchlist_rows:
        wdf = pd.DataFrame(watchlist_rows).sort_values(["recent_gti", "delta"], ascending=False).head(4)
        cols = st.columns(len(wdf))
        for idx, (_, row) in enumerate(wdf.iterrows()):
            badge_cls = "badge-critical" if row["recent_gti"] > 65 else "badge-elevated"
            badge_txt = "CRITICAL WATCH" if row["recent_gti"] > 65 else "ELEVATED RISK"
            paber_str = f"{row['recent_paber']:.1f}" if pd.notna(row["recent_paber"]) else "N/A"
            with cols[idx]:
                st.markdown(
                    f"""
                    <div class="watchlist-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong style="font-size:1.15rem; color:#fff;">{row['player']}</strong>
                            <span class="{badge_cls}">{badge_txt}</span>
                        </div>
                        <div style="color:#94a3b8; font-size:0.78rem; margin:4px 0 10px 0;">
                            Role: {row['role']} · {row['maps']} Maps Tracked
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size:0.9rem;">
                            <span>3M GTI: <strong style="color:#ff4655;">{row['recent_gti']:.1f}</strong> ({row['delta']:+.1f})</span>
                            <span>PABER: <strong style="color:#38e8f5;">{paber_str}</strong></span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ---------- Core Charts ----------
c1, c2 = st.columns([1.05, 1])

with c1:
    st.markdown("### Signal Severity Breakdown")
    if level_col and not filtered.empty:
        dist = filtered[level_col].fillna("Insufficient Data").value_counts().reset_index()
        dist.columns = ["Signal", "Records"]
        fig = px.pie(
            dist, names="Signal", values="Records", hole=0.64,
            color="Signal", color_discrete_map=BAND_COLORS,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        style_fig(fig, 360)
        st.plotly_chart(fig, use_container_width=True)

with c2:
    st.markdown("### Map & Result Impact Matrix")
    if map_col and result_col and not filtered.empty:
        cross = filtered.groupby([map_col, result_col])[score_col].mean().reset_index()
        fig = px.bar(
            cross, x=map_col, y=score_col, color=result_col, barmode="group",
            color_discrete_map={"Win": CYAN, "Loss": RED},
            labels={score_col: "Mean GTI", map_col: "Map"},
        )
        style_fig(fig, 360)
        st.plotly_chart(fig, use_container_width=True)

st.markdown(
    '<div class="hud-callout"><strong>Research Note:</strong> Navigate to <b>Player Scouting</b> in the left sidebar for head-to-head radar comparisons and the AI Analyst, or open <b>Live Risk Simulator</b> to test custom match stats.</div>',
    unsafe_allow_html=True,
)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chatbot.engine import GameSenseChatbot
from dashboard.utils.db import find_col, load_merged_player_data, load_table
from dashboard.utils.styles import AMBER, CYAN, RED, inject_hud_css, style_fig

st.set_page_config(page_title="Player Scouting | GameSense AI", page_icon="♙", layout="wide")
inject_hud_css()


@st.cache_resource
def get_chatbot():
    return GameSenseChatbot()


chatbot = get_chatbot()

PLAYER_METRICS = {
    "ACS": {"columns": ["acs_all", "acs", "average_combat_score"], "direction": "higher", "advice": "Review damage contribution, engagement quality, and mid-round impact."},
    "ADR": {"columns": ["adr_all", "adr", "average_damage_per_round"], "direction": "higher", "advice": "Review damage consistency and whether engagements produce enough impact."},
    "KAST": {"columns": ["kast_all", "kast", "kast_percentage"], "direction": "higher", "advice": "Review survival, trading, assists, and round involvement."},
    "K/D Ratio": {"columns": ["kd_ratio", "kd", "kill_death_ratio"], "direction": "higher", "advice": "Review duel selection, positioning, and trade spacing."},
    "Deaths": {"columns": ["deaths_all", "deaths", "total_deaths"], "direction": "lower", "advice": "Review positioning, avoidable deaths, and team utility support."},
    "First Death Rate": {"columns": ["first_death_rate", "first_death_pct", "first_deaths_rate"], "direction": "lower", "advice": "Review opening-duel timing, info gathering, and coordination."},
    "Multikills": {"columns": ["multikills", "multi_kills", "multikills_all"], "direction": "higher", "advice": "Review multi-kill conversion and post-contact positioning."},
}


def sort_records(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    time_col = find_col(out, ["utc_timestamp", "timestamp", "date", "game_date"])
    if time_col:
        out["_t"] = pd.to_datetime(out[time_col], errors="coerce", utc=True)
        return out.sort_values("_t", kind="stable").drop(columns="_t")
    if "game_id" in out.columns:
        out["_g"] = pd.to_numeric(out["game_id"], errors="coerce")
        return out.sort_values("_g", kind="stable").drop(columns="_g")
    return out


def build_report(player_df: pd.DataFrame) -> dict:
    ordered = sort_records(player_df)
    if len(ordered) < 5:
        return {
            "ready": False,
            "message": f"Only {len(ordered)} map records available (requires ≥ 5: 3 recent + 2 baseline).",
            "metrics": [],
            "recommendations": [],
        }
    recent = ordered.tail(3)
    baseline = ordered.iloc[:-3]
    results = []

    for m_name, cfg in PLAYER_METRICS.items():
        col = find_col(ordered, cfg["columns"])
        if not col:
            continue
        old_v = pd.to_numeric(baseline[col], errors="coerce").dropna()
        rec_v = pd.to_numeric(recent[col], errors="coerce").dropna()
        if len(old_v) < 2 or len(rec_v) < 2:
            continue

        old_avg = float(old_v.median())
        rec_avg = float(rec_v.mean())
        det = (old_avg - rec_avg) if cfg["direction"] == "higher" else (rec_avg - old_avg)
        pct = (det / abs(old_avg) * 100) if abs(old_avg) > 1e-9 else np.nan
        results.append({
            "metric": m_name,
            "baseline": old_avg,
            "recent": rec_avg,
            "deterioration": det,
            "change_pct": pct,
            "rank_score": pct if np.isfinite(pct) else det,
            "advice": cfg["advice"],
        })

    if not results:
        return {"ready": False, "message": "No valid performance metrics found.", "metrics": [], "recommendations": []}

    weak = sorted([r for r in results if r["deterioration"] > 0], key=lambda x: x["rank_score"], reverse=True)
    recs = [w["advice"] for w in weak[:3]] if weak else ["All tracked metrics remain stable or improved."]
    return {
        "ready": True,
        "message": f"Compared latest {len(recent)} maps against {len(baseline)} baseline maps.",
        "metrics": results,
        "recommendations": recs,
    }


st.markdown('<div class="hud-eyebrow">DEEP-DIVE DIAGNOSTICS & AI ANALYST</div>', unsafe_allow_html=True)
st.markdown("<h1>PLAYER <span style='color:#ff4655'>SCOUTING</span></h1>", unsafe_allow_html=True)

data = load_merged_player_data()
predictions = load_table("gamesense_paber_predictions.csv")

if data.empty:
    st.error("Dataset unavailable.")
    st.stop()

player_col = find_col(data, ["player_name", "name", "player", "player_id"])
score_col = find_col(data, ["gti_score", "GTI", "gti"])
level_col = find_col(data, ["gti_level", "gti_category"])
paber_col = find_col(data, ["paber_score", "PABER", "paber", "paber_risk_score"])
map_col = find_col(data, ["map_name", "map"])
role_col = find_col(data, ["player_role", "role"])
result_col = find_col(data, ["map_result", "result"])

players = sorted(data[player_col].dropna().astype(str).unique().tolist())
c_sel1, c_sel2 = st.columns([1.2, 1.2])

with c_sel1:
    selected = st.selectbox("Primary Player", players, index=0)
with c_sel2:
    compare_target = st.selectbox("Overlay Comparison Player (Optional Radar)", ["None (Baseline vs. Recent)"] + players, index=0)

pdf = sort_records(data[data[player_col].astype(str) == selected].copy())
ps = pd.to_numeric(pdf[score_col], errors="coerce")
recent_gti = float(ps.tail(3).mean()) if not ps.tail(3).dropna().empty else np.nan
recent_paber = (
    float(pd.to_numeric(pdf[paber_col], errors="coerce").tail(3).mean())
    if paber_col and not pd.to_numeric(pdf[paber_col], errors="coerce").tail(3).dropna().empty
    else np.nan
)
report = build_report(pdf)

# Holdout Risk Lookup
next_risk = np.nan
if not predictions.empty:
    p_pred_col = find_col(predictions, [player_col, "player_name", "player", "name"])
    prob_col = next(
        (c for c in predictions.columns if any(k in c.lower() for k in ["prob", "pred", "risk", "score"]) and pd.api.types.is_numeric_dtype(predictions[c])),
        None,
    )
    if p_pred_col and prob_col:
        sub = predictions[predictions[p_pred_col].astype(str).str.lower() == selected.lower()]
        if not sub.empty:
            val = float(pd.to_numeric(sub[prob_col], errors="coerce").dropna().iloc[-1])
            next_risk = val * 100 if val <= 1.0 else val

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("MAPS TRACKED", f"{len(pdf):,}")
k2.metric("RECENT GTI (3M)", f"{recent_gti:.1f}" if pd.notna(recent_gti) else "—")
k3.metric("RECENT PABER (3M)", f"{recent_paber:.1f}" if pd.notna(recent_paber) else "—")
k4.metric("PEAK GTI", f"{ps.max():.1f}" if not ps.dropna().empty else "—")
k5.metric("NEXT-MAP RISK", f"{next_risk:.1f}%" if pd.notna(next_risk) else "Train Split")

st.markdown("<br>", unsafe_allow_html=True)
left, right = st.columns([1.65, 1], gap="large")

with left:
    # Polar Radar Chart (Baseline vs Recent OR Player vs Opponent)
    st.markdown("### Tactical Profile Radar")
    if report["ready"]:
        radar_items = [m for m in report["metrics"] if m["baseline"] > 0]
        if len(radar_items) >= 3:
            labels = [m["metric"] for m in radar_items]
            # Normalize Baseline = 100%, Recent = relative % (inverted for lower-is-better stats)
            base_vals = [100.0] * len(radar_items)
            rec_vals = []
            for m in radar_items:
                cfg = PLAYER_METRICS[m["metric"]]
                ratio = (m["recent"] / m["baseline"]) * 100 if cfg["direction"] == "higher" else (m["baseline"] / max(m["recent"], 1e-6)) * 100
                rec_vals.append(float(np.clip(ratio, 40, 160)))

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=base_vals + [base_vals[0]],
                theta=labels + [labels[0]],
                fill="toself",
                name=f"{selected} Baseline (100%)",
                line=dict(color=CYAN, width=2),
                fillcolor="rgba(56, 232, 245, 0.12)",
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=rec_vals + [rec_vals[0]],
                theta=labels + [labels[0]],
                fill="toself",
                name=f"{selected} Recent 3-Map",
                line=dict(color=RED, width=2.5),
                fillcolor="rgba(255, 70, 85, 0.18)",
            ))

            if compare_target != "None (Baseline vs. Recent)" and compare_target != selected:
                cdf = sort_records(data[data[player_col].astype(str) == compare_target].copy())
                creport = build_report(cdf)
                if creport["ready"]:
                    cmap = {x["metric"]: x for x in creport["metrics"]}
                    comp_vals = []
                    for m in radar_items:
                        cm = cmap.get(m["metric"])
                        if cm and m["baseline"] > 0:
                            cfg = PLAYER_METRICS[m["metric"]]
                            r_val = (cm["recent"] / m["baseline"]) * 100 if cfg["direction"] == "higher" else (m["baseline"] / max(cm["recent"], 1e-6)) * 100
                            comp_vals.append(float(np.clip(r_val, 40, 160)))
                        else:
                            comp_vals.append(100.0)
                    fig_radar.add_trace(go.Scatterpolar(
                        r=comp_vals + [comp_vals[0]],
                        theta=labels + [labels[0]],
                        name=f"{compare_target} Recent",
                        line=dict(color=AMBER, width=2, dash="dash"),
                    ))

            fig_radar.update_layout(
                polar=dict(
                    bgcolor="#0f141e",
                    radialaxis=dict(visible=True, range=[40, 150], gridcolor="#1e2736", ticksuffix="%"),
                    angularaxis=dict(gridcolor="#1e2736"),
                )
            )
            style_fig(fig_radar, 370)
            st.plotly_chart(fig_radar, use_container_width=True)

    # Chronological Trajectory
    st.markdown("### Chronological GTI & PABER Trajectory")
    pdf["Map #"] = np.arange(1, len(pdf) + 1)
    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(x=pdf["Map #"], y=pdf[score_col], mode="lines+markers", name="GTI", line=dict(color=RED, width=2.5)))
    if paber_col and paber_col in pdf.columns:
        fig_line.add_trace(go.Scatter(x=pdf["Map #"], y=pdf[paber_col], mode="lines+markers", name="PABER", line=dict(color=CYAN, width=2.2)))
    fig_line.add_hrect(y0=75, y1=100, fillcolor=RED, opacity=0.07, line_width=0)
    fig_line.update_yaxes(range=[0, 100], title="Risk Index")
    fig_line.update_xaxes(title="Sequential Map Appearance")
    style_fig(fig_line, 320)
    st.plotly_chart(fig_line, use_container_width=True)

with right:
    st.markdown("### ✦ GameSense AI Analyst")
    st.caption(f"Context locked on **{selected}** · TF-IDF + Cosine Engine")

    if st.session_state.get("hud_chat_player") != selected:
        st.session_state.hud_chat_player = selected
        st.session_state.hud_chat_history = [{
            "role": "assistant",
            "content": f"Scouting profile loaded for **{selected}** ({len(pdf)} maps). Ask about weaknesses, map splits, player comparisons, or next-map holdout risk.",
        }]

    quick_q = st.selectbox(
        "Quick Diagnostics",
        [
            "Give me an overall performance summary",
            "What are the biggest weaknesses?",
            "What is the next map risk?",
            "How has ACS changed?",
            "What should this player improve?",
        ],
        label_visibility="collapsed",
    )

    if st.button("Run Diagnostic Query", use_container_width=True):
        ans = chatbot.answer(
            question=quick_q,
            player=selected,
            player_df=pdf,
            report=report,
            current_gti=recent_gti,
            current_paber=recent_paber,
            full_data=data,
            player_column=player_col,
            score_column=score_col,
            map_column=map_col,
            role_column=role_col,
            paber_column=paber_col,
            predictions_df=predictions,
            history=st.session_state.hud_chat_history,
        )
        st.session_state.hud_chat_history.extend([
            {"role": "user", "content": quick_q},
            {"role": "assistant", "content": ans},
        ])

    with st.container(height=380, border=True):
        for msg in st.session_state.hud_chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    with st.form("hud_chat_form", clear_on_submit=True):
        prompt = st.text_input("Ask analyst...", placeholder="e.g. Compare TenZ and aspas")
        if st.form_submit_button("Transmit ➤", use_container_width=True) and prompt.strip():
            ans = chatbot.answer(
                question=prompt,
                player=selected,
                player_df=pdf,
                report=report,
                current_gti=recent_gti,
                current_paber=recent_paber,
                full_data=data,
                player_column=player_col,
                score_column=score_col,
                map_column=map_col,
                role_column=role_col,
                paber_column=paber_col,
                predictions_df=predictions,
                history=st.session_state.hud_chat_history,
            )
            st.session_state.hud_chat_history.extend([
                {"role": "user", "content": prompt.strip()},
                {"role": "assistant", "content": ans},
            ])
            st.rerun()
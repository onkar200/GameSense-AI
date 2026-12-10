import plotly.graph_objects as go
import streamlit as st

RED = "#ff4655"
CYAN = "#0ea5e9"
AMBER = "#f59e0b"
GREEN = "#10b981"

BAND_COLORS = {
    "Stable": "#38e8f5",
    "Mild Signs": "#ffbe3d",
    "Mild": "#ffbe3d",
    "Elevated": "#ff8533",
    "Strong Potential Tilt": "#ff4655",
    "Strong": "#ff4655",
    "Insufficient Data": "#64748b",
}


def inject_hud_css():
    with st.sidebar:
        theme_mode = st.radio(
            "HUD Theme",
            ["Tactical Dark", "Clean Light"],
            horizontal=True,
            key="hud_theme_selector",
        )

    is_light = theme_mode == "Clean Light"

    if is_light:
        bg_css = "#f1f5f9"
        sidebar_bg = "#ffffff"
        panel_bg = "#ffffff"
        card_grad = "linear-gradient(135deg, #ffffff 0%, #f8fafc 100%)"
        border_col = "#cbd5e1"
        text_col = "#0f172a"
        muted_col = "#475569"
        metric_val = "#0f172a"
        shadow = "0 4px 14px rgba(15, 23, 42, 0.06)"
    else:
        # Higher-contrast Broadcast Slate (less muddy than near-black)
        bg_css = "radial-gradient(circle at 85% 0%, #1e293b 0%, #0f172a 55%)"
        sidebar_bg = "#0b1120"
        panel_bg = "#1e293b"
        card_grad = "linear-gradient(135deg, #1e293b 0%, #162032 100%)"
        border_col = "#334155"
        text_col = "#f8fafc"
        muted_col = "#cbd5e1"
        metric_val = "#ffffff"
        shadow = "0 8px 24px rgba(0, 0, 0, 0.35)"

    st.session_state["is_light_theme"] = is_light

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    .stApp {{
        background: {bg_css};
        color: {text_col};
    }}

    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    h1, h2, h3 {{ font-family: 'Barlow Condensed', sans-serif !important; text-transform: uppercase; letter-spacing: 0.6px; color: {text_col}; }}
    h1 {{ font-size: 3rem !important; font-weight: 800 !important; }}

    [data-testid="stSidebar"] {{
        background: {sidebar_bg};
        border-right: 1px solid {border_col};
    }}

    [data-testid="stMetric"] {{
        background: {card_grad};
        border: 1px solid {border_col};
        border-left: 4px solid {RED};
        clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 0 100%);
        padding: 16px 18px;
        box-shadow: {shadow};
    }}
    [data-testid="stMetricLabel"] {{ color: {muted_col} !important; font-size: 0.78rem; letter-spacing: 0.8px; text-transform: uppercase; }}
    [data-testid="stMetricValue"] {{ color: {metric_val} !important; font-family: 'Barlow Condensed', sans-serif; font-size: 2.1rem !important; }}

    div[data-testid="stPlotlyChart"] {{
        background: {panel_bg};
        border: 1px solid {border_col};
        border-radius: 8px;
        padding: 8px;
    }}

    .hud-eyebrow {{
        color: {RED};
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 2.5px;
        text-transform: uppercase;
    }}
    .hud-subtitle {{ color: {muted_col}; font-size: 0.95rem; margin-top: -10px; margin-bottom: 18px; }}

    .watchlist-card {{
        background: {card_grad};
        border: 1px solid {border_col};
        border-top: 3px solid {RED};
        clip-path: polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 0 100%);
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: {shadow};
    }}
    .badge-critical {{ background: rgba(255, 70, 85, 0.16); color: #ff4655; border: 1px solid #ff4655; padding: 2px 8px; font-size: 0.72rem; font-weight: 700; border-radius: 3px; }}
    .badge-elevated {{ background: rgba(245, 158, 11, 0.16); color: #f59e0b; border: 1px solid #f59e0b; padding: 2px 8px; font-size: 0.72rem; font-weight: 700; border-radius: 3px; }}
    .badge-stable {{ background: rgba(14, 165, 233, 0.16); color: #0ea5e9; border: 1px solid #0ea5e9; padding: 2px 8px; font-size: 0.72rem; font-weight: 700; border-radius: 3px; }}

    .hud-callout {{
        border-left: 4px solid {AMBER};
        background: rgba(245, 158, 11, 0.10);
        padding: 11px 15px;
        color: {text_col};
        font-size: 0.88rem;
        border-radius: 0 6px 6px 0;
    }}
    </style>
    """, unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 350) -> go.Figure:
    is_light = st.session_state.get("is_light_theme", False)
    template = "plotly_white" if is_light else "plotly_dark"
    bg = "#ffffff" if is_light else "#1e293b"
    grid = "#e2e8f0" if is_light else "#334155"
    font_col = "#0f172a" if is_light else "#f8fafc"

    fig.update_layout(
        template=template,
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        height=height,
        margin=dict(l=16, r=16, t=48, b=24),
        font=dict(family="Inter", color=font_col, size=12),
        title_font=dict(family="Barlow Condensed", size=18, color=font_col),
        legend_title_text="",
        xaxis=dict(gridcolor=grid, zerolinecolor=grid),
        yaxis=dict(gridcolor=grid, zerolinecolor=grid),
    )
    return fig
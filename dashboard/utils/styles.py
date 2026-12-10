import plotly.graph_objects as go
import streamlit as st

PLOT_BG = "#1e293b"
GRID = "#334155"
RED = "#ff4655"
CYAN = "#38e8f5"
AMBER = "#ffbe3d"
GREEN = "#2ee59d"

BAND_COLORS = {
    "Stable": CYAN,
    "Mild Signs": AMBER,
    "Mild": AMBER,
    "Elevated": "#ff8533",
    "Strong Potential Tilt": RED,
    "Strong": RED,
    "Insufficient Data": "#64748b",
}


def inject_hud_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        background: radial-gradient(circle at 85% 0%, #1e293b 0%, #0f172a 55%);
        color: #f8fafc;
    }

    header[data-testid="stHeader"] {
        background: rgba(15, 23, 42, 0.9) !important;
        border-bottom: 1px solid #1e293b;
    }

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3 {
        font-family: 'Barlow Condensed', sans-serif !important;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #f8fafc;
    }
    h1 { font-size: 3rem !important; font-weight: 800 !important; }

    [data-testid="stSidebar"] {
        background: #0b1120;
        border-right: 1px solid #334155;
    }

    /* Angled Tactical Metric Cards */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e293b 0%, #162032 100%);
        border: 1px solid #334155;
        border-left: 4px solid #ff4655;
        clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 0 100%);
        padding: 16px 18px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    [data-testid="stMetricLabel"] {
        color: #cbd5e1 !important;
        font-size: 0.78rem;
        letter-spacing: 0.8px;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-family: 'Barlow Condensed', sans-serif;
        font-size: 2.1rem !important;
    }

    div[data-testid="stPlotlyChart"] {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 8px;
    }

    .hud-eyebrow {
        color: #ff4655;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 2.5px;
        text-transform: uppercase;
    }
    .hud-subtitle { color: #cbd5e1; font-size: 0.95rem; margin-top: -10px; margin-bottom: 18px; }

    .watchlist-card {
        background: linear-gradient(135deg, #1e293b 0%, #162032 100%);
        border: 1px solid #334155;
        border-top: 3px solid #ff4655;
        clip-path: polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 0 100%);
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    .badge-critical { background: rgba(255, 70, 85, 0.18); color: #ff6b77; border: 1px solid #ff4655; padding: 2px 8px; font-size: 0.72rem; font-weight: 700; border-radius: 3px; }
    .badge-elevated { background: rgba(255, 190, 61, 0.18); color: #ffbe3d; border: 1px solid #ffbe3d; padding: 2px 8px; font-size: 0.72rem; font-weight: 700; border-radius: 3px; }
    .badge-stable { background: rgba(56, 232, 245, 0.15); color: #38e8f5; border: 1px solid #38e8f5; padding: 2px 8px; font-size: 0.72rem; font-weight: 700; border-radius: 3px; }

    .hud-callout {
        border-left: 4px solid #ffbe3d;
        background: rgba(255, 190, 61, 0.10);
        padding: 11px 15px;
        color: #f8fafc;
        font-size: 0.88rem;
        border-radius: 0 6px 6px 0;
    }
    </style>
    """, unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_BG,
        height=height,
        margin=dict(l=16, r=16, t=48, b=24),
        font=dict(family="Inter", color="#f8fafc", size=12),
        title_font=dict(family="Barlow Condensed", size=18, color="#f8fafc"),
        legend_title_text="",
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
    )
    return fig
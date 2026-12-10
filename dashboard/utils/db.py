from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "data" / "features"


@st.cache_resource
def get_duckdb_conn():
    """Initialize an in-memory DuckDB instance and register feature CSVs as views."""
    con = duckdb.connect(database=":memory:")

    files = {
        "gti": "gamesense_gti.csv",
        "paber": "gamesense_paber.csv",
        "validation": "gamesense_validation_paber.csv",
        "predictions": "gamesense_paber_predictions.csv",
        "comparison": "gamesense_paber_comparison.csv",
        "bootstrap": "gamesense_paber_bootstrap_summary.csv",
    }

    for view_name, filename in files.items():
        path = FEATURE_DIR / filename
        if path.exists():
            # Use forward slashes for DuckDB SQL compatibility on Windows
            safe_path = str(path).replace("\\", "/")
            con.execute(
                f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_csv_auto('{safe_path}', ignore_errors=True)"
            )
    return con


@st.cache_data(show_spinner=False)
def load_merged_player_data() -> pd.DataFrame:
    """Load unified GTI + PABER player-map dataset using DuckDB/pandas safe join."""
    gti_path = FEATURE_DIR / "gamesense_gti.csv"
    paber_path = FEATURE_DIR / "gamesense_paber.csv"

    if not gti_path.exists():
        return pd.DataFrame()

    gti = pd.read_csv(gti_path, low_memory=False)
    if not paber_path.exists():
        return gti

    paber = pd.read_csv(paber_path, low_memory=False)
    join_keys = [c for c in ["match_id", "game_id", "player_id"] if c in gti.columns and c in paber.columns]

    if not join_keys and "player_id" in gti.columns and "player_id" in paber.columns:
        join_keys = ["player_id"]

    paber_cols = [
        c for c in ["paber_score", "PABER", "paber", "paber_risk_score", "paber_level", "paber_category", "paber_persistence"]
        if c in paber.columns and c not in join_keys
    ]

    if join_keys and paber_cols:
        paber_clean = paber[join_keys + paber_cols].drop_duplicates(join_keys, keep="last")
        merged = gti.merge(paber_clean, on=join_keys, how="left", suffixes=("", "_paber"))
    else:
        merged = gti.copy()

    for col in ["gti_score", "GTI", "gti", "paber_score", "PABER", "paber", "paber_risk_score"]:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")

    return merged


@st.cache_data(show_spinner=False)
def load_table(filename: str) -> pd.DataFrame:
    path = FEATURE_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def find_col(df: pd.DataFrame, candidates: list[str]):
    if df is None or df.empty:
        return None
    return next((c for c in candidates if c in df.columns), None)
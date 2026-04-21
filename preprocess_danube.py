"""
preprocess_danube.py
────────────────────
Preprocesses the Danube River ICPDR dataset into per-station daily CSVs
with the same schema expected by train_model.py:
  - Spectral bands + derived indices
  - Hydro-met features (streamflow, precipitation, water_temp_c)
  - Water quality targets: DO, TP, NO3-N, EC, OD, Chl-a
  - All continuous features linearly interpolated (gaps filled)
  - WQ targets left as NaN except on real measurement dates

Output: data/danube_processed/<station_id>_daily.csv
"""

import os, sys, warnings
import numpy as np
import pandas as pd
from datetime import date

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(BASE_DIR, "data", "danube_spectral_live.csv")
OUT_DIR    = os.path.join(BASE_DIR, "data", "danube_processed")

STATIONS = ["SRB00001","SRB00040","SRB00002","SRB00041","SRB00003","SRB00005","SRB00006"]

SPECTRAL_BANDS   = ["Blue","Green","Red","NIR","SWIR1","SWIR2","RedEdge1","RedEdge2","RedEdge3"]
SPECTRAL_INDICES = ["NDWI","NDVI","NDTI","BR_ratio","GR_ratio","NIRG","SWIR_ratio","season_sin","season_cos"]
HYDRO_MET        = ["streamflow","precipitation","water_temp_c"]
WQ_TARGETS       = ["dissolved_oxygen","total_phosphorus","nitrate_n",
                     "electrical_conductance","oxygen_demand","chlorophyll_a"]

ALL_INPUT_FEATURES = SPECTRAL_BANDS + SPECTRAL_INDICES + HYDRO_MET


def fill_gaps(df: pd.DataFrame, cols: list, method="linear") -> pd.DataFrame:
    """Linearly interpolate input features to fill satellite/hydro gaps."""
    for col in cols:
        if col in df.columns:
            df[col] = df[col].interpolate(method=method, limit_direction="both")
            df[col] = df[col].fillna(df[col].median())
    return df


def outlier_clip(df: pd.DataFrame, cols: list, z_thresh=4.0) -> pd.DataFrame:
    """Winsorize extreme outliers (>z_thresh std devs) in feature columns."""
    for col in cols:
        if col not in df.columns:
            continue
        m, s = df[col].mean(), df[col].std()
        if s > 0:
            df[col] = df[col].clip(m - z_thresh * s, m + z_thresh * s)
    return df


def process_station(df_all: pd.DataFrame, station_id: str) -> pd.DataFrame:
    df = df_all[df_all["station_id"] == station_id].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Build complete daily date range
    full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_range).rename_axis("date").reset_index()
    df["station_id"] = station_id

    # Fill input features
    df = fill_gaps(df, ALL_INPUT_FEATURES)
    df = outlier_clip(df, SPECTRAL_BANDS + SPECTRAL_INDICES)

    # Add computed spectral indices if missing
    eps = 1e-8
    if "NDWI" not in df.columns or df["NDWI"].isna().all():
        df["NDWI"] = (df["Green"] - df["NIR"]) / (df["Green"] + df["NIR"] + eps)
    if "NDVI" not in df.columns or df["NDVI"].isna().all():
        df["NDVI"] = (df["NIR"] - df["Red"]) / (df["NIR"] + df["Red"] + eps)
    if "NDTI" not in df.columns or df["NDTI"].isna().all():
        df["NDTI"] = (df["Red"] - df["Green"]) / (df["Red"] + df["Green"] + eps)

    doy = df["date"].dt.dayofyear
    df["season_sin"] = np.sin(2 * np.pi * doy / 365)
    df["season_cos"] = np.cos(2 * np.pi * doy / 365)

    # WQ targets: keep only real measurement dates (no interpolation)
    for col in WQ_TARGETS:
        if col not in df.columns:
            df[col] = np.nan

    # Round features to 6 dp for cleanliness
    feat_cols = [c for c in ALL_INPUT_FEATURES if c in df.columns]
    df[feat_cols] = df[feat_cols].round(6)

    return df


def print_summary(station_id: str, df: pd.DataFrame):
    print(f"\n  Station {station_id}")
    print(f"    Total rows : {len(df):,}")
    print(f"    Date range : {df['date'].min().date()} to {df['date'].max().date()}")
    for col in WQ_TARGETS:
        n = df[col].notna().sum()
        if n > 0:
            print(f"    {col:<26} {n:4d} real measurements")
    missing_pct = df[SPECTRAL_BANDS].isna().mean().mean() * 100
    print(f"    Spectral gaps after fill: {missing_pct:.1f}%")


def main():
    print("=" * 60)
    print("  AquaWatch Danube — Preprocessing Pipeline")
    print(f"  Run date: {date.today()}")
    print("=" * 60)

    if not os.path.exists(INPUT_PATH):
        print(f"ERROR: {INPUT_PATH} not found. Run fetch_gee_imagery.py first.")
        sys.exit(1)

    print(f"\n[STEP 1] Loading spectral+WQ data from {INPUT_PATH}")
    df_all = pd.read_csv(INPUT_PATH, parse_dates=["date"])
    print(f"  {len(df_all):,} rows, {len(df_all.columns)} columns")
    print(f"  Stations: {sorted(df_all['station_id'].unique().tolist())}")

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"\n[STEP 2] Processing each station -> {OUT_DIR}/")

    all_stats = {}
    for sid in STATIONS:
        sub = df_all[df_all["station_id"] == sid]
        if sub.empty:
            print(f"  WARN: no data for {sid}, skipping")
            continue

        df_out = process_station(df_all, sid)
        out_path = os.path.join(OUT_DIR, f"{sid}_daily.csv")
        df_out.to_csv(out_path, index=False)

        wq_counts = {col: int(df_out[col].notna().sum()) for col in WQ_TARGETS}
        all_stats[sid] = wq_counts
        print_summary(sid, df_out)

    # Coverage audit
    print("\n[STEP 3] Coverage Audit")
    print(f"  {'Station':<16} " + "  ".join(f"{c[:8]:<8}" for c in WQ_TARGETS))
    print("  " + "-" * 72)
    for sid, counts in all_stats.items():
        row = f"  {sid:<16} " + "  ".join(f"{counts.get(c, 0):<8}" for c in WQ_TARGETS)
        print(row)

    # Write combined all-station file for reference
    combined = pd.concat(
        [pd.read_csv(os.path.join(OUT_DIR, f"{sid}_daily.csv"), parse_dates=["date"])
         for sid in STATIONS if os.path.exists(os.path.join(OUT_DIR, f"{sid}_daily.csv"))],
        ignore_index=True
    )
    combined_path = os.path.join(OUT_DIR, "all_stations_daily.csv")
    combined.to_csv(combined_path, index=False)
    print(f"\n[DONE] Combined file: {combined_path} ({len(combined):,} rows)")
    print("[OK] Preprocessing complete. Ready for augmentation.")


if __name__ == "__main__":
    main()

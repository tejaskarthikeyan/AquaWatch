"""
augment_danube_gan.py
──────────────────────
Uses CTGAN (Conditional Tabular GAN) to augment the sparse Danube water quality
measurements. CTGAN learns the joint distribution of all features and generates
realistic synthetic rows that match the statistical properties of real data.

Why needed: The Danube dataset has only ~130 real WQ measurement dates per
station over 11 years — far too few to train a deep model. CTGAN generates
synthetic measurement rows with plausible feature correlations.

Usage:
    python augment_danube_gan.py --multiplier 3 --epochs 200

    --multiplier  How many synthetic rows per real row (default 3)
    --epochs      CTGAN training epochs (default 200, more = better quality)
    --output-dir  Where to save augmented CSVs (default data/danube_augmented_gan)
"""

import os, sys, warnings, argparse
import numpy as np
import pandas as pd
from datetime import date

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROC_DIR    = os.path.join(BASE_DIR, "data", "danube_processed")
DEFAULT_OUT = os.path.join(BASE_DIR, "data", "danube_augmented_gan")

STATIONS    = ["SRB00001","SRB00040","SRB00002","SRB00041","SRB00003","SRB00005","SRB00006"]

FEATURE_COLS = [
    "Blue","Green","Red","NIR","SWIR1","SWIR2","RedEdge1","RedEdge2","RedEdge3",
    "NDWI","NDVI","NDTI","BR_ratio","GR_ratio","NIRG","SWIR_ratio",
    "season_sin","season_cos","streamflow","precipitation","water_temp_c",
]
WQ_TARGETS = ["dissolved_oxygen","total_phosphorus","nitrate_n",
              "electrical_conductance","oxygen_demand","chlorophyll_a"]

# Physical bounds — clamp generated values to stay realistic
BOUNDS = {
    "dissolved_oxygen":       (3.0,  16.0),
    "total_phosphorus":       (0.005, 2.0),
    "nitrate_n":              (0.05, 12.0),
    "electrical_conductance": (200,  950.0),
    "oxygen_demand":          (0.3,  15.0),
    "chlorophyll_a":          (0.0,   0.20),
    "Blue":   (0.0, 0.5), "Green": (0.0, 0.5), "Red":  (0.0, 0.5),
    "NIR":    (0.0, 0.8), "SWIR1": (0.0, 0.8), "SWIR2":(0.0, 0.8),
    "streamflow": (200, 15000), "water_temp_c": (-1, 32),
}


def fit_ctgan(df_train: pd.DataFrame, epochs: int):
    """Fit a CTGAN model on the training data."""
    try:
        from ctgan import CTGAN
        model = CTGAN(epochs=epochs, verbose=True)
        model.fit(df_train)
        return model, "ctgan"
    except ImportError:
        pass

    # Fallback: SDV's GaussianCopulaSynthesizer (much faster, still good)
    try:
        from sdv.single_table import GaussianCopulaSynthesizer
        from sdv.metadata import SingleTableMetadata
        meta = SingleTableMetadata()
        meta.detect_from_dataframe(df_train)
        model = GaussianCopulaSynthesizer(meta)
        model.fit(df_train)
        return model, "gaussian_copula"
    except Exception:
        pass

    return None, "none"


def gaussian_fallback(df_real: pd.DataFrame, n_synthetic: int, seed: int) -> pd.DataFrame:
    """Fallback: multivariate Gaussian noise around real data statistics."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_synthetic):
        base = df_real.sample(1, random_state=int(rng.integers(0, 10000))).iloc[0]
        row  = {}
        for col in df_real.columns:
            std = df_real[col].std() * 0.25
            row[col] = base[col] + rng.normal(0, max(std, 1e-8))
        rows.append(row)
    return pd.DataFrame(rows, columns=df_real.columns)


def clamp_bounds(df: pd.DataFrame) -> pd.DataFrame:
    for col, (lo, hi) in BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    return df


def augment_station(sid: str, df: pd.DataFrame, multiplier: int, epochs: int,
                    out_dir: str) -> pd.DataFrame:
    # Only augment rows that have at least one real WQ measurement
    has_wq = df[WQ_TARGETS].notna().any(axis=1)
    df_real = df[has_wq].copy()

    if len(df_real) < 5:
        print(f"  {sid}: only {len(df_real)} WQ rows — skipping GAN, using Gaussian fallback")
        use_fallback = True
    else:
        use_fallback = False

    # Columns available for training
    avail_wq  = [c for c in WQ_TARGETS    if c in df_real.columns and df_real[c].notna().any()]
    avail_feat= [c for c in FEATURE_COLS  if c in df_real.columns]
    train_cols = avail_feat + avail_wq

    df_train = df_real[train_cols].dropna(subset=avail_wq).reset_index(drop=True)
    n_real   = len(df_train)
    n_synth  = n_real * multiplier

    print(f"  {sid}: {n_real} real WQ rows -> generating {n_synth} synthetic rows")

    if use_fallback or n_real < 10:
        df_synth = gaussian_fallback(df_train, n_synth, seed=hash(sid) % 9999)
        method   = "gaussian_fallback"
    else:
        model, method = fit_ctgan(df_train, epochs)
        if model is None:
            print(f"    No GAN available — using Gaussian fallback")
            df_synth = gaussian_fallback(df_train, n_synth, seed=hash(sid) % 9999)
            method   = "gaussian_fallback"
        else:
            if method == "ctgan":
                df_synth = model.sample(n_synth)
            else:
                df_synth = model.sample(n_synth)
            print(f"    Method: {method}")

    df_synth["station_id"] = sid
    df_synth["is_synthetic"] = True
    df_real["is_synthetic"]  = False

    # Clamp to physical bounds
    df_synth = clamp_bounds(df_synth)

    # Combine real + synthetic
    df_aug = pd.concat([df_real.assign(is_synthetic=False), df_synth], ignore_index=True)

    # Save per-station
    out_path = os.path.join(out_dir, f"{sid}_augmented.csv")
    df_aug.to_csv(out_path, index=False)

    # Stats comparison
    print(f"    Output: {len(df_aug)} rows ({n_real} real + {len(df_synth)} synthetic)")
    for col in avail_wq[:3]:
        r_mean, r_std = df_real[col].mean(), df_real[col].std()
        s_mean, s_std = df_synth[col].mean(), df_synth[col].std()
        print(f"    {col:<28} real: {r_mean:.3f}+/-{r_std:.3f}  synth: {s_mean:.3f}+/-{s_std:.3f}")

    return df_aug


def main():
    parser = argparse.ArgumentParser(description="CTGAN augmentation for Danube WQ data")
    parser.add_argument("--multiplier",  type=int, default=3,   help="Synthetic rows per real row")
    parser.add_argument("--epochs",      type=int, default=200, help="GAN training epochs")
    parser.add_argument("--output-dir",  type=str, default=DEFAULT_OUT)
    args = parser.parse_args()

    print("=" * 60)
    print("  AquaWatch Danube — CTGAN Data Augmentation")
    print(f"  Multiplier: {args.multiplier}x   Epochs: {args.epochs}")
    print(f"  Run date: {date.today()}")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)

    total_real, total_synth = 0, 0
    for sid in STATIONS:
        path = os.path.join(PROC_DIR, f"{sid}_daily.csv")
        if not os.path.exists(path):
            print(f"  WARN: {path} not found, skipping")
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        df_aug = augment_station(sid, df, args.multiplier, args.epochs, args.output_dir)
        total_real  += int((~df_aug["is_synthetic"]).sum())
        total_synth += int(df_aug["is_synthetic"].sum())

    print(f"\n[DONE] Total: {total_real} real + {total_synth} synthetic = "
          f"{total_real+total_synth} rows across all stations")
    print(f"[OK] Augmented data saved to {args.output_dir}/")


if __name__ == "__main__":
    main()

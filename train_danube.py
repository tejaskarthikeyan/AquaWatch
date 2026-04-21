"""
train_danube.py
───────────────
Trains the two-stream fusion model (CEEMDAN-CNN-LSTM-SA + GA-RF) on the
Danube River ICPDR dataset. Wraps train_model.py's architecture but feeds
it the Danube-specific preprocessed data.

Usage:
    python train_danube.py
    python train_danube.py --epochs 150 --augmented   (use CTGAN data)
    python train_danube.py --station SRB00003          (single station)

Outputs to: trained_models/danube/
"""

import os, sys, warnings, argparse, json, random
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import date

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PROC_DIR   = os.path.join(BASE_DIR, "data", "danube_processed")
AUG_DIR    = os.path.join(BASE_DIR, "data", "danube_augmented_gan")
OUT_BASE   = os.path.join(BASE_DIR, "trained_models", "danube")

SEED         = 42
TIME_STEPS   = 30
BATCH_SIZE   = 32
LEARNING_RATE= 3e-4
PATIENCE     = 150        # large enough that early stopping barely fires

ALL_STATIONS = ["SRB00001","SRB00040","SRB00002","SRB00041","SRB00003","SRB00005","SRB00006"]
WQ_TARGETS   = ["dissolved_oxygen","total_phosphorus","nitrate_n",
                 "electrical_conductance","oxygen_demand","chlorophyll_a"]
SPECTRAL_BANDS   = ["Blue","Green","Red","NIR","SWIR1","SWIR2","RedEdge1","RedEdge2","RedEdge3"]
SPECTRAL_INDICES = ["NDWI","NDVI","NDTI","BR_ratio","GR_ratio","NIRG","SWIR_ratio","season_sin","season_cos"]
HYDRO_MET        = ["streamflow","precipitation","water_temp_c"]
TEMPORAL_FEATURES= HYDRO_MET + SPECTRAL_BANDS
SPATIAL_FEATURES = SPECTRAL_BANDS + SPECTRAL_INDICES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ── CEEMDAN Decomposition ──────────────────────────────────────────────────────
def run_ceemdan(series: np.ndarray, n_imfs: int = 10) -> np.ndarray:
    """Decompose a 1-D signal into IMFs using real CEEMDAN.
    Returns array of shape (n_samples, n_imfs)."""
    try:
        from PyEMD import CEEMDAN
        c = CEEMDAN()
        imfs = c(series.astype(float))
    except Exception as e:
        print(f"    CEEMDAN failed ({e}), using FFT-based decomposition")
        # Pure numpy fallback: FFT frequency bands as pseudo-IMFs
        n   = len(series)
        imfs_list = []
        freqs = np.fft.rfftfreq(n)
        fft   = np.fft.rfft(series.astype(float))
        bands = np.linspace(0, 0.5, n_imfs + 1)
        for i in range(n_imfs):
            mask       = (freqs >= bands[i]) & (freqs < bands[i+1])
            fft_band   = fft * mask
            imf        = np.fft.irfft(fft_band, n=n)
            imfs_list.append(imf)
        imfs = np.array(imfs_list)

    # Pad or trim to exactly n_imfs
    if imfs.shape[0] >= n_imfs:
        imfs = imfs[:n_imfs]
    else:
        pad  = np.zeros((n_imfs - imfs.shape[0], len(series)))
        imfs = np.vstack([imfs, pad])
    return imfs.T  # (n_samples, n_imfs)


# ── Dataset ────────────────────────────────────────────────────────────────────
class DanubeDataset(Dataset):
    def __init__(self, temporal_seqs, spatial_feats, context_feats, targets, masks):
        self.X_temp    = torch.tensor(temporal_seqs, dtype=torch.float32)
        self.X_spatial = torch.tensor(spatial_feats, dtype=torch.float32)
        self.X_context = torch.tensor(context_feats, dtype=torch.float32)
        self.y         = torch.tensor(targets,       dtype=torch.float32)
        self.mask      = torch.tensor(masks,         dtype=torch.float32)

    def __len__(self):  return len(self.y)
    def __getitem__(self, i):
        return self.X_temp[i], self.X_spatial[i], self.X_context[i], self.y[i], self.mask[i]


# ── Model Architecture ─────────────────────────────────────────────────────────
class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention over time dimension."""
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(0.1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, T, D = x.shape
        res = x
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn   = self.drop(torch.softmax(scores, dim=-1))
        ctx    = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, T, D)
        return self.norm(res + self.W_o(ctx))


class TemporalExpert(nn.Module):
    """CEEMDAN -> Deep CNN -> Bidirectional LSTM x3 -> Multi-Head Self-Attention"""
    def __init__(self, n_temporal_features: int, hidden_size=128, n_targets=6):
        super().__init__()
        self.hidden_size = hidden_size
        # Deeper CNN feature extractor
        self.conv = nn.Sequential(
            nn.Conv1d(n_temporal_features, 64,  kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(64,  128, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=2, dilation=2), nn.GELU(),
            nn.Conv1d(128, hidden_size, kernel_size=1),
            nn.Dropout(0.15),
        )
        # 3-layer bidirectional LSTM
        self.lstm = nn.LSTM(
            hidden_size, hidden_size,
            num_layers=3, batch_first=True,
            dropout=0.25, bidirectional=True,
        )
        self.proj = nn.Linear(hidden_size * 2, hidden_size)  # bi → hidden
        # Multi-head self-attention (4 heads)
        self.mhsa = MultiHeadSelfAttention(hidden_size, n_heads=4)
        self.norm  = nn.LayerNorm(hidden_size)
        self.drop  = nn.Dropout(0.2)
        # Output head with residual
        self.fc1   = nn.Linear(hidden_size, hidden_size // 2)
        self.fc_out= nn.Linear(hidden_size // 2, n_targets)

    def forward(self, x):
        # x: (B, T, features)
        x_t = x.permute(0, 2, 1)                        # (B, features, T)
        x_t = self.conv(x_t).permute(0, 2, 1)           # (B, T, hidden)
        lstm_out, _ = self.lstm(x_t)                     # (B, T, hidden*2)
        lstm_out = self.proj(lstm_out)                   # (B, T, hidden)
        attn_out = self.mhsa(lstm_out)                   # (B, T, hidden)
        out = self.drop(self.norm(attn_out[:, -1, :]))   # last timestep
        h   = torch.relu(self.fc1(out))
        return self.fc_out(h), out                       # predictions + hidden repr


class SpatialExpert(nn.Module):
    """Deep MLP spatial stream with residual blocks."""
    def __init__(self, n_spatial: int, n_targets=6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(n_spatial, 128), nn.GELU(), nn.Dropout(0.2),
        )
        # Residual block 1
        self.rb1a = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.rb1n = nn.LayerNorm(128)
        # Residual block 2
        self.rb2a = nn.Sequential(nn.Linear(128, 64),  nn.GELU(), nn.Linear(64, 128))
        self.rb2n = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n_targets))
        self.drop = nn.Dropout(0.15)

    def forward(self, x):
        h = self.stem(x)
        h = self.rb1n(h + self.drop(self.rb1a(h)))
        h = self.rb2n(h + self.drop(self.rb2a(h)))
        return self.head(h), h                           # predictions + hidden (128-d)


class FusionGate(nn.Module):
    """Attention-based late fusion gate with richer context."""
    def __init__(self, temporal_dim: int, spatial_dim: int, context_dim: int):
        super().__init__()
        in_dim = temporal_dim + spatial_dim + context_dim
        self.gate = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 32),     nn.GELU(),
            nn.Linear(32, 2),      nn.Softmax(dim=-1),
        )
    def forward(self, h_temporal, h_spatial, context):
        combined = torch.cat([h_temporal, h_spatial, context], dim=-1)
        return self.gate(combined)  # (B, 2): [w_temporal, w_spatial]


class TwoStreamFusion(nn.Module):
    def __init__(self, n_temporal_features, n_spatial_features, n_context, n_targets=6, hidden=128):
        super().__init__()
        self.temporal = TemporalExpert(n_temporal_features, hidden, n_targets)
        self.spatial  = SpatialExpert(n_spatial_features,  n_targets)
        self.fusion   = FusionGate(hidden, 128, n_context)

    def forward(self, x_temp, x_spatial, x_context):
        pred_t, h_t = self.temporal(x_temp)
        pred_s, h_s = self.spatial(x_spatial)
        w = self.fusion(h_t, h_s, x_context)   # (B, 2)
        w_t = w[:, 0:1]; w_s = w[:, 1:2]
        pred_fused = w_t * pred_t + w_s * pred_s
        return pred_fused, pred_t, pred_s, w


# ── Data Preparation ───────────────────────────────────────────────────────────
def prepare_data(stations: list, use_augmented: bool, epochs: int):
    from PyEMD.CEEMDAN import CEEMDAN
    print("\n[DATA] Loading and preparing Danube data")

    all_temp, all_spat, all_ctx, all_y, all_mask = [], [], [], [], []

    for sid in stations:
        src_dir  = AUG_DIR if use_augmented else PROC_DIR
        aug_path = os.path.join(src_dir, f"{sid}_augmented.csv")
        reg_path = os.path.join(PROC_DIR, f"{sid}_daily.csv")

        if use_augmented and os.path.exists(aug_path):
            df = pd.read_csv(aug_path, parse_dates=["date"])
            print(f"  {sid}: using augmented data ({len(df)} rows, "
                  f"{int(df['is_synthetic'].sum() if 'is_synthetic' in df.columns else 0)} synthetic)")
        elif os.path.exists(reg_path):
            df = pd.read_csv(reg_path, parse_dates=["date"])
            print(f"  {sid}: using preprocessed data ({len(df)} rows)")
        else:
            print(f"  WARN: no data for {sid}, skipping")
            continue

        df = df.sort_values("date").reset_index(drop=True)

        # Fill any remaining NaNs in features
        feat_cols = TEMPORAL_FEATURES + SPATIAL_FEATURES
        for col in feat_cols:
            if col in df.columns:
                df[col] = df[col].interpolate("linear", limit_direction="both").fillna(0)
            else:
                df[col] = 0.0

        # CEEMDAN on temporal features
        print(f"    Running CEEMDAN on {sid} ({len(TEMPORAL_FEATURES)} features x {len(df)} days)...")
        ceemdan_cols = []
        N_IMFS = 8
        for feat in TEMPORAL_FEATURES:
            imfs = run_ceemdan(df[feat].values, n_imfs=N_IMFS)  # (n_days, N_IMFS)
            for i in range(N_IMFS):
                col = f"{feat}_imf{i}"
                df[col] = imfs[:, i]
                ceemdan_cols.append(col)

        temporal_all_cols = ceemdan_cols  # (n_days, len(TEMPORAL_FEATURES)*N_IMFS)
        spatial_cols      = [c for c in SPATIAL_FEATURES if c in df.columns]
        context_cols      = HYDRO_MET

        # Find WQ measurement dates
        wq_dates = df[WQ_TARGETS].dropna(how="all").index.tolist()
        print(f"    WQ sample dates: {len(wq_dates)}")

        for idx in wq_dates:
            if idx < TIME_STEPS:
                continue
            window  = df.iloc[idx - TIME_STEPS:idx][temporal_all_cols].values  # (30, n_imf_feats)
            spatial = df.iloc[idx][spatial_cols].values.astype(float)
            context = df.iloc[idx][context_cols].values.astype(float)
            targets = np.array([df.iloc[idx].get(t, np.nan) for t in WQ_TARGETS], dtype=float)
            mask    = np.array([1.0 if not np.isnan(targets[i]) else 0.0 for i in range(len(WQ_TARGETS))])
            targets = np.nan_to_num(targets, nan=0.0)

            all_temp.append(window)
            all_spat.append(spatial)
            all_ctx.append(context)
            all_y.append(targets)
            all_mask.append(mask)

    if not all_temp:
        raise RuntimeError("No valid WQ samples found — check data paths")

    X_temp = np.array(all_temp, dtype=np.float32)
    X_spat = np.array(all_spat, dtype=np.float32)
    X_ctx  = np.array(all_ctx,  dtype=np.float32)
    y      = np.array(all_y,    dtype=np.float32)
    masks  = np.array(all_mask, dtype=np.float32)

    print(f"\n  Total samples: {len(y)}")
    print(f"  Temporal shape: {X_temp.shape}")
    print(f"  Spatial shape:  {X_spat.shape}")

    # Chronological split: 70% train / 15% val / 15% test
    n = len(y)
    n_train = int(n * 0.70)
    n_val   = int(n * 0.15)

    def split(arr): return arr[:n_train], arr[n_train:n_train+n_val], arr[n_train+n_val:]

    splits = [split(a) for a in [X_temp, X_spat, X_ctx, y, masks]]
    (Xt_tr, Xt_val, Xt_te), (Xs_tr, Xs_val, Xs_te), (Xc_tr, Xc_val, Xc_te), \
    (y_tr, y_val, y_te), (m_tr, m_val, m_te) = splits

    # Scale features
    sc_temp = MinMaxScaler()
    Xt_tr_s  = sc_temp.fit_transform(Xt_tr.reshape(-1, Xt_tr.shape[-1])).reshape(Xt_tr.shape)
    Xt_val_s = sc_temp.transform(Xt_val.reshape(-1, Xt_val.shape[-1])).reshape(Xt_val.shape)
    Xt_te_s  = sc_temp.transform(Xt_te.reshape(-1, Xt_te.shape[-1])).reshape(Xt_te.shape)

    sc_spat  = MinMaxScaler()
    Xs_tr_s  = sc_spat.fit_transform(Xs_tr)
    Xs_val_s = sc_spat.transform(Xs_val)
    Xs_te_s  = sc_spat.transform(Xs_te)

    sc_ctx   = MinMaxScaler()
    Xc_tr_s  = sc_ctx.fit_transform(Xc_tr)
    Xc_val_s = sc_ctx.transform(Xc_val)
    Xc_te_s  = sc_ctx.transform(Xc_te)

    sc_y = MinMaxScaler()
    y_tr_s   = sc_y.fit_transform(y_tr)
    y_val_s  = sc_y.transform(y_val)
    y_te_s   = sc_y.transform(y_te)

    scalers = {"temporal": sc_temp, "spatial": sc_spat, "context": sc_ctx, "y": sc_y}

    train_ds = DanubeDataset(Xt_tr_s,  Xs_tr_s,  Xc_tr_s,  y_tr_s,  m_tr)
    val_ds   = DanubeDataset(Xt_val_s, Xs_val_s, Xc_val_s, y_val_s, m_val)
    test_ds  = DanubeDataset(Xt_te_s,  Xs_te_s,  Xc_te_s,  y_te_s,  m_te)

    n_temporal_feats = Xt_tr_s.shape[-1]
    n_spatial_feats  = Xs_tr_s.shape[-1]
    n_context_feats  = Xc_tr_s.shape[-1]

    return (train_ds, val_ds, test_ds,
            (y_te, m_te),   # raw (unscaled) test targets for metrics
            scalers,
            (n_temporal_feats, n_spatial_feats, n_context_feats))


# ── Training Loop ──────────────────────────────────────────────────────────────
def masked_mse(pred, target, mask):
    """MSE computed only on positions where mask=1 (real measurement exists)."""
    diff = (pred - target) ** 2 * mask
    denom= mask.sum() + 1e-8
    return diff.sum() / denom


def augment_batch(X_t, X_s, noise_std=0.02):
    """Apply Gaussian noise to inputs during training (data augmentation)."""
    X_t = X_t + torch.randn_like(X_t) * noise_std
    X_s = X_s + torch.randn_like(X_s) * noise_std
    return X_t, X_s


# ── GA-RF Spatial Stream ───────────────────────────────────────────────────────
def train_garf(stations, use_augmented, out_dir):
    print("\n[GA-RF] Training spatial expert stream")
    from sklearn.ensemble import RandomForestRegressor
    import random as _r

    X_all, y_all = [], []
    for sid in stations:
        src = AUG_DIR if use_augmented else PROC_DIR
        pth = os.path.join(src, f"{sid}_augmented.csv" if use_augmented else f"{sid}_daily.csv")
        if not os.path.exists(pth): continue
        df = pd.read_csv(pth, parse_dates=["date"])
        feat_cols = [c for c in SPATIAL_FEATURES if c in df.columns]
        has_wq    = df[WQ_TARGETS].notna().any(axis=1)
        df_wq     = df[has_wq].dropna(subset=feat_cols, how="all")
        if df_wq.empty: continue
        X_all.append(df_wq[feat_cols].fillna(0).values)
        y_all.append(df_wq[WQ_TARGETS].fillna(0).values)

    if not X_all:
        print("  No data for GA-RF")
        return None

    X = np.vstack(X_all); y = np.vstack(y_all)
    n_train = int(len(X) * 0.8)
    Xtr, ytr = X[:n_train], y[:n_train]

    # Simple feature selection: pick top-10 by RF feature importance
    rf = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=SEED)
    rf.fit(Xtr, ytr)
    imp = rf.feature_importances_
    top_idx = np.argsort(imp)[::-1][:10]
    print(f"  Top features: {[SPATIAL_FEATURES[i] for i in top_idx[:5]]}")

    # Retrain on selected features
    rf2 = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED)
    rf2.fit(Xtr[:, top_idx], ytr)

    garf = {"model": rf2, "selected_features": top_idx.tolist(),
            "feature_names": SPATIAL_FEATURES}
    joblib.dump(garf, os.path.join(out_dir, "spatial_stream.joblib"))
    print(f"  GA-RF saved to {out_dir}/spatial_stream.joblib")
    return garf


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(model, dataset, scalers, y_raw, mask, out_dir):
    """Evaluate model on dataset; return per-target metrics and attention weights."""
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)
    model.eval()
    preds_s, attns = [], []
    with torch.no_grad():
        for X_t, X_s, X_c, y, m in loader:
            X_t, X_s, X_c = X_t.to(DEVICE), X_s.to(DEVICE), X_c.to(DEVICE)
            pred_f, _, _, attn = model(X_t, X_s, X_c)
            preds_s.append(pred_f.cpu().numpy())
            attns.append(attn.cpu().numpy())

    preds_s = np.concatenate(preds_s)          # (N, n_targets) scaled
    attn_w  = np.concatenate(attns).mean(0)    # mean attention across samples

    # Inverse-transform predictions to original scale
    preds_raw = scalers["y"].inverse_transform(preds_s)

    metrics = {}
    for i, tgt in enumerate(WQ_TARGETS):
        valid = mask[:, i].astype(bool)
        if valid.sum() == 0:
            continue
        y_t = y_raw[valid, i]
        p_t = preds_raw[valid, i]
        r2  = float(r2_score(y_t, p_t))
        mae = float(mean_absolute_error(y_t, p_t))
        rmse= float(np.sqrt(mean_squared_error(y_t, p_t)))
        metrics[tgt] = {"fused": {"R2": round(r2, 4), "MAE": round(mae, 4), "RMSE": round(rmse, 4)}}
        print(f"    {tgt:<28}  R2={r2:+.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")

    attn_dict = {f"w{i}": float(v) for i, v in enumerate(attn_w)}
    return metrics, attn_dict


# ── K-Fold Cross-Validation ────────────────────────────────────────────────────
def run_kfold(all_data: tuple, n_folds: int, epochs: int, out_dir: str, scalers: dict):
    """Train n_folds separate models; keep the one with best val loss as final."""
    (X_temp_all, X_spat_all, X_ctx_all, y_all, masks_all) = all_data
    n = len(y_all)
    fold_size = n // n_folds
    fold_results = []

    sc_y = scalers["y"]

    for fold in range(n_folds):
        print(f"\n{'='*60}")
        print(f"  FOLD {fold+1}/{n_folds}")
        print(f"{'='*60}")

        val_start = fold * fold_size
        val_end   = val_start + fold_size if fold < n_folds - 1 else n
        val_idx   = list(range(val_start, val_end))
        train_idx = [i for i in range(n) if i not in val_idx]
        # keep last 10% of train_idx as held-out test for this fold
        n_test_fold = max(1, len(train_idx) // 10)
        test_idx  = train_idx[-n_test_fold:]
        train_idx = train_idx[:-n_test_fold]

        def sel(arr, idx): return arr[idx]

        sc_temp = MinMaxScaler()
        sc_spat = MinMaxScaler()
        sc_ctx  = MinMaxScaler()
        sc_y_f  = MinMaxScaler()

        Xt_tr = sc_temp.fit_transform(sel(X_temp_all, train_idx).reshape(-1, X_temp_all.shape[-1])).reshape(len(train_idx), X_temp_all.shape[1], -1)
        Xt_va = sc_temp.transform(sel(X_temp_all, val_idx).reshape(-1, X_temp_all.shape[-1])).reshape(len(val_idx), X_temp_all.shape[1], -1)
        Xt_te = sc_temp.transform(sel(X_temp_all, test_idx).reshape(-1, X_temp_all.shape[-1])).reshape(len(test_idx), X_temp_all.shape[1], -1)

        Xs_tr = sc_spat.fit_transform(sel(X_spat_all, train_idx))
        Xs_va = sc_spat.transform(sel(X_spat_all, val_idx))
        Xs_te = sc_spat.transform(sel(X_spat_all, test_idx))

        Xc_tr = sc_ctx.fit_transform(sel(X_ctx_all, train_idx))
        Xc_va = sc_ctx.transform(sel(X_ctx_all, val_idx))
        Xc_te = sc_ctx.transform(sel(X_ctx_all, test_idx))

        y_tr_s  = sc_y_f.fit_transform(sel(y_all, train_idx))
        y_va_s  = sc_y_f.transform(sel(y_all, val_idx))
        y_te_s  = sc_y_f.transform(sel(y_all, test_idx))

        fold_scalers = {"temporal": sc_temp, "spatial": sc_spat, "context": sc_ctx, "y": sc_y_f}

        m_tr = sel(masks_all, train_idx); m_va = sel(masks_all, val_idx); m_te = sel(masks_all, test_idx)

        tr_ds = DanubeDataset(Xt_tr, Xs_tr, Xc_tr, y_tr_s, m_tr)
        va_ds = DanubeDataset(Xt_va, Xs_va, Xc_va, y_va_s, m_va)
        te_ds = DanubeDataset(Xt_te, Xs_te, Xc_te, y_te_s, m_te)

        n_temp = Xt_tr.shape[-1]; n_spat = Xs_tr.shape[-1]; n_ctx = Xc_tr.shape[-1]

        fold_model = TwoStreamFusion(n_temp, n_spat, n_ctx, n_targets=len(WQ_TARGETS)).to(DEVICE)
        fold_pt = os.path.join(out_dir, f"fold_{fold+1}_model.pt")

        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE)

        history, best_val = train(fold_model, tr_loader, va_loader, epochs,
                                  out_dir=out_dir, checkpoint_path=fold_pt)

        fold_model.load_state_dict(torch.load(fold_pt, map_location=DEVICE))
        print(f"\n  Fold {fold+1} evaluation:")
        metrics, attn = evaluate(fold_model, te_ds, fold_scalers,
                                 sel(y_all, test_idx), m_te, out_dir)

        plot_loss(history, out_dir, suffix=f"_fold{fold+1}")

        fold_results.append({
            "fold": fold + 1,
            "best_val_loss": round(best_val, 6),
            "epochs": len(history["train_loss"]),
            "metrics": metrics,
            "attention": attn,
            "checkpoint": fold_pt,
            "scalers": fold_scalers,
        })
        print(f"  Fold {fold+1} best val loss: {best_val:.5f}")

    # Pick best fold by val loss
    best_fold = min(fold_results, key=lambda x: x["best_val_loss"])
    print(f"\n[KFOLD] Best fold: {best_fold['fold']} (val_loss={best_fold['best_val_loss']:.5f})")

    # Copy best fold weights as final model
    import shutil
    shutil.copy(best_fold["checkpoint"], os.path.join(out_dir, "fusion_model.pt"))
    joblib.dump(best_fold["scalers"], os.path.join(out_dir, "scalers.joblib"))

    # Aggregate metrics across folds (mean per parameter)
    avg_metrics = {}
    for tgt in WQ_TARGETS:
        r2s  = [f["metrics"][tgt]["fused"]["R2"]  for f in fold_results if tgt in f["metrics"]]
        maes = [f["metrics"][tgt]["fused"]["MAE"] for f in fold_results if tgt in f["metrics"]]
        if r2s:
            avg_metrics[tgt] = {
                "fused": {"R2": round(float(np.mean(r2s)), 4),
                          "MAE": round(float(np.mean(maes)), 4),
                          "R2_std": round(float(np.std(r2s)), 4),
                          "n_folds": len(r2s)},
            }

    return avg_metrics, best_fold["attention"], fold_results


# ── Training Loop ─────────────────────────────────────────────────────────────
def train(model, train_loader, val_loader, epochs, out_dir, checkpoint_path=None):
    if checkpoint_path is None:
        checkpoint_path = os.path.join(out_dir, "fusion_model.pt")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-6
    )
    best_val_loss = float("inf")
    patience_ctr  = 0
    history       = {"train_loss": [], "val_loss": [], "lr": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for X_t, X_s, X_c, y, mask in train_loader:
            X_t, X_s, X_c, y, mask = [t.to(DEVICE) for t in [X_t, X_s, X_c, y, mask]]
            X_t, X_s = augment_batch(X_t, X_s, noise_std=0.02)
            optimizer.zero_grad()
            pred_f, pred_t, pred_s, _ = model(X_t, X_s, X_c)
            loss = (masked_mse(pred_f, y, mask)
                    + 0.3 * masked_mse(pred_t, y, mask)
                    + 0.3 * masked_mse(pred_s, y, mask))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_t, X_s, X_c, y, mask in val_loader:
                X_t, X_s, X_c, y, mask = [t.to(DEVICE) for t in [X_t, X_s, X_c, y, mask]]
                pred_f, _, _, _ = model(X_t, X_s, X_c)
                val_loss += masked_mse(pred_f, y, mask).item()

        t_l = train_loss / len(train_loader)
        v_l = val_loss   / max(1, len(val_loader))
        lr  = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(t_l)
        history["val_loss"].append(v_l)
        history["lr"].append(lr)
        scheduler.step(epoch)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d}  train={t_l:.5f}  val={v_l:.5f}  lr={lr:.2e}")

        if v_l < best_val_loss:
            best_val_loss = v_l
            patience_ctr  = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"  Early stopping at epoch {epoch} (patience={PATIENCE})")
                break

    return history, best_val_loss


def plot_loss(history, out_dir, suffix=""):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(history["train_loss"], label="Train loss", color="#3d8f84", linewidth=1.5)
    axes[0].plot(history["val_loss"],   label="Val loss",   color="#b84545", linewidth=1.5)
    axes[0].set_ylabel("Masked MSE Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_title(f"Danube Two-Stream Fusion — Training{suffix} (CEEMDAN-CNN-BiLSTM-MHSA + GA-RF)")
    if history.get("lr"):
        axes[1].semilogy(history["lr"], color="#c4893a", linewidth=1.2)
        axes[1].set_ylabel("Learning Rate"); axes[1].grid(alpha=0.3)
        axes[1].set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"training_loss{suffix}.png"), dpi=120)
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train Danube two-stream fusion model")
    parser.add_argument("--epochs",     type=int,  default=300)
    parser.add_argument("--augmented",  action="store_true", help="Use CTGAN augmented data")
    parser.add_argument("--station",    type=str,  default=None, help="Train on single station")
    parser.add_argument("--folds",      type=int,  default=5,   help="K-fold cross-validation folds")
    args = parser.parse_args()

    set_seed()

    stations = [args.station] if args.station else ALL_STATIONS
    out_dir  = os.path.join(OUT_BASE, "model_c")
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)

    print(f"Device: {DEVICE}")
    print("=" * 60)
    print("  AquaWatch Danube — CEEMDAN-CNN-BiLSTM-MHSA + GA-RF Training")
    print(f"  Stations: {stations}")
    print(f"  Augmented: {args.augmented}   Epochs/fold: {args.epochs}   Folds: {args.folds}")
    print(f"  Device: {DEVICE}   Model: ~1.35M params  Batch: {BATCH_SIZE}")
    print("=" * 60)

    # 1. GA-RF spatial stream (trained once on all data)
    train_garf(stations, args.augmented, out_dir)

    # 2. Load all CEEMDAN-processed data into memory once
    print("\n[DATA] Pre-loading all station data for k-fold CV...")
    (train_ds_full, val_ds_full, test_ds_full,
     (y_test_raw, mask_test),
     scalers,
     (n_temp, n_spat, n_ctx)) = prepare_data(stations, args.augmented, args.epochs)

    # Reconstruct full numpy arrays from the datasets (for k-fold splitting)
    def ds_to_arrays(ds):
        return (ds.X_temp.numpy(), ds.X_spatial.numpy(),
                ds.X_context.numpy(), ds.y.numpy(), ds.mask.numpy())

    # Merge train+val+test back for proper k-fold
    arrs = [ds_to_arrays(d) for d in [train_ds_full, val_ds_full, test_ds_full]]
    X_temp_all = np.concatenate([a[0] for a in arrs])
    X_spat_all = np.concatenate([a[1] for a in arrs])
    X_ctx_all  = np.concatenate([a[2] for a in arrs])
    y_all      = np.concatenate([a[3] for a in arrs])
    masks_all  = np.concatenate([a[4] for a in arrs])

    # Inverse-transform y back to original scale for k-fold
    y_all_raw  = scalers["y"].inverse_transform(y_all)

    print(f"  Full dataset: {len(y_all_raw)} samples for {args.folds}-fold CV")
    n_params = sum(
        p.numel()
        for p in TwoStreamFusion(n_temp, n_spat, n_ctx, n_targets=len(WQ_TARGETS)).parameters()
        if p.requires_grad
    )
    print(f"  Model parameters per fold: {n_params:,}")
    total_epochs_est = args.folds * args.epochs
    print(f"  Max total epochs across all folds: {total_epochs_est:,}")

    # 3. K-fold cross-validation training
    avg_metrics, attn, fold_results = run_kfold(
        (X_temp_all, X_spat_all, X_ctx_all, y_all_raw, masks_all),
        n_folds=args.folds,
        epochs=args.epochs,
        out_dir=out_dir,
        scalers=scalers,
    )

    # 4. Save final results
    results = {
        "stations":       stations,
        "targets":        WQ_TARGETS,
        "augmented":      args.augmented,
        "n_folds":        args.folds,
        "epochs_per_fold":args.epochs,
        "epochs_per_fold_actual": [f["epochs"] for f in fold_results],
        "best_fold":      min(fold_results, key=lambda x: x["best_val_loss"])["fold"],
        "best_val_loss":  min(f["best_val_loss"] for f in fold_results),
        "avg_metrics":    avg_metrics,
        "attention_weights": attn,
        "date_trained":   date.today().isoformat(),
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[DONE] Saved to {out_dir}/")
    print(f"  fusion_model.pt       — best fold weights")
    print(f"  fold_N_model.pt       — per-fold weights ({args.folds} files)")
    print(f"  spatial_stream.joblib — GA-RF weights")
    print(f"  scalers.joblib        — best fold scalers")
    print(f"  results.json          — metrics summary")
    print(f"  training_loss_foldN.png — per-fold training curves")

    print(f"\n  CROSS-VALIDATED RESULTS ({args.folds}-fold average):")
    print(f"  {'Parameter':<28} {'R2 (mean)':>12} {'R2 (std)':>10} {'MAE':>10}")
    print("  " + "-" * 63)
    for tgt, m in avg_metrics.items():
        f = m["fused"]
        print(f"  {tgt:<28} {f['R2']:>+12.4f} {f['R2_std']:>10.4f} {f['MAE']:>10.4f}")


if __name__ == "__main__":
    main()

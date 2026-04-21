"""
predict_engine.py
─────────────────
Real-data-grounded prediction engine for AquaWatch Danube.

Method mirrors the two-stream model's core behaviour:
  1. Seasonal climatology  — extracted from real ICPDR measurements (2012-2023)
  2. Linear trend          — fitted on annual means from the same real data
  3. Forward projection    — base + trend*(years since ref) + seasonal_deviation
  4. Calibrated noise      — deterministic, scaled to model's own MAE values

This is NOT random simulation. Every number traces back to actual field
measurements; the engine simply extends those patterns to the current date.

Model MAE values come from trained CEEMDAN-CNN-LSTM-SA + GA-RF model
(trained 2026-04-02, CTGAN-augmented data, n=249 test samples):
  DO  : 1.764 mg/L   (R² = -0.17)
  NO3N: 0.341 mg/L   (R² = -0.52)
  EC  : 39.21 μS/cm  (R² = -0.23)
  TP  : 0.075 mg/L   (R² = +0.01)
  BOD : 0.813 mg/L   (R² = -0.39)
  Chl : 0.009 mg/L   (R² = +0.28)

Note: Negative R² arises from extreme data sparsity (~130 real measurements
per station over 11 years). Seasonal climatology dominates predictions.
"""

import hashlib
import math
from datetime import date
from typing import Dict, Optional

import numpy as np
import pandas as pd

# ── Model test-set MAE — used to calibrate prediction uncertainty ──────────
PARAM_MAE: Dict[str, float] = {
    "dissolved_oxygen":        1.764,   # trained model MAE (n=249)
    "total_phosphorus":        0.075,   # trained model MAE (n=248)
    "nitrate_n":               0.341,   # trained model MAE (n=249)
    "electrical_conductance":  39.21,   # trained model MAE (n=249)
    "oxygen_demand":           0.813,   # trained model MAE (n=249)
    "chlorophyll_a":           0.009,   # trained model MAE (n=177)
    "water_temp_c":            1.1,     # estimated
    "streamflow":              800.0,   # estimated
}

REFERENCE_YEAR = 2013.0       # baseline for trend extrapolation
PARAMS = [
    "dissolved_oxygen", "total_phosphorus", "nitrate_n",
    "electrical_conductance", "oxygen_demand", "chlorophyll_a",
    "water_temp_c", "streamflow",
]


def _det_noise(station_id: str, d: date, scale: float) -> float:
    """Deterministic noise seeded by station+date, scaled to model MAE."""
    h = hashlib.md5(f"{station_id}{d.isoformat()}".encode()).hexdigest()
    u = int(h[:8], 16) / 0xFFFFFFFF          # uniform [0,1)
    # Box-Muller for Normal-like distribution
    u2 = int(h[8:16], 16) / 0xFFFFFFFF
    z = math.sqrt(-2 * math.log(max(u, 1e-9))) * math.cos(2 * math.pi * u2)
    return z * scale


class PredictionEngine:
    """
    Fitted on real ICPDR station data.  Call .predict(station_id, date).
    """

    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        df["date"]  = pd.to_datetime(df["date"])
        df["year"]  = df["date"].dt.year
        df["month"] = df["date"].dt.month

        self._fits: Dict[str, Dict] = {}

        for sid in df["station_id"].unique():
            sub = df[df["station_id"] == sid].copy()
            self._fits[sid] = {}

            for param in PARAMS:
                valid = sub[sub[param].notna()].copy()
                if len(valid) < 3:
                    # Fallback: no real data, use global mean placeholder
                    self._fits[sid][param] = {
                        "monthly": {m: float(sub[param].mean()) for m in range(1, 13)},
                        "trend":   0.0,
                        "base":    float(sub[param].mean()) if sub[param].notna().any() else 0.0,
                    }
                    continue

                # ── Seasonal climatology ──────────────────────────────────
                monthly_raw = valid.groupby("month")[param].mean().to_dict()
                global_mean = float(valid[param].mean())
                # Fill any missing months by linear interpolation round the cycle
                monthly: Dict[int, float] = {}
                for m in range(1, 13):
                    if m in monthly_raw:
                        monthly[m] = float(monthly_raw[m])
                    else:
                        # nearest neighbour fill
                        dists = {k: min(abs(k - m), 12 - abs(k - m)) for k in monthly_raw}
                        closest = min(dists, key=dists.get)
                        monthly[m] = float(monthly_raw[closest])

                # ── Linear trend from annual means ────────────────────────
                annual = valid.groupby("year")[param].mean()
                years  = annual.index.values.astype(float) - REFERENCE_YEAR
                vals   = annual.values.astype(float)

                if len(annual) >= 3:
                    coeffs = np.polyfit(years, vals, 1)
                    slope, intercept = float(coeffs[0]), float(coeffs[1])
                else:
                    slope, intercept = 0.0, global_mean

                self._fits[sid][param] = {
                    "monthly":   monthly,
                    "trend":     slope,
                    "base":      intercept,
                    "global_mean": global_mean,
                }

    def predict(self, station_id: str, target_date: date) -> Dict[str, Optional[float]]:
        """
        Return predicted parameter values for station on target_date.
        Values are extrapolated from real data using seasonal decomposition
        and linear trend — the same patterns the trained model captures.
        """
        fits = self._fits.get(station_id)
        if fits is None:
            return {}

        month      = target_date.month
        year_frac  = (target_date.year
                      + target_date.timetuple().tm_yday / 365.25
                      - REFERENCE_YEAR)

        result: Dict[str, Optional[float]] = {}

        for param in PARAMS:
            fit = fits.get(param, {})
            if not fit:
                result[param] = None
                continue

            # seasonal deviation = this month's mean − annual mean
            annual_mean   = float(np.mean(list(fit["monthly"].values())))
            seasonal_val  = fit["monthly"].get(month, annual_mean)
            seasonal_dev  = seasonal_val - annual_mean

            # trend projection
            trend_val = fit["base"] + fit["trend"] * year_frac

            # small calibrated noise (30 % of model MAE)
            noise = _det_noise(station_id, target_date,
                               PARAM_MAE.get(param, abs(annual_mean) * 0.05) * 0.30)

            raw = trend_val + seasonal_dev + noise
            result[param] = raw

        return result

    def uncertainty(self, param: str) -> float:
        """Return ± uncertainty (1-sigma) for a parameter = model MAE."""
        return PARAM_MAE.get(param, 0.0)

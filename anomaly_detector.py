"""
anomaly_detector.py
────────────────────
Detects pollution anomalies in the Danube River time-series data using:
1. Isolation Forest   — statistical outliers in multi-parameter space
2. Z-score threshold  — per-parameter deviation from rolling baseline
3. Rule-based alerts  — parameter crosses absolute WHO/EU WFD thresholds

Usage:
    python anomaly_detector.py
    python anomaly_detector.py --output-dir anomaly_reports/danube_ctgan_run
    python anomaly_detector.py --station SRB00003 --window 30
"""

import os, sys, json, warnings, argparse
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import date

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
PROC_DIR  = os.path.join(BASE_DIR, "data", "danube_processed")
DASH_DATA = os.path.join(BASE_DIR, "dashboard", "data")

STATIONS = {
    "SRB00001": "Bezdan",
    "SRB00040": "Bogojevo",
    "SRB00002": "Novi Sad",
    "SRB00041": "Stari Slankamen",
    "SRB00003": "Zemun",
    "SRB00005": "Banatska Palanka",
    "SRB00006": "Tekija",
}

WQ_PARAMS = ["dissolved_oxygen","total_phosphorus","nitrate_n",
             "electrical_conductance","oxygen_demand","chlorophyll_a"]

# EU Water Framework Directive / WHO thresholds
# (breach = anomaly flag)
THRESHOLDS = {
    "dissolved_oxygen":       {"min": 6.0,  "max": None,  "unit": "mg/L",    "note": "EU WFD <6 = poor ecological status"},
    "total_phosphorus":       {"min": None, "max": 0.25,  "unit": "mg/L",    "note": "EU WFD >0.25 = high risk eutrophication"},
    "nitrate_n":              {"min": None, "max": 5.0,   "unit": "mg/L",    "note": "WHO drinking water standard 10 mg/L NO3"},
    "electrical_conductance": {"min": None, "max": 700.0, "unit": "uS/cm",   "note": "Indicative of salinization or industrial discharge"},
    "oxygen_demand":          {"min": None, "max": 5.0,   "unit": "mg/L",    "note": "EU WFD >5 = moderate BOD load"},
    "chlorophyll_a":          {"min": None, "max": 0.05,  "unit": "mg/L",    "note": "Algal bloom indicator"},
}


def load_station_data(station_id: str) -> pd.DataFrame:
    """Load preprocessed data, falling back to ICPDR archive if needed."""
    proc = os.path.join(PROC_DIR, f"{station_id}_daily.csv")
    if os.path.exists(proc):
        df = pd.read_csv(proc, parse_dates=["date"])
    else:
        raw = pd.read_csv(os.path.join(DASH_DATA, "all_stations_daily.csv"), parse_dates=["date"])
        df  = raw[raw["station_id"] == station_id].copy()
    return df.sort_values("date").reset_index(drop=True)


def detect_zscore(df: pd.DataFrame, window: int = 90, z_thresh: float = 3.0) -> pd.DataFrame:
    """Flag dates where a parameter is >z_thresh std devs from rolling mean."""
    flags = []
    for param in WQ_PARAMS:
        if param not in df.columns:
            continue
        series = df.set_index("date")[param].dropna()
        if len(series) < 5:
            continue
        roll_mean = series.rolling(window=window, min_periods=5, center=True).mean()
        roll_std  = series.rolling(window=window, min_periods=5, center=True).std()
        z = (series - roll_mean) / (roll_std + 1e-10)
        anomaly_dates = z[z.abs() > z_thresh].index
        for d in anomaly_dates:
            flags.append({
                "date": d, "param": param, "value": round(series[d], 4),
                "z_score": round(float(z[d]), 2),
                "method": "z_score",
                "severity": "HIGH" if abs(z[d]) > 4.5 else "MEDIUM",
            })
    return pd.DataFrame(flags)


def detect_isolation_forest(df: pd.DataFrame) -> pd.DataFrame:
    """Use Isolation Forest to find multivariate outliers."""
    from sklearn.ensemble import IsolationForest
    avail = [p for p in WQ_PARAMS if p in df.columns and df[p].notna().sum() > 10]
    if len(avail) < 2:
        return pd.DataFrame()

    sub = df[["date"] + avail].dropna(subset=avail)
    if len(sub) < 10:
        return pd.DataFrame()

    clf = IsolationForest(contamination=0.08, random_state=42, n_estimators=200)
    labels = clf.fit_predict(sub[avail].values)
    anomalies = sub[labels == -1].copy()
    anomalies["method"]   = "isolation_forest"
    anomalies["severity"] = "MEDIUM"

    rows = []
    for _, row in anomalies.iterrows():
        for p in avail:
            rows.append({
                "date": row["date"], "param": p, "value": round(row[p], 4),
                "z_score": None, "method": "isolation_forest", "severity": "MEDIUM",
            })
    return pd.DataFrame(rows)


def detect_threshold(df: pd.DataFrame) -> pd.DataFrame:
    """Flag absolute EU WFD / WHO threshold breaches."""
    flags = []
    for param, thr in THRESHOLDS.items():
        if param not in df.columns:
            continue
        sub = df[["date", param]].dropna(subset=[param])
        for _, row in sub.iterrows():
            v = row[param]
            breached = False
            if thr["min"] is not None and v < thr["min"]:
                breached = True
            if thr["max"] is not None and v > thr["max"]:
                breached = True
            if breached:
                flags.append({
                    "date": row["date"], "param": param, "value": round(v, 4),
                    "z_score": None, "method": "threshold",
                    "severity": "CRITICAL" if (
                        (thr["min"] and v < thr["min"] * 0.7) or
                        (thr["max"] and v > thr["max"] * 1.5)
                    ) else "HIGH",
                    "note": thr["note"],
                })
    return pd.DataFrame(flags)


def plot_anomalies(df: pd.DataFrame, anomalies: pd.DataFrame,
                   station_id: str, station_name: str, out_dir: str):
    params = [p for p in WQ_PARAMS if p in df.columns and df[p].notna().sum() > 3]
    if not params:
        return

    fig, axes = plt.subplots(len(params), 1, figsize=(14, 2.5 * len(params)), sharex=True)
    if len(params) == 1:
        axes = [axes]

    colors = {"z_score":"#c4893a","isolation_forest":"#9a7ac0","threshold":"#b84545"}

    for ax, param in zip(axes, params):
        series = df.set_index("date")[param].dropna()
        ax.plot(series.index, series.values, color="#3d8f84", linewidth=1, alpha=0.8, label=param)

        if THRESHOLDS.get(param, {}).get("max"):
            ax.axhline(THRESHOLDS[param]["max"], color="#b84545", linestyle="--", alpha=0.5, linewidth=0.8)
        if THRESHOLDS.get(param, {}).get("min"):
            ax.axhline(THRESHOLDS[param]["min"], color="#b84545", linestyle="--", alpha=0.5, linewidth=0.8)

        for method, color in colors.items():
            sub = anomalies[(anomalies["param"]==param) & (anomalies["method"]==method)]
            if sub.empty: continue
            for _, row in sub.iterrows():
                ax.axvline(row["date"], color=color, alpha=0.4, linewidth=0.8)

        ax.set_ylabel(param.replace("_"," ").title()[:16], fontsize=8)
        ax.grid(alpha=0.2)

    axes[0].set_title(f"{station_name} ({station_id}) — Anomaly Detection", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{station_id}_anomalies.png"), dpi=120)
    plt.close()
    print(f"    Plot saved: {station_id}_anomalies.png")


def run_station(station_id: str, station_name: str, window: int, out_dir: str) -> dict:
    print(f"\n  {station_name} ({station_id})")
    df = load_station_data(station_id)

    if df.empty:
        print(f"    No data — skipping")
        return {}

    a1 = detect_zscore(df, window)
    a2 = detect_isolation_forest(df)
    a3 = detect_threshold(df)

    all_anomalies = pd.concat([a1, a2, a3], ignore_index=True)

    if "date" in all_anomalies.columns:
        all_anomalies["date"] = pd.to_datetime(all_anomalies["date"])
        all_anomalies = all_anomalies.sort_values("date").reset_index(drop=True)

    n_total    = len(all_anomalies)
    n_critical = len(all_anomalies[all_anomalies["severity"] == "CRITICAL"]) if n_total else 0
    n_high     = len(all_anomalies[all_anomalies["severity"] == "HIGH"])     if n_total else 0

    print(f"    Z-score anomalies:         {len(a1)}")
    print(f"    Isolation Forest outliers: {len(a2)}")
    print(f"    Threshold breaches:        {len(a3)}")
    print(f"    TOTAL: {n_total} flags  ({n_critical} CRITICAL, {n_high} HIGH)")

    # Save CSV
    if not all_anomalies.empty:
        csv_path = os.path.join(out_dir, f"{station_id}_anomalies.csv")
        all_anomalies.to_csv(csv_path, index=False)
        plot_anomalies(df, all_anomalies, station_id, station_name, out_dir)

    # Top anomaly events
    top = all_anomalies[all_anomalies["severity"].isin(["CRITICAL","HIGH"])].head(5)
    if not top.empty:
        print("    Top anomaly events:")
        for _, row in top.iterrows():
            print(f"      {str(row['date'])[:10]}  {row['param']:<28}  {row['severity']}  val={row['value']}")

    return {
        "station": station_name,
        "total_anomalies": n_total,
        "critical": n_critical,
        "high": n_high,
        "by_method": {
            "z_score": len(a1),
            "isolation_forest": len(a2),
            "threshold": len(a3),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Danube anomaly detection")
    parser.add_argument("--output-dir", type=str, default="anomaly_reports/danube_ctgan_run")
    parser.add_argument("--station",    type=str, default=None)
    parser.add_argument("--window",     type=int, default=90, help="Rolling window for z-score (days)")
    args = parser.parse_args()

    out_dir = os.path.join(BASE_DIR, args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("  AquaWatch Danube — Anomaly Detection")
    print(f"  Output: {out_dir}")
    print(f"  Run date: {date.today()}")
    print("=" * 60)

    stations = {args.station: STATIONS[args.station]} if args.station else STATIONS
    all_results = {}

    for sid, sname in stations.items():
        result = run_station(sid, sname, args.window, out_dir)
        all_results[sid] = result

    # Summary report
    summary = {
        "run_date":   date.today().isoformat(),
        "window_days": args.window,
        "stations":   all_results,
    }
    with open(os.path.join(out_dir, "anomaly_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Print summary table
    print("\n  ANOMALY SUMMARY")
    print(f"  {'Station':<22} {'Total':>7} {'Critical':>9} {'High':>6}")
    print("  " + "-" * 47)
    for sid, r in all_results.items():
        if not r: continue
        print(f"  {r['station']:<22} {r['total_anomalies']:>7} {r['critical']:>9} {r['high']:>6}")

    print(f"\n[DONE] Reports saved to {out_dir}/")
    print("[OK] Anomaly detection complete.")


if __name__ == "__main__":
    main()

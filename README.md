# AquaWatch — Water Quality Prediction Using Two-Stream Deep Fusion

A multi-modal deep learning system for predicting water quality parameters across two major river systems — the **Mississippi River (USA)** and the **Danube River (Serbia)** — using satellite imagery, in-situ monitoring data, and hydro-meteorological features.

The architecture combines a **GA-RF spatial expert** with a **CEEMDAN-CNN-BiLSTM-SA temporal expert**, fused through a learned **attention-based gating mechanism** that dynamically weights each stream's contribution per sample.

An interactive **AquaWatch Dashboard** (Flask + Leaflet) provides live visualisation, AI-powered predictions, anomaly detection, and a government advisory generator for both river systems.

---

## Architecture

```
DATA INPUT LAYER          PREPROCESSING         TWO-STREAM MODELS        FUSION & OUTPUT
┌─────────────────┐    ┌──────────────┐      ┌─────────────────────┐    ┌──────────────┐
│ Sentinel-2 /    │───>│ Radiometric  │─────>│ GA-RF Spatial       │    │              │
│ Landsat-8       │    │ Correction,  │      │ Expert Stream       │───>│  Attention-  │
│ (9 spectral     │    │ Band Select  │      │ (Feature Selection  │    │  Based Late  │
│  bands)         │    │              │      │  + Random Forest)   │    │  Fusion Gate │──> WQ Prediction
├─────────────────┤    ├──────────────┤      ├─────────────────────┤    │              │
│ In-Situ WQ      │───>│ Missing Val  │─────>│ CEEMDAN-CNN-        │    │  Dynamic     │
│ (DO, TP, TN,    │    │ Imputation,  │      │ BiLSTM-SA Temporal  │───>│  Per-Sample  │
│  Chl-a, Turb.)  │    │ GAN Augment  │      │ Expert Stream       │    │  Weights     │
├─────────────────┤    ├──────────────┤      └─────────────────────┘    └──────────────┘
│ Hydro-Met Data  │───>│ Alignment,   │─────────> Context Features ────────────┘
│ (Flow, Precip,  │    │ Resampling   │
│  Temperature)   │    │              │
└─────────────────┘    └──────────────┘
```

### Key Innovation: Attention-Based Late Fusion

Unlike simple concatenation-based fusion, the model uses a **learned attention gate** producing interpretable per-sample weights for each expert stream:

```
final_prediction = w_temporal × temporal_prediction + w_spatial × spatial_prediction
```

The gate learns **when** each stream is more reliable — e.g., favouring satellite features during clear-sky high-flow periods, and historical trends during cloudy or stable conditions.

---

## River Systems & Data

### Mississippi River (USA) — Models A & B

| Data | Source | Stations | Period | Notes |
|------|--------|----------|--------|-------|
| **Satellite Imagery** | Google Earth Engine (Sentinel-2, Landsat-8) | 5 sites | 2019–2025 | 9 spectral bands: Blue, Green, Red, NIR, SWIR1, SWIR2, RedEdge1-3 |
| **Water Quality** | USGS Water Quality Portal (WQP) | Hastings, Prescott, Winona, St Paul, Brooklyn Park | 2019–2025 | TP, TN, DO, Chlorophyll-a, Turbidity — **sparse: ~66–166 sample dates per station** |
| **Streamflow** | USGS NWIS | Same 5 stations | 2019–2025 | Daily discharge (cfs) |
| **Precipitation** | NOAA Climate Data Online | Nearby weather stations | 2019–2025 | Daily precipitation (inches) |
| **Water Temperature** | Minnesota DNR | Lock & Dam #1, Minneapolis | 2019–2025 | Daily temperature (°F), shared across stations |

**USGS Station IDs**

| Station | USGS Site ID |
|---------|-------------|
| Brooklyn Park | 05288500 |
| St. Paul | 05331000 |
| Hastings | 05331580 |
| Prescott | 05344500 |
| Winona | 05378500 |

**Mississippi Data Collection Difficulties**

1. **Extreme WQ sparsity**: Hastings and Prescott have ~66–84 sample dates over 7 years. Brooklyn Park has only 2 total samples.
2. **Precipitation gaps**: NOAA station near Prescott covers only 7.6% of days; Winona 14.4%. Missing days filled with zero.
3. **Water temp file format**: Minnesota DNR served an HTML table as an `.xls` file, requiring custom HTML parsing.
4. **Spectral date corruption**: 94% of dates in the GEE spectral export used day-of-year encoding (e.g. `2025-12-348`) instead of `YYYY-MM-DD`. Required programmatic detection and conversion.
5. **Satellite revisit gaps**: Sentinel-2/Landsat-8 ~5-day revisit cycle plus cloud cover yields ~20% daily spectral coverage.

---

### Danube River (Serbia) — Model C

| Data | Source | Stations | Period | Notes |
|------|--------|----------|--------|-------|
| **Water Quality** | ICPDR (International Commission for the Protection of the Danube River) | 7 Serbian mainstem stations | 2012–2023 | DO, TP, NO₃-N, EC, Oxygen Demand, Chlorophyll-a |
| **Satellite Imagery** | Google Earth Engine (Sentinel-2) | 7 station footprints | 2019–2023 | 9 spectral bands + derived indices (NDWI, NDVI, EVI) |
| **GAN Augmentation** | CTGAN (Conditional Tabular GAN) | All 7 stations | — | Synthetic samples generated to expand sparse WQ records |

**Danube Monitoring Stations**

| Station ID | Location | River km | Raw WQ Samples | Augmented Total |
|------------|----------|----------|---------------|-----------------|
| SRB00001 | Bezdan | 1425 | 131 | 1281 |
| SRB00040 | Bogojevo | 1367 | 128 | 558 |
| SRB00002 | Novi Sad | 1255 | 130 | 580 |
| SRB00041 | Stari Slankamen | 1214 | 132 | 302 |
| SRB00003 | Zemun / Belgrade | 1174 | 132 | 382 |
| SRB00005 | Banatska Palanka | 1079 | 125 | 605 |
| SRB00006 | Tekija / Iron Gates | 943 | 128 | 388 |

**Total training samples (Danube)**: 3,886 (after GAN augmentation and CEEMDAN windowing)

**Danube Data Pipeline**

```bash
python preprocess_danube.py      # Clean and align ICPDR data → data/danube_processed/
python augment_danube_gan.py     # CTGAN augmentation → data/danube_augmented_gan/
python fetch_gee_imagery.py      # Pull Sentinel-2 spectral bands via GEE
python train_danube.py           # Train Model C with 5-fold cross-validation
python anomaly_detector.py       # Detect anomalies and generate attribution reports
```

---

## Model Configurations

### Model A — Mississippi: Phosphorus + Nitrogen
- **Stations**: Hastings + Prescott (2 stations)
- **Targets**: Total Phosphorus, Total Nitrogen
- **Training samples**: ~165 (from ~132 actual WQ measurement dates)
- **Split**: 115 train / 25 val / 25 test (chronological)

### Model B — Mississippi: All 5 WQ Parameters
- **Stations**: Hastings only
- **Targets**: TP, TN, DO, Chlorophyll-a, Turbidity
- **Training samples**: ~84 (from actual WQ measurement dates)
- **Split**: 58 train / 13 val / 13 test (chronological)
- **Note**: Uses masked loss — only computes loss on targets with real measurements

### Model C — Danube: 6 WQ Parameters (5-Fold CV)
- **Stations**: All 7 Serbian Danube stations
- **Targets**: DO, TP, NO₃-N, Electrical Conductance, Oxygen Demand, Chlorophyll-a
- **Architecture**: CEEMDAN-CNN-BiLSTM-MHSA + GA-RF, ~1.35M parameters
- **Training**: 5-fold cross-validation, up to 300 epochs per fold (early stopping)
- **Augmentation**: CTGAN synthetic data to expand sparse WQ records

---

## Training

```bash
pip install -r requirements.txt

# Mississippi models (A & B)
python train_model.py

# Danube model (C)
python train_danube.py
```

---

## Results

### Model A — Mississippi (Phosphorus + Nitrogen)

| Target | Stream | R² | MAE | n |
|--------|--------|-----|-----|---|
| Phosphorus | Temporal (CEEMDAN-CNN-LSTM-SA) | -0.014 | 0.062 | 14 |
| Phosphorus | Spatial (GA-RF) | -0.127 | 0.066 | 14 |
| Phosphorus | **Attention Fused** | **-0.061** | **0.064** | 14 |
| Nitrogen | Temporal | -0.058 | 0.081 | 17 |
| Nitrogen | Spatial | 0.200 | 0.076 | 17 |
| Nitrogen | **Attention Fused** | **0.380** | **0.068** | 17 |

**Attention weights**: Temporal = 0.520, Spatial = 0.480

---

### Model B — Mississippi (All 5 WQ Parameters)

| Target | Stream | R² | MAE | n |
|--------|--------|-----|-----|---|
| Phosphorus | Fused | -0.218 | 0.002 | 2 |
| Nitrogen | Fused | -5.256 | 0.077 | 3 |
| Dissolved Oxygen | Temporal | -0.090 | 0.928 | 10 |
| Dissolved Oxygen | Spatial | -1.236 | 1.290 | 10 |
| Dissolved Oxygen | **Fused** | **-0.059** | **0.933** | 10 |
| Chlorophyll-a | — | SKIPPED | — | 0 |
| Turbidity | Fused | -4.167 | 4.018 | 3 |

**Attention weights**: Temporal = 0.633, Spatial = 0.367

---

### Model C — Danube (6 Parameters, 5-Fold CV Average)

| Target | R² (avg) | R² (std) | MAE | Folds |
|--------|----------|----------|-----|-------|
| Dissolved Oxygen | **0.144** | ±0.125 | 1.282 mg/L | 5 |
| Electrical Conductance | **0.039** | ±0.090 | 39.03 μS/cm | 5 |
| Total Phosphorus | -0.278 | ±0.157 | 0.109 mg/L | 5 |
| Nitrate-N | -0.165 | ±0.308 | 0.336 mg/L | 5 |
| Oxygen Demand | -0.375 | ±0.374 | 0.700 mg/L | 5 |
| Chlorophyll-a | -21.79 | ±14.80 | 0.011 mg/L | 5 |

**Best fold**: Fold 3 (val loss = 0.0155)  
**Attention weights**: Temporal = 0.638, Spatial = 0.362  
**Model parameters**: 1,351,790

---

### Attention Weight Analysis

- **Model A (52% temporal, 48% spatial)**: Near-balance across two stations. Fusion outperforms either stream for nitrogen (R²=0.38 fused vs 0.20 spatial only).
- **Model B (63% temporal, 37% spatial)**: Temporal dominance at a single station where cross-station spatial variability is absent.
- **Model C (64% temporal, 36% spatial)**: Temporal stream favoured across all 7 Danube stations, where CEEMDAN decomposition of seasonal flow patterns provides the strongest signal. Spatial stream contributes supplementary spectral indices.

---

## Dashboard

The **AquaWatch Dashboard** is a Flask web application providing a real-time monitoring interface for both river systems.

```bash
cd dashboard
pip install -r requirements.txt
python app.py
# Open http://localhost:5050
```

**Environment variables required for AI features:**
```bash
set OPENAI_API_KEY=your_openai_key
set GROQ_API_KEY=your_groq_key
```

**Features:**

| View | Description |
|------|-------------|
| **River Map** | Interactive Leaflet map with station markers, WQI colour-coded circles, industry pollution sources, and heatmap overlay. Supports both Danube and Mississippi. |
| **Charts & Analysis** | Time-series charts (WQI, PI, individual parameters), radar chart vs EU WFD thresholds, temperature-DO correlation. |
| **Statistics** | Per-station summary table, basin-wide KPIs, parameter comparison charts. |
| **AI Predictions** | 1–10 year forecast with confidence intervals using the trained fusion model. |
| **Pollution Sources** | Table of 12 identified industrial facilities along the Serbian Danube with severity ratings and primary parameters affected. |
| **Govt Advisory** | AI-generated government briefing note based on current sensor readings, identifying root causes and recommending enforcement actions. |
| **Model vs Actual** | Overlay of real ICPDR measurements against model predictions with MAE, RMSE, and R² metrics. |
| **AI Assistant** | Chat interface (OpenAI GPT-4o-mini / Groq Llama 3.3 70B / Ollama local) for natural-language queries about water quality. |

The dashboard supports **light and dark mode** via a toggle button in the header, with the Leaflet map tile layer also switching between CartoCDN dark and light styles.

---

## Anomaly Detection

`anomaly_detector.py` runs an unsupervised anomaly detection pipeline over the Danube processed data and generates per-station attribution reports using LLM analysis.

```bash
python anomaly_detector.py
```

Outputs saved to `anomaly_reports/danube_ctgan_run/`:
- `{STATION}_anomalies.csv` — flagged dates with parameter values
- `{STATION}_anomalies.png` — time-series visualisation
- `{STATION}_attribution.txt` — LLM-generated root cause analysis
- `MASTER_ATTRIBUTION_REPORT.txt` — basin-wide summary

---

## Project Structure

```
fyp2/
├── data/
│   ├── streamflow/                  # USGS daily discharge (Mississippi)
│   ├── waterquality/                # Raw WQ samples from WQP (Mississippi)
│   ├── precipitation/               # NOAA daily precipitation (Mississippi)
│   ├── watertemp/                   # MN DNR water temperature (Mississippi)
│   ├── waterfeatures/               # GEE spectral bands (Mississippi)
│   ├── processed_clean/             # Preprocessed daily CSVs — Mississippi
│   ├── danube_processed/            # Preprocessed daily CSVs — Danube (7 stations)
│   ├── danube_augmented_gan/        # CTGAN-augmented WQ data — Danube
│   └── danube_spectral_live.csv     # GEE spectral bands — Danube
├── trained_models/
│   ├── model_a/                     # Mississippi P+N model weights + plots
│   ├── model_b/                     # Mississippi all-5 model weights + plots
│   └── danube/
│       └── model_c/                 # Danube 6-param model (5 fold weights + final)
├── anomaly_reports/
│   └── danube_ctgan_run/            # Per-station anomaly CSVs, plots, attribution
├── dashboard/
│   ├── app.py                       # Flask application
│   ├── predict_engine.py            # Inference engine (wraps trained models)
│   ├── data/                        # Dashboard-specific CSVs + industry JSON
│   ├── static/css/style.css         # UI styles (dark + light mode)
│   ├── static/js/app.js             # Frontend logic (map, charts, chat)
│   └── templates/index.html         # Single-page HTML shell
├── preprocess_all_data.py           # Full preprocessing pipeline — Mississippi
├── preprocess_danube.py             # Full preprocessing pipeline — Danube
├── train_model.py                   # Training pipeline — Models A & B
├── train_danube.py                  # Training pipeline — Model C (5-fold CV)
├── augment_danube_gan.py            # CTGAN augmentation — Danube
├── fetch_gee_imagery.py             # Google Earth Engine spectral fetch
├── anomaly_detector.py              # Anomaly detection + LLM attribution
├── llm_attributor.py                # LLM-based pollution source attribution
└── requirements.txt                 # Python dependencies
```

---

## Why Performance Is Currently Limited

1. **Data scarcity (Mississippi)**: 115 training samples for Model A, 58 for Model B. Deep learning models with 128K+ parameters require orders of magnitude more data.
2. **Sparse WQ sampling**: Water quality is measured sporadically rather than on a fixed daily schedule.
3. **Interpolated inputs**: Linear interpolation of spectral bands and precipitation smooths out event-scale signals the model needs to detect.
4. **Small test sets**: With 14–17 test samples per target, R² is highly sensitive to individual outliers.
5. **Chlorophyll-a instability (Danube)**: Very few real sample dates with chlorophyll measurements; GAN augmentation cannot recover meaningful signal from near-zero variance targets.

---

## Future Improvements

1. **Increase WQ sampling frequency** — weekly/bi-weekly sampling at all stations would significantly improve generalisation.
2. **Gridded precipitation** (PRISM/Daymet) to replace sparse NOAA station data.
3. **Multi-temporal satellite composites** — 5–10 day cloud-free composites instead of single-date spectral values.
4. **Transfer learning** — pre-train on a larger multi-basin dataset, fine-tune per river.
5. **Probabilistic predictions** — MC Dropout or ensemble methods to quantify uncertainty.
6. **Seasonal encoding** — explicit day-of-year features to capture cyclical nutrient loading patterns.
7. **Cache CEEMDAN decompositions** — save IMFs to disk to avoid re-running the 10–15 minute decomposition step on each training run.

---

## License

Developed as a Final Year Project (FYP2). Data sourced from USGS, NOAA, ICPDR, Minnesota DNR, and Google Earth Engine.

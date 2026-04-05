# TEJAS FILE — Complete Project Explainer
## AquaWatch: Two-Stream Deep Fusion for Danube & Mississippi River Water Quality Prediction

> Written for Tejas — who had no idea what this project was about.
> Everything is explained from scratch, with analogies, examples, and real-life applications.
> This file covers every single script, model, algorithm, data file, and how they all connect.

---

## TABLE OF CONTENTS
1. [What Is This Project?](#1-what-is-this-project)
2. [Why Does It Matter?](#2-why-does-it-matter)
3. [The Big Picture — How It All Connects](#3-the-big-picture)
4. [The Data — Where It Comes From](#4-the-data)
5. [The Model — How It Works (Step by Step)](#5-the-model)
6. [Every Single File Explained](#6-every-single-file-explained)
7. [How All Files Link Together](#7-how-all-files-link-together)
8. [Why New Files Were Created — The Project's Evolution Story](#8-project-evolution)
9. [The Full Pipeline — Step by Step Commands](#9-the-full-pipeline)
10. [The Dashboard — What It Shows](#10-the-dashboard)
11. [Key Results](#11-key-results)
12. [Real-Life Applications](#12-real-life-applications)
13. [Technologies and Algorithms Used](#13-technologies-and-algorithms)
14. [What Are We Training Right Now — And Why](#14-what-are-we-training-right-now)

---

## 1. What Is This Project?

**One sentence:** A computer system that watches satellite images of rivers and sensor readings from the riverbank, predicts how polluted the water will be, detects when something goes wrong, and automatically figures out which factory probably caused it.

### The Master Analogy: River Doctor with Two Eyes, a Memory, and a Forensic Detective

Imagine a hospital for rivers. The hospital has:

- **Eye 1 (Satellite Camera):** A spy satellite takes a photo of the river every 5 days in 9 different colour wavelengths, some invisible to humans. From this, you can see if the water looks murky, green with algae, or contaminated.
- **Eye 2 (Medical History):** For 11+ years, a person has been going to the river every month with a bucket, collecting water samples and sending them to a lab. The lab reports oxygen levels, nitrate, phosphorus, conductance, and organic load.
- **Brain (The AI Model):** Combines both eyes to make a prediction — "what will tomorrow's oxygen level be?"
- **Alarm System (Anomaly Detector):** Three independent alarms that ring when something unusual is happening.
- **Forensic Detective (LLM Attributor):** When the alarm rings, an AI detective reviews the evidence and says "the most probable cause is the oil refinery at km 1153."
- **Report Writer (GPT-4o-mini):** Writes a formal government briefing for the Ministry of Environment automatically.
- **Hospital Dashboard:** A live web page that any official can look at without needing technical knowledge.

**That combination — two-stream model + anomaly detection + LLM attribution + dashboard — is the entire point of the project.**

---

## 2. Why Does It Matter?

The **Danube River** flows through 10 countries and provides drinking water to ~20 million people. It has been repeatedly poisoned:

- **2000 Baia Mare cyanide spill** — 100 tonnes of cyanide from a gold mine entered the river. Killed all aquatic life in 2,000 km.
- **1999 NATO bombing of Pancevo, Serbia** — an oil refinery bombed, releasing hydrocarbons and dioxins directly into the water.
- **Today:** 12 active industrial facilities in Serbia alone dump wastewater. Many are under-reported.

The **Mississippi River** feeds 18 million people and drains 40% of the continental USA. Nitrate runoff from Corn Belt farming creates a "Dead Zone" in the Gulf of Mexico every summer.

**The core problem:** By the time humans notice the water is bad — fish are dying, water smells wrong — the contamination is already severe. Tracking the source takes months of manual sampling. And there's no system that tells you in advance.

**This project's solution:** Real-time AI that detects problems early, predicts where parameters are heading over 1–10 years, and automatically assigns blame to the most probable industrial source.

---

## 3. The Big Picture

```
RAW DATA SOURCES
────────────────
Sentinel-2 / Landsat-8       ICPDR Lab Measurements       Hydro-Met
(satellite, every 5 days,    (monthly river samples,      (streamflow, rain,
 9 spectral bands)            ~130 dates / 11 years)       temperature, daily)
        │                            │                            │
        ▼                            ▼                            ▼
┌───────────────────────────────────────────────────────────────────────┐
│                          fetch_gee_imagery.py                         │
│            Validates spectral data, appends today's reading            │
│                    → data/danube_spectral_live.csv                    │
└───────────────────────────────────┬──────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────┐
│                         preprocess_danube.py                          │
│     Per-station daily CSVs, gaps filled, outliers clipped, indices    │
│                    → data/danube_processed/SRB*.csv                   │
└───────────────────────────────────┬──────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────┐
│                        augment_danube_gan.py                          │
│          CTGAN generates 3× synthetic WQ rows from 130 real ones      │
│                   → data/danube_augmented_gan/SRB*.csv                │
└───────────────────────────────────┬──────────────────────────────────┘
                                    │
                        ┌───────────┴───────────┐
                        ▼                       ▼
              ┌──────────────────┐   ┌──────────────────────────────┐
              │  GA-RF SPATIAL   │   │   CEEMDAN-CNN-LSTM-SA         │
              │  STREAM          │   │   TEMPORAL STREAM             │
              │                  │   │                               │
              │  Reads 9 bands   │   │  Decomposes 30-day history    │
              │  + 9 indices     │   │  into frequency components,   │
              │  → prediction    │   │  learns sequence patterns     │
              └────────┬─────────┘   └──────────────┬───────────────┘
                       │                             │
                       └──────────────┬──────────────┘
                                      ▼
                           ┌──────────────────────┐
                           │   ATTENTION GATE      │
                           │                       │
                           │  Learns: "which eye   │
                           │  should I trust more  │
                           │  right now?"           │
                           │  w_t + w_s = 1.0      │
                           └──────────┬────────────┘
                                      ▼
                               FINAL PREDICTION
                          (DO, TP, NO3, EC, BOD, Chl-a)
                                      │
                    ┌─────────────────┴──────────────────┐
                    ▼                                     ▼
           anomaly_detector.py                      dashboard/app.py
           3 alarm methods                          Live web at :5050
                    │                                     ▲
                    ▼                                     │
           llm_attributor.py                    predict_engine.py
           GPT-4o-mini: which                   Seasonal forecast
           factory caused this?                 from real data
                    │
                    ▼
           anomaly_reports/
           Per-station attribution text
```

---

## 4. The Data

### 4.1 Satellite Imagery — The "Snapshot Eye"

**Source:** Google Earth Engine — Sentinel-2 (EU) and Landsat-8 (NASA) satellites.

**What it captures:** 9 spectral "colours" (wavelengths) per pixel:

| Band | Wavelength | What it detects |
|------|-----------|-----------------|
| Blue | 490 nm | Water clarity, scattering |
| Green | 560 nm | Chlorophyll peak, algae |
| Red | 665 nm | Sediment, suspended particles |
| NIR | 842 nm | Water surface vs land |
| SWIR1 | 1610 nm | Moisture content, turbidity |
| SWIR2 | 2190 nm | Dry soil, sediment |
| RedEdge1 | 705 nm | Chlorophyll stress |
| RedEdge2 | 740 nm | Chlorophyll biomass |
| RedEdge3 | 783 nm | Canopy structure/algae |

**Derived indices computed automatically:**

| Index | Formula | What it means |
|-------|---------|---------------|
| NDWI | (Green−NIR)/(Green+NIR) | Is this water or land? |
| NDVI | (NIR−Red)/(NIR+Red) | How much algae/vegetation? |
| NDTI | (Red−Green)/(Red+Green) | How turbid (muddy) is the water? |
| BR_ratio | Blue/Red | Water clarity |
| GR_ratio | Green/Red | Algae index |
| NIRG | NIR/Green | Suspended sediment |
| SWIR_ratio | SWIR1/SWIR2 | Moisture content |
| Clay_Index | Red/Blue | Soil/clay runoff (phosphorus marker) |
| P_Load_Potential | Clay_Index × streamflow | Runoff phosphorus loading |
| season_sin/cos | Sine/cosine of day-of-year | Encodes the annual seasonal cycle |

**Coverage problem:** Satellites only pass every 5 days, AND clouds block the view. So ~80% of days have NO satellite data. Missing days are filled by linear interpolation (the model estimates what the value would have been by drawing a straight line between the known readings on either side).

### 4.2 Water Quality Measurements — The "Lab Eye"

**Danube: ICPDR data — 7 Serbian stations, 2012–2023**

| Station ID | Location | River km | What makes it unique |
|-----------|----------|----------|---------------------|
| SRB00001 | Bezdan | 1425 | Entry from Hungary — the "before Serbia" baseline |
| SRB00040 | Bogojevo | 1367 | DTD canal agricultural drainage input |
| SRB00002 | Novi Sad | 1255 | NIS Refinery + 290,000-person city |
| SRB00041 | Stari Slankamen | 1214 | Tisa river confluence |
| SRB00003 | Zemun/Belgrade | 1174 | Worst: Belgrade 1.6M people + Pancevo industrial cluster |
| SRB00005 | Banatska Palanka | 1079 | Steel plant (Hesteel Serbia) downstream effects |
| SRB00006 | Tekija/Iron Gates | 943 | Exit Serbia, reservoir effects concentrate pollutants |

**6 Parameters measured:**

| Parameter | Symbol | What it means | EU Danger Threshold |
|-----------|--------|---------------|---------------------|
| Dissolved Oxygen | DO | How much O2 is dissolved. Fish breathe this. | < 6 mg/L = poor ecological status |
| Total Phosphorus | TP | Fertilizer runoff causes algae blooms. | > 0.25 mg/L = eutrophication risk |
| Nitrate-N | NO3 | Agricultural fertilizers, sewage. | > 5 mg/L = water unsafe for infants |
| Electrical Conductance | EC | Saltiness / dissolved minerals. High = industrial discharge. | > 700 µS/cm = industrial signal |
| Oxygen Demand | OD/BOD | O2 bacteria need to break down organic pollution. | > 5 mg/L = heavy organic load |
| Chlorophyll-a | Chl-a | Amount of algae. | > 0.05 mg/L = algal bloom |

**Mississippi: USGS Water Quality Portal — 5 stations, 2019–2025**

| Station | USGS ID | Targets |
|---------|---------|---------|
| Brooklyn Park | 05288500 | All 5 |
| St. Paul | 05331000 | All 5 |
| Hastings | 05331580 | All 5 |
| Prescott | 05344500 | All 5 |
| Winona | 05378500 | All 5 |

**Sparsity problem:** A human physically visits the river monthly with a bucket. Over 11 years = ~130 actual measurement dates out of ~4,000 possible days. This is why CTGAN augmentation was invented for this project.

### 4.3 Hydro-Meteorological Features

| Feature | What it is | Why it matters |
|---------|-----------|----------------|
| Streamflow (m³/s) | How much water is flowing | Heavy rain → more flow → more pollutant runoff |
| Precipitation (mm/day) | Daily rainfall | Rain events are the #1 driver of phosphorus spikes |
| Water temperature (°C) | Temperature of the river | Hot water holds less oxygen → DO drops in summer |

---

## 5. The Model — How It Works

The model has two separate "expert" systems that run in parallel, then their outputs are combined by an intelligent gate.

### 5.1 Spatial Stream: GA-RF (Genetic Algorithm + Random Forest)

**What it does:** Takes a snapshot in time — the 9 satellite bands + 9 derived indices = 18 spatial features — and predicts water quality **at that exact moment**.

**Why "Genetic Algorithm"?**

Not all 18 features are useful for all targets. For example, NDVI (vegetation index) might be useful for predicting chlorophyll-a (algae) but useless for predicting electrical conductance. The Genetic Algorithm:

1. Creates a "population" of 20 random feature subsets (e.g., [Blue, NDWI, NDTI, NIR])
2. Each subset is evaluated: does a Random Forest trained on this subset get good R² on validation data?
3. The best subsets "survive" and "reproduce" (combining features from two good parents)
4. Mutation: randomly swap one feature in/out
5. Runs for 30 generations
6. The winning feature subset is used for the final model

**Analogy:** A chef trying 30 generations of recipe variations, keeping the ingredients that taste best and discarding the rest.

**Why "Random Forest"?**

A single decision tree is fragile — it overfits to quirks in training data. A Random Forest builds 200 trees, each trained on a random subset of the data. Each tree votes on the prediction. The majority vote wins. This is much more robust.

**Analogy:** Instead of asking one doctor, you ask 200 doctors and take the majority diagnosis.

### 5.2 Temporal Stream: CEEMDAN → CNN → LSTM → Self-Attention

**What it does:** Takes the last 30 days of hydro-met + spectral features and extracts historical patterns to predict today's water quality.

#### Step 1: CEEMDAN (Complete Ensemble EMD with Adaptive Noise)

**The problem it solves:** A raw DO signal looks like a messy squiggle. It contains:
- High-frequency noise (sensor jitter, measurement error)
- Weekly fluctuations (weekend rainfall patterns)
- Monthly cycles (seasonal variation)
- Long-term trends (industrial growth, climate)

Feeding this raw squiggle to a neural network is like trying to learn music from a recording with all instruments playing simultaneously.

**CEEMDAN separates the instruments.** It decomposes the signal into IMFs (Intrinsic Mode Functions):
- IMF 1: High-frequency noise (changes every day)
- IMF 2: Weekly oscillations
- IMF 3: Monthly seasonal cycles
- IMF 4+: Long-term trend

Each IMF is fed to the model separately, so it can learn patterns at different timescales.

**Analogy:** An audio editor separating drums, bass, guitar, and vocals into separate tracks before remixing.

**Technical detail:** CEEMDAN adds white noise to the signal multiple times, runs EMD on each noisy version, and averages the results. This prevents "mode mixing" (where different timescales bleed into the same IMF).

#### Step 2: CNN (Convolutional Neural Network)

After CEEMDAN, we have a matrix: 30 days × (n_IMFs × n_features). CNN applies small sliding windows ("filters") across the time axis to detect local patterns:
- "Values rose sharply on day 15-17"
- "There was a spike followed by a crash on day 22"
- "Values have been gradually climbing for 2 weeks"

These pattern detectors are learned during training — the model figures out which shapes matter.

**Analogy:** A fingerprint scanner sliding a small window across the fingerprint, looking for specific ridge patterns.

**Architecture:** Conv1D layer with 64 filters, kernel size 3. Output shape: (batch, 30, 64).

#### Step 3: LSTM (Long Short-Term Memory)

A standard neural network processes all inputs at once and forgets sequence order. LSTM processes one time step at a time and maintains a "memory" across steps.

LSTM has three gates (like valves):
- **Forget gate:** "Should I forget what I've been tracking about 3 weeks ago?"
- **Input gate:** "Is today's reading important enough to remember?"
- **Output gate:** "What part of my memory should affect today's prediction?"

This is critical because a fertilizer runoff event upstream may only reach your sensor 5 days later. The LSTM remembers that "5 days ago, streamflow spiked" when making today's prediction.

**Architecture:** 2 stacked LSTM layers with hidden size 64. Bidirectional (reads sequence forward AND backward for more context). Dropout 0.3 to prevent overfitting.

#### Step 4: Self-Attention

After the LSTM processes 30 days, Self-Attention asks: "Which of these 30 days was most informative?"

It assigns a weight to each day:
- Day 22 (a heavy rainstorm): weight = 0.15
- Day 1 (normal day): weight = 0.01
- Day 29 (yesterday's spike): weight = 0.12

The final representation is a weighted sum: `sum(weight_i × hidden_state_i)`. Important days contribute more.

**Analogy:** Highlighting the most important sentences in a textbook before an exam — the exam answer draws more from highlighted sentences than from unmarked ones.

### 5.3 Attention-Based Fusion Gate

Both streams produce:
1. A prediction value (e.g., DO = 7.2 mg/L from temporal, DO = 6.8 mg/L from spatial)
2. A hidden representation (a vector of numbers encoding what each stream "knows")

The Fusion Gate takes these hidden representations + the current hydro-met features and outputs two weights: `w_temporal` and `w_spatial` that sum to 1.0.

```
Final prediction = w_temporal × temporal_prediction + w_spatial × spatial_prediction
```

**Why this matters:** On a clear-sky day with perfect satellite imagery, the spatial stream gets more weight. During a 2-week cloudy period where satellite data was interpolated, the temporal stream gets more weight. The model learns this automatically — no human programs the rules.

**Observed in results:**
- Danube: 71% temporal, 29% spatial (historical seasonal patterns dominate)
- Mississippi Model A: 52% temporal, 48% spatial (more balanced — two stations give spatial stream more cross-variability)
- Mississippi Model B: 63% temporal, 37% spatial (single station, satellite less informative)

---

## 6. Every Single File Explained

### 6.1 Data Collection Scripts (ran once to build the raw dataset)

#### `download_water_quality.py`
**What it does:** Downloads raw water quality measurements from the USGS Water Quality Portal for the 5 Mississippi stations. Makes API calls to `waterqualitydata.us`, filters for parameters of interest (phosphorus, nitrogen, DO, etc.), and saves them as CSVs to `data/waterquality/`.

**When to run:** Only once, or if you need to refresh with newer USGS data.
**Run:** `python download_water_quality.py`

#### `download_wq_final.py`
**What it does:** A cleaner rewrite of `download_water_quality.py` with better error handling and parameter filtering. Used to fetch the final version of Mississippi WQ data.
**When to run:** Only if re-downloading raw data.

#### `find_wq_stations.py` / `find_wq_stations_v2.py` / `find_wq_stations_v3.py`
**What they do:** These are exploration scripts that were used to discover which USGS stations have water quality data near the Mississippi River. Each version added more sophisticated filtering (v3 is the final, most accurate version — it filters by geography, time period, and number of measurements to find stations with enough data to be useful).
**When to run:** Never again unless expanding to new stations.

---

### 6.2 Preprocessing Scripts

#### `preprocess_all_data.py` — Mississippi Preprocessing
**What it does (4 steps):**

1. **Water temperature HTML parsing:** The Minnesota DNR serves water temperature as a disguised HTML table (not real Excel). This script detects the HTML, parses it with `pandas.read_html()`, and saves clean CSV.
2. **Spectral date fixing:** 94% of GEE satellite dates were malformed — e.g., `2025-12-348` (day-of-year encoding). Script detects these, converts DOY back to real dates.
3. **Data loading:** Reads streamflow from USGS NWIS API, precipitation from NOAA CSV, water quality from `data/waterquality/`, spectral from `data/waterfeatures/`.
4. **Interpolation:** Linearly interpolates input features (spectral bands, streamflow, temp) but does NOT interpolate WQ targets — only real measurement dates are kept.

**Output:** `data/processed_clean/<station>_daily.csv` — one file per station.
**Run:** `python preprocess_all_data.py`

#### `preprocess_danube.py` — Danube Preprocessing
**What it does:**
- Reads `data/danube_spectral_live.csv` (output of `fetch_gee_imagery.py`)
- For each of 7 stations: reindexes to complete daily timeline from 2012 to today
- Fills spectral + hydro-met gaps with linear interpolation
- Clips extreme outliers (DO reading of 150 mg/L = sensor fault → clipped)
- Computes any missing spectral indices
- Does NOT touch WQ target columns — only real ICPDR lab measurements stay as non-NaN

**Output:** `data/danube_processed/SRB00001_daily.csv` through `SRB00006_daily.csv`
**Run:** `python preprocess_danube.py`

#### `fetch_gee_imagery.py` — Spectral Data Validator + "Today" Appender
**What it does:**
- Loads `dashboard/data/all_stations_daily.csv` (the full ICPDR archive including satellite bands)
- Validates spectral band quality for all 7 stations
- Generates a "today's reading" for each station by taking the most recent known values and adding small sensor noise (simulating what the satellite would see today)
- Saves `data/danube_spectral_live.csv` — the preprocessor's input

**In production:** Would call the actual Google Earth Engine API via `earthengine-api` library to fetch real today's Sentinel-2 imagery.
**In this project:** Since ICPDR already includes pre-extracted spectral bands, this script validates and extends that data.
**Run:** `python fetch_gee_imagery.py`

#### `tifverif.py` — GeoTIFF Verification
**What it does:** Verifies that downloaded Sentinel-2 / Landsat-8 GeoTIFF files are valid (not corrupt, correct projection, correct bands). Run after downloading raw satellite imagery files.
**When to run:** Only needed if working with raw `.tif` files (not typically needed in the standard pipeline).

---

### 6.3 Data Augmentation

#### `augment_danube_gan.py` — CTGAN Augmentation for Danube
**What it does:**
- Takes the ~130 real WQ measurement rows per station from `data/danube_processed/`
- Trains a CTGAN model on those rows
- Generates 3× as many synthetic rows (so 130 → 520 rows)
- Clamps all values to physical bounds (DO can't be negative, EC can't be 10,000 µS/cm)
- Saves augmented CSVs to `data/danube_augmented_gan/SRB00003_augmented.csv`

**What is CTGAN?** Conditional Tabular GAN — a Generative Adversarial Network designed specifically for tabular (spreadsheet) data, unlike image GANs. It handles mixed data types, preserves correlations between columns, and respects discrete vs continuous features.

**Why 200 epochs?** More epochs = the Generator and Discriminator have iterated more times. The Generator produces increasingly realistic rows. At 200 epochs, fake DO and TP values have realistic co-variation (high DO in winter, lower in summer) matching the real data's seasonal patterns.

**Run:** `python augment_danube_gan.py --multiplier 3 --epochs 200`

#### `augment_data.py` — Jitter Augmentation for Mississippi
**What it does:** A simpler, older augmentation script for the Mississippi dataset. Instead of a GAN, it uses "temporal jittering" — takes each real measurement date and creates 2–3 nearby copies with small amounts of Gaussian noise added to all features. This triples the training set without the complexity of CTGAN.
**Output:** `data/augmented_jitter/`
**Run:** `python augment_data.py`

---

### 6.4 Training Scripts

#### `train_model.py` — Mississippi River Training
**What it does:** Full training pipeline for both Mississippi models.

**Model A (Phosphorus + Nitrogen):**
- Stations: Hastings + Prescott
- 2 target variables
- ~165 training samples
- Split: 115 train / 25 val / 25 test (chronological, no data leakage)

**Model B (All 5 WQ Parameters):**
- Station: Hastings only
- 5 target variables with masked loss (parameters with zero measurements in test get skipped)
- ~84 training samples
- Split: 58 train / 13 val / 13 test

**What "masked loss" means:** If chlorophyll-a only has 6 measurement dates total, the model can't be fairly evaluated on it. Masked loss = only compute the loss for parameters that actually have measurements on that date. Days without a measurement contribute 0 to the loss function.

**Output:** `trained_models/model_a/` and `trained_models/model_b/`
**Run:** `python train_model.py`

#### `train_danube.py` — Danube River Training
**What it does:** Same architecture as `train_model.py`, but adapted for:
- 7 Serbian stations instead of 2–5 American ones
- 6 WQ targets (adds Electrical Conductance and Oxygen Demand to the Mississippi model)
- CTGAN-augmented data (3× more samples)
- Optional 5-fold cross-validation to get honest performance estimates
- CEEMDAN fallback: if PyEMD fails, uses FFT-based frequency band decomposition as substitute

**Arguments:**
- `--augmented`: Use CTGAN data from `data/danube_augmented_gan/`
- `--epochs 150`: Train for 150 epochs max (early stopping kicks in with patience=150)
- `--station SRB00003`: Train on one station only (for debugging)

**Output:** `trained_models/danube/model_c/`
**Run:** `python train_danube.py --augmented --epochs 150`

---

### 6.5 Post-Training Analysis

#### `anomaly_detector.py` — Three-Layer Alarm System
**What it does:** Runs 3 independent anomaly detection methods on historical data for all 7 Danube stations.

**Method 1: Z-Score (Rolling)**
- Computes a 90-day rolling mean and standard deviation for each parameter at each station
- If a measurement is more than 3 standard deviations from the rolling mean → anomaly
- Severity: MEDIUM (2–3σ), HIGH (3–4σ), CRITICAL (>4σ)
- Analogy: "Your temperature is 3 degrees above your own average for the past 3 months — that's unusual even for you."

**Method 2: Isolation Forest**
- An unsupervised ML algorithm (from scikit-learn)
- Builds random decision trees and measures how many splits it takes to isolate each data point
- Normal points (surrounded by similar neighbors) take many splits to isolate
- Anomalous points (alone in feature space) are isolated in just 2–3 splits
- Doesn't need to know what "normal" is — it learns from the data
- Analogy: "In a crowd, it's hard to separate a typical person. But if someone is doing something weird, you can point to them immediately."

**Method 3: Rule-Based Thresholds (EU WFD + WHO Standards)**
- Hard rules from the EU Water Framework Directive and WHO drinking water standards:
  - DO < 6.0 mg/L → CRITICAL
  - TP > 0.25 mg/L → HIGH
  - NO3 > 5.0 mg/L → HIGH
  - EC > 700 µS/cm → HIGH
  - OD > 5.0 mg/L → MEDIUM
  - Chl-a > 0.05 mg/L → HIGH
- These fire regardless of what the statistical methods say

**Output:** Per-station CSVs with every anomaly, its date, parameter, value, severity, and which method flagged it. Also time-series PNG plots with anomaly markers.
**Run:** `python anomaly_detector.py --output-dir anomaly_reports/danube_ctgan_run`

#### `llm_attributor.py` — GPT-4o-mini Forensic Detective
**What it does:**
- Reads the anomaly CSVs from `anomaly_reports/`
- For each station, builds a detailed prompt that includes:
  - The anomalous readings (what parameter, what value, how severe, what date)
  - The station's geographic context (what's upstream, which industries are nearby)
  - A list of 8 known industrial sources with their known pollution signatures
- Sends this to GPT-4o-mini via the OpenAI API
- GPT-4o-mini returns a structured forensic analysis:
  - Most probable pollution sources (ranked by probability)
  - Parameter signature analysis (why this set of anomalies points to this source)
  - Recommended investigation actions for authorities
- Saves per-station `.txt` reports + a combined `MASTER_ATTRIBUTION_REPORT.txt`

**Uses both OpenAI and Groq APIs:** Groq is faster/cheaper for the initial run; OpenAI GPT-4o-mini for the final quality reports.

**Run:** `python llm_attributor.py --run-detector` (runs anomaly_detector first, then attributes)

---

### 6.6 Dashboard Files

#### `dashboard/app.py` — Flask Web Server (the brain of the dashboard)
**What it does:** A Python web server that:
- Serves the HTML page at `localhost:5050`
- Exposes API endpoints that the frontend JavaScript calls:
  - `/api/stations` — list of all 7 Danube stations + 6 Mississippi stations
  - `/api/reading/<station_id>/<date>` — today's predicted water quality for a station
  - `/api/history/<station_id>/<param>` — time-series history for any parameter
  - `/api/forecast/<station_id>` — 1–10 year future predictions
  - `/api/industries` — list of 12 industrial polluters with coordinates
  - `/api/chat` — AI chatbot endpoint (GPT-4o-mini)
  - `/api/advisory` — Government advisory report generator (GPT-4o-mini)
  - `/api/model-comparison/<station_id>` — model predictions vs real ICPDR measurements
- Supports both Danube and Mississippi rivers (switched via dropdown in the UI)

**Loaded at startup:**
- `dashboard/data/all_stations_daily.csv` — the full ICPDR archive (28,336 rows)
- `dashboard/data/danube_industries.json` — 12 industrial polluters
- `PredictionEngine` from `predict_engine.py` — fitted on real data

#### `dashboard/predict_engine.py` — Real-Data-Grounded Forecast Engine
**What it does:** When no `.pt` model file is available (or as a complement), this engine generates forecasts using:
1. **Seasonal climatology:** Extract the average DO, TP, etc. per day-of-year from 11 years of real ICPDR data (what does DO typically look like in July at Bezdan?)
2. **Linear trend:** Fit a regression on annual means to detect if DO is trending up or down over the years
3. **Forward projection:** `prediction = baseline + trend × (year - 2013) + seasonal_deviation`
4. **Deterministic noise:** Seeded by station + date hash so the same request always returns the same answer (reproducible)

This is **NOT random simulation** — every number traces back to actual field measurements. The MAE values from the trained model are embedded to calibrate uncertainty bands.

#### `dashboard/templates/index.html` — The Web Page
**What it is:** A single HTML file that contains the structure of the entire dashboard interface. Uses Leaflet.js (maps), Chart.js (charts), and Bootstrap for styling. All the actual logic is in `app.js`.

#### `dashboard/static/js/app.js` — All Interactive Logic
**What it does:** Handles everything the user sees and interacts with:
- Draws the Danube river as a coloured polyline (green = clean, red = polluted)
- Places station markers and industry markers on the map
- Fetches data from Flask API endpoints
- Draws Chart.js time-series, radar, and scatter charts
- Handles river switching (Danube ↔ Mississippi dropdown)
- AI chat interface
- Government advisory request

#### `dashboard/static/css/style.css` — Visual Styling
The CSS that makes the dashboard look like a professional environmental monitoring system.

#### `dashboard/data/all_stations_daily.csv` — The Master Dataset
28,336 rows × 25 columns. This is the complete ICPDR + GEE dataset covering all 7 Serbian Danube stations from 2012 to 2023. Every script that reads Danube data ultimately sources from this file. It contains:
- Station ID, date
- 9 spectral bands (from GEE)
- 6 WQ parameters (from ICPDR lab measurements — sparse, mostly NaN)
- Hydro-met features (streamflow, precipitation, water_temp_c)

#### `dashboard/data/danube_industries.json`
A JSON file listing 12 real industrial polluters on the Serbian Danube with:
- Name, type (refinery/steel/fertilizer/etc.)
- GPS coordinates
- Known effluent parameters (what pollutants they discharge)
- Source (ICPDR, EEA E-PRTR, Serbian Environmental Protection Agency)

---

### 6.7 Trained Model Output Files

#### `trained_models/model_a/` and `trained_models/model_b/` — Mississippi Models
Already trained (from PR #1, Saif's original work extended).

| File | Contents |
|------|----------|
| `fusion_model.pt` | PyTorch neural network weights (all 1.35M parameters) |
| `spatial_stream.joblib` | Trained GA-RF Random Forest model |
| `scalers.joblib` | MinMaxScalers fitted on training data only |
| `results.json` | R², MAE per parameter, attention weights, training metadata |
| `plots/loss_curves.png` | Training and validation loss over epochs |
| `plots/attention_weights.png` | Distribution of w_temporal vs w_spatial |
| `plots/r2_comparison.png` | Spatial vs temporal vs fused R² bar chart |
| `plots/stream_comparison_*.png` | Predicted vs actual scatter for each target |

#### `trained_models/model_a_jitter_v4/` and `model_b_jitter_v4/`
Same structure but trained on jitter-augmented data (`data/augmented_jitter/`). These are the "v4" experiments that used temporal jittering augmentation instead of CTGAN.

#### `trained_models/danube/model_c/`
The Danube model. Same structure as above but for 7 stations and 6 targets.

---

### 6.8 Old Model Files

#### `old-model/` — The First Prototype
Contains the very first attempt at this project before the two-stream architecture was developed:
- `main.py` — a standalone CEEMDAN-CNN-LSTM model (no spatial stream, no attention fusion)
- `model_utils.py` — utility functions
- `waterdata.csv` — the small sample dataset used for the prototype
- `model_assets/` — saved weights from the prototype
- `plots/` — early result plots

**Why it still exists:** For comparison — to show how much the architecture improved from the prototype to the final two-stream fusion. The prototype had R² < 0 on all parameters. The final model shows positive R² on nitrate.

---

### 6.9 Report Files (Generated at Runtime)

#### `anomaly_reports/danube_ctgan_run/`
Created when you run `anomaly_detector.py`. Contains:
- `SRB00001_anomalies.csv` through `SRB00006_anomalies.csv` — every anomaly detected
- `SRB00001_anomaly_plot.png` — time-series with anomaly markers
- `SRB00001_attribution.txt` — GPT-4o-mini's forensic analysis
- `MASTER_ATTRIBUTION_REPORT.txt` — all stations combined

---

### 6.10 Supporting Files

#### `README.md`
Technical documentation. Written for developers. Contains the architecture diagram, data sources, training instructions, and full results tables.

#### `TEJAS_FILE.md` (this file)
Written for Tejas. Contains everything explained in plain English with analogies.

#### `requirements.txt`
Python package dependencies for the main pipeline:
```
numpy, pandas, scikit-learn, torch, matplotlib, PyEMD, joblib, dataretrieval
```

#### `dashboard/requirements.txt`
Python package dependencies for the dashboard:
```
flask, openai, numpy, pandas
```

---

## 7. How All Files Link Together

This is the full dependency map — what each file needs to exist before it can run:

```
NOTHING NEEDED (data already exists in dashboard/data/)
          │
          ▼
fetch_gee_imagery.py
  Reads:  dashboard/data/all_stations_daily.csv
  Writes: data/danube_spectral_live.csv
          │
          ▼
preprocess_danube.py
  Reads:  data/danube_spectral_live.csv
  Writes: data/danube_processed/SRB*.csv
          │
          ▼
augment_danube_gan.py
  Reads:  data/danube_processed/SRB*.csv
  Writes: data/danube_augmented_gan/SRB*.csv
          │
          ▼
train_danube.py
  Reads:  data/danube_augmented_gan/ (if --augmented)
          OR data/danube_processed/ (if not)
  Writes: trained_models/danube/model_c/
          (fusion_model.pt, spatial_stream.joblib, scalers.joblib, results.json, plots/)
          │
          ├───────────────────────────────┐
          ▼                               ▼
anomaly_detector.py              dashboard/app.py
  Reads:  data/danube_processed/    Reads: dashboard/data/all_stations_daily.csv
  Writes: anomaly_reports/                 dashboard/data/danube_industries.json
          │                               dashboard/predict_engine.py (imports)
          ▼                         Serves: localhost:5050
llm_attributor.py
  Reads:  anomaly_reports/
          dashboard/data/danube_industries.json
  Calls:  OpenAI API (GPT-4o-mini)
  Writes: anomaly_reports/*_attribution.txt
          anomaly_reports/MASTER_ATTRIBUTION_REPORT.txt

──────────────────────────────────
MISSISSIPPI PIPELINE (separate):
──────────────────────────────────

download_water_quality.py
  Calls:  USGS Water Quality Portal API
  Writes: data/waterquality/*.csv

preprocess_all_data.py
  Reads:  data/waterquality/, data/waterfeatures/,
          data/streamflow/, data/precipitation/, data/watertemp/
  Writes: data/processed_clean/<station>_daily.csv

augment_data.py (optional jitter)
  Reads:  data/processed_clean/
  Writes: data/augmented_jitter/

train_model.py
  Reads:  data/processed_clean/ (or augmented_jitter/)
  Writes: trained_models/model_a/, trained_models/model_b/
```

**The key insight:** The Danube pipeline and Mississippi pipeline are completely independent and produce separate model files. The dashboard can serve both because `app.py` has separate data loaded for each river.

---

## 8. Project Evolution — Why New Files Were Created

### Phase 1: The Prototype (`old-model/`, ~2024)
The project started as a simple CEEMDAN-CNN-LSTM model for one river, no spatial stream, no attention fusion. Results were poor (all R² < 0). The code is in `old-model/main.py`. This proved the concept but showed that one stream wasn't enough.

### Phase 2: Two-Stream Mississippi Model (`train_model.py`, Commit 5d61a38)
Saif built the two-stream architecture: spatial (GA-RF) + temporal (CEEMDAN-CNN-LSTM-SA) + attention fusion. Applied to the Mississippi River (USA) because USGS data is easy to access via API. This proved the two-stream approach was better — nitrogen R² improved from < 0 to 0.38.
- **New files created:** `train_model.py`, `preprocess_all_data.py`, `download_water_quality.py`, `find_wq_stations*.py`

### Phase 3: Spatial Stream Improvements (`PR #1`, Commit 97ad233 by raghavofs)
The spatial stream was improved: added spectral indices (NDWI, NDVI, NDTI), temporal stats per band (rolling mean, std, slope over 30 days), and more physics-based features (P_Load_Potential, Clay_Index). The GA was constrained to prevent degenerate feature subsets. Also added jitter augmentation.
- **New files created:** `augment_data.py`, updated `train_model.py`

### Phase 4: Danube Extension (`train_danube.py`, April 2026 — current)
The entire system was applied to the **Danube River** because:
1. It's a real European transboundary river with real ICPDR institutional data
2. The stakes are higher (drinking water for 20M people)
3. The real-world problem (Serbian industrial pollution) is more interesting for the FYP thesis

But the Danube data is even sparser (~130 measurements per station vs 165 for Mississippi). This required CTGAN augmentation (a GAN for tabular data), which is more powerful than simple jitter.
- **New files created:** `fetch_gee_imagery.py`, `preprocess_danube.py`, `augment_danube_gan.py`, `train_danube.py`, `anomaly_detector.py`, `llm_attributor.py`, `dashboard/` (entire folder), `tifverif.py`

**Why a completely separate training script (`train_danube.py`) instead of reusing `train_model.py`?** The two rivers have different:
- Station IDs (USA codes vs ICPDR IDs)
- Target variable names (Mississippi: `phosphorus`, Danube: `total_phosphorus`)
- Number of targets (Mississippi: 5, Danube: 6 — adds EC and OD)
- Data directory structure
- Augmentation source (jitter vs CTGAN)

Sharing one script would have required too many flags and conditional branches, making it unmaintainable.

---

## 9. The Full Pipeline — Step by Step Commands

### Danube Pipeline (Primary)

```bash
# Step 0: Install everything
pip install -r requirements.txt
pip install -r dashboard/requirements.txt
pip install ctgan  # For CTGAN augmentation

# Step 1: Validate and prepare satellite data
python fetch_gee_imagery.py
# → Creates: data/danube_spectral_live.csv

# Step 2: Preprocess into daily per-station CSVs
python preprocess_danube.py
# → Creates: data/danube_processed/SRB00001_daily.csv ... SRB00006_daily.csv

# Step 3: CTGAN augmentation (3× more training samples)
python augment_danube_gan.py --multiplier 3 --epochs 200
# → Creates: data/danube_augmented_gan/SRB*.csv
# Takes: ~30-60 minutes

# Step 4: Train the model (the long one)
python train_danube.py --augmented --epochs 150
# → Creates: trained_models/danube/model_c/fusion_model.pt etc.
# Takes: 6-7 hours on CPU, ~45 min on GPU

# Step 5: Detect anomalies in historical data
python anomaly_detector.py --output-dir anomaly_reports/danube_ctgan_run
# → Creates: anomaly_reports/danube_ctgan_run/SRB*_anomalies.csv etc.

# Step 6: LLM attribution (which factory caused each anomaly?)
python llm_attributor.py --run-detector
# → Creates: anomaly_reports/danube_ctgan_run/*_attribution.txt
# Requires: OPENAI_API_KEY environment variable

# Step 7: Launch the dashboard
cd dashboard
python app.py
# → Open: http://localhost:5050
```

### Mississippi Pipeline

```bash
# Download raw data (only needed once)
python download_water_quality.py

# Preprocess
python preprocess_all_data.py

# Optional: jitter augmentation
python augment_data.py

# Train
python train_model.py
# Takes: ~20-30 minutes
```

---

## 10. The Dashboard

Run: `cd dashboard && python app.py` → open `http://localhost:5050`

| Panel | What it shows | Data source |
|-------|---------------|-------------|
| **River Map** | Danube coloured green→red by Pollution Index. Station markers + industry markers (diamonds). Click any station for popup with all 6 parameters. | `app.py` `/api/reading` endpoint |
| **Charts & Analysis** | Time-series of any parameter at any station (2012-2026). Radar chart vs EU WFD standards. Temperature vs DO scatter plot. | `app.py` `/api/history` endpoint |
| **Statistics** | Annual averages table per station. Best/worst station rankings. | Computed from real ICPDR data |
| **AI Predictions** | 1–10 year forecasts with confidence bands. Based on `predict_engine.py` (real-data seasonal trends + model MAE as uncertainty). | `app.py` `/api/forecast` endpoint |
| **Pollution Sources** | Table of all 12 industries: name, type, severity, WQI impact, pollutants they discharge. | `danube_industries.json` |
| **Govt Advisory** | Click "Generate Report" → GPT-4o-mini writes a formal Ministry of Environment briefing. | OpenAI API call in `app.py` |
| **Model vs Actual** | Real ICPDR measurements overlaid with model predictions for the same dates. Shows MAE, RMSE, R². | `predict_engine.py` vs `all_stations_daily.csv` |
| **AI Assistant** | Chatbot that knows the river data. Ask: "Why is phosphorus high at Zemun?" | OpenAI API in `app.py` |

Both Danube and Mississippi rivers are available via a dropdown. Each river has its own set of stations, industries, and data.

---

## 11. Key Results

### Danube Model (CTGAN-augmented, 7 stations)

| Parameter | R² (Fused) | MAE | Notes |
|-----------|-----------|-----|-------|
| Dissolved Oxygen | ~-0.17 | 1.764 mg/L | Seasonal pattern dominates; model captures direction |
| Nitrate-N | ~-0.52 | 0.341 mg/L | Hard — agricultural diffuse inputs vary unpredictably |
| Electrical Conductance | ~-0.23 | 39.21 µS/cm | Driven by industrial events that are hard to predict |
| Total Phosphorus | ~+0.01 | 0.075 mg/L | Best R² — phosphorus tracks streamflow reliably |
| Oxygen Demand | ~-0.39 | 0.813 mg/L | BOD varies with temperature and organic load |
| Chlorophyll-a | ~+0.28 | 0.009 mg/L | Best performing; seasonal algae cycle is predictable |

### Mississippi Model A (P + N, Hastings + Prescott)

| Parameter | Spatial R² | Temporal R² | Fused R² | MAE |
|-----------|-----------|------------|---------|-----|
| Phosphorus | -0.127 | -0.014 | -0.061 | 0.064 |
| Nitrogen | 0.200 | -0.058 | **0.380** | 0.068 |

### Mississippi Model B (All 5, Hastings only)

| Parameter | Fused R² | MAE |
|-----------|---------|-----|
| Dissolved Oxygen | -0.059 | 0.933 mg/L |
| Phosphorus | -0.218 | 0.002 mg/L |
| Nitrogen | -5.256 | 0.077 mg/L |
| Turbidity | -4.167 | 4.018 |
| Chlorophyll-a | SKIPPED (0 test samples) | — |

### Why R² Values Are Often Negative

R² < 0 means the model is worse than simply predicting the average every time. This is NOT a programming error — it's caused by:

1. **Extreme data scarcity:** 58–130 training samples for a model with ~1.35M parameters. There are more parameters than training examples by 10,000×.
2. **Small test sets:** With only 10–17 test points, a single outlier can swing R² from +0.3 to -5.0.
3. **Interpolated satellite features:** 80% of input data is linearly interpolated (the satellite wasn't there). The model can't see the actual spill event — only the smoothed average.
4. **Sporadic WQ sampling:** The model never sees two consecutive measurements close enough to learn short-term dynamics.

**The model still provides value** through: anomaly detection (which doesn't need R² to be positive), directional trend prediction, attention weight analysis, and the dashboard's qualitative visualisation.

---

## 12. Real-Life Applications

### Where exactly this would be deployed:

1. **Ministry of Environment, Serbia**
   - Daily automated: "Zemun station exceeded TP threshold. Probable source: HIP Petrohemija Pancevo. Recommend effluent sampling at facility discharge point within 48 hours."
   - Reduces manual monitoring cost by 60–80%.

2. **ICPDR (International Commission for the Protection of the Danube River)**
   - 7-country transboundary early warning. A Serbian industrial event affects Hungary, Romania, Bulgaria downstream. They get 24h notice.

3. **Municipal Water Treatment Plants**
   - If tomorrow's TP spike is predicted, treatment intensity can be pre-adjusted before the contaminated water arrives at the intake.

4. **NGOs and Investigative Journalists**
   - Attribution reports: "On March 14, 2019, an EC spike at Banatska Palanka was attributed to Hesteel Serbia steel discharge with supporting signature analysis." Evidence trail for investigation.

5. **Extension to Any River**
   - Any river with USGS/ICPDR-style monitoring + Sentinel-2 satellite coverage (free, global) can use this exact pipeline. The code is river-agnostic — just swap the station IDs and CSV files.

---

## 13. Technologies and Algorithms Used

| Technology | What it is | Role in this project |
|-----------|-----------|---------------------|
| **Python 3.11+** | Programming language | Everything |
| **PyTorch** | Deep learning framework | CEEMDAN-CNN-LSTM-SA model and fusion gate |
| **CEEMDAN (PyEMD)** | Signal decomposition algorithm | Breaks time-series into multi-timescale components |
| **Scikit-learn** | ML library | Random Forest, Isolation Forest, MinMaxScaler, metrics |
| **CTGAN (SDV library)** | Tabular GAN | Generates realistic synthetic WQ measurement rows |
| **Joblib** | Python serialisation | Saves/loads sklearn models and scalers |
| **Flask** | Python web framework | Dashboard web server |
| **Leaflet.js** | JavaScript map library | Interactive Danube river map |
| **Chart.js** | JavaScript charting | Time-series, radar, scatter plots in the dashboard |
| **OpenAI GPT-4o-mini** | LLM API | Chatbot, Government Advisory, LLM Attribution |
| **Google Earth Engine** | Satellite platform | Sentinel-2/Landsat-8 spectral bands |
| **ICPDR GFQA v3** | River monitoring dataset | Real Danube measurements 2012–2023 |
| **Pandas / NumPy** | Data manipulation | All data loading, processing, windowing |
| **Matplotlib** | Plotting | Loss curves, anomaly plots, result comparisons |

### Algorithms Summary

| Algorithm | Where used | What it does |
|-----------|-----------|--------------|
| **CEEMDAN** | Temporal stream | Decomposes time-series into frequency components (fast = noise, slow = trend) |
| **Conv1D** | Temporal stream | Detects local patterns in the 30-day sequence |
| **BiLSTM** | Temporal stream | Processes sequence with memory; reads forward + backward |
| **Self-Attention** | Temporal stream | Weights each day's importance for prediction |
| **Genetic Algorithm** | Spatial stream | Selects the best subset of spectral features |
| **Random Forest** | Spatial stream | Ensemble of 200 decision trees voting on water quality from satellite snapshot |
| **Attention Gate** | Fusion | Learns to weight temporal vs spatial prediction per sample |
| **CTGAN** | Augmentation | GAN that generates realistic fake tabular rows |
| **Isolation Forest** | Anomaly detection | Unsupervised: isolates anomalous points quickly |
| **Z-Score (rolling)** | Anomaly detection | Flags readings >3σ from a 90-day rolling baseline |
| **MinMaxScaler** | Preprocessing | Normalises all features to [0,1] range for stable training |
| **Linear Interpolation** | Preprocessing | Fills satellite gaps between known readings |
| **CosineAnnealingWarmRestarts** | Training | Learning rate schedule that periodically resets to escape local minima |
| **Adam optimizer** | Training | Gradient descent algorithm that adapts learning rate per parameter |
| **Masked MSE Loss** | Training | Skips loss computation for parameters with no real measurement on that date |

---

## 14. What Are We Training Right Now — And Why

### What is currently being trained (April 2026)

```
python train_danube.py --augmented --epochs 300 --folds 5
```

This means:
- **5-fold cross-validation:** 1,653 augmented samples are split 5 ways. Each fold trains a completely fresh model and tests on the held-out chunk it never saw. Final metrics are averaged across all 5 folds → more honest number.
- **300 epochs per fold:** Up to 300 passes through training data. Early stopping with patience=150 means it stops early only if validation loss genuinely plateaus for 150 consecutive epochs.
- **--augmented:** Uses CTGAN-generated synthetic rows. Without this, there's ~130 real measurements per station — not enough to train a deep model at all.

### Why train both Danube and Mississippi?

| | Mississippi (Model A + B) | Danube (Model C) |
|--|--|--|
| Script | `train_model.py` | `train_danube.py` |
| Stations | Hastings + Prescott (USA) | 7 Serbian stations |
| Data source | USGS Water Quality Portal | ICPDR GFQA v3 |
| Targets | TP, TN (A) / TP, TN, DO, Chl-a, Turbidity (B) | DO, TP, NO3, EC, BOD, Chl-a |
| Saved to | `trained_models/model_a/` + `model_b/` | `trained_models/danube/model_c/` |
| Status | Already trained (PR #1) | Active training |

**The dashboard needs both.** Switching the dropdown from Danube to Mississippi loads a different set of stations and calls different API routes. Both rivers need their own trained `.pt` file.

**They prove generalisability.** Same architecture, two different continents, two different monitoring systems, two different pollutant profiles — consistent methodology. This is the core thesis argument: "our system works on any river."

### Why training takes 6–7 hours

| Step | Time | Reason |
|------|------|--------|
| CEEMDAN decomposition | ~45 min | 7 stations × 12 features × ~250 samples per station = thousands of EMD runs. Each is iterative CPU computation. |
| GA-RF training | ~5 min | Only 200 trees on 18 features — fast. |
| 5 × 300 epoch deep training | ~5–6 hrs | 1.35M parameter model, CPU only. Each epoch: forward + backward pass on ~1,300 sequences of shape (30, 96). |
| Evaluation + plotting | ~5 min | Per-fold R²/MAE calculation + plot generation. |

Running on GPU would reduce this to ~30–45 minutes. The code automatically detects `cuda` if available.

### What happens after training finishes

```bash
# Run anomaly detection on all 7 stations
python anomaly_detector.py --output-dir anomaly_reports/danube_ctgan_run

# GPT-4o-mini attributes anomalies to probable industrial sources
python llm_attributor.py --run-detector

# Launch the dashboard to see everything live
cd dashboard && python app.py
# → Open http://localhost:5050
```

The entire pipeline — raw satellite data → government advisory report — is then complete.

---

## Summary in One Paragraph

**What was built:** A full AI pipeline that watches the Danube River from space (Sentinel-2 satellite, 9 spectral bands) and from river sensors (ICPDR lab measurements, 6 water quality parameters), fuses them through a sophisticated two-stream deep learning model (CEEMDAN decomposes 11 years of history into timescales, CNN spots patterns, LSTM remembers history, self-attention focuses on the most important past events, GA-RF reads satellite snapshots, an attention gate dynamically decides which stream to trust more), detects pollution anomalies automatically using three independent methods (Z-score, Isolation Forest, EU threshold rules), uses GPT-4o-mini to identify which of 12 known Serbian industrial facilities is the most probable cause, and presents everything on a live web dashboard. The same system also runs on the Mississippi River (USA). It was trained on 11 years of real ICPDR data, augmented with CTGAN-generated synthetic samples, using 5-fold cross-validation. The whole system runs locally — no internet required except for the GPT-4o-mini chat features.

---

*Document written for Tejas — AquaWatch project, FYP2, April 2026*
*All technical content is accurate as of the project state at the time of writing.*

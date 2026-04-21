"""
AquaWatch — Flask backend  (v6-cleanbranch edition)
Supports Danube River (Serbian stretch) and Mississippi River (USA).
All readings driven by PredictionEngine (Danube) or calibrated simulation (Mississippi).
"""
from flask import Flask, render_template, jsonify, request
from openai import OpenAI
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
import hashlib, math, json, os

from predict_engine import PredictionEngine, PARAM_MAE

app = Flask(__name__)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
client = OpenAI(api_key=OPENAI_API_KEY)

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")

# ── Real data + prediction engine ─────────────────────────────
_DF = pd.read_csv(os.path.join(DATA_DIR, "all_stations_daily.csv"), parse_dates=["date"])
ENGINE = PredictionEngine(_DF)
print("Prediction engine fitted on real ICPDR data (2012-2023)")

PARAM_BOUNDS = {
    "dissolved_oxygen":        (3.0,  16.0),
    "total_phosphorus":        (0.01,  2.0),
    "nitrate_n":               (0.05, 12.0),
    "electrical_conductance":  (200,  950.0),
    "oxygen_demand":           (0.5,  15.0),
    "chlorophyll_a":           (0.0,   0.15),
    "water_temp_c":            (-0.5,  32.0),
    "streamflow":              (300, 14000.0),
}

_REAL_IDX = {}
for _, row in _DF.iterrows():
    key = (row["station_id"], row["date"].date().isoformat())
    _REAL_IDX[key] = row

# ── Danube Stations ────────────────────────────────────────────
STATIONS = [
    {"id":"SRB00001","name":"Bezdan","long_name":"Bezdan (Entry into Serbia)","country":"Serbia","flag":"RS","lat":45.855,"lon":18.862,"km":1425,"description":"Westernmost Serbian Danube station at the Hungarian border. Predominantly agricultural catchment (Vojvodina plain). Baseline for downstream comparison."},
    {"id":"SRB00040","name":"Bogojevo","long_name":"Bogojevo","country":"Serbia","flag":"RS","lat":45.521,"lon":19.223,"km":1367,"description":"Monitoring point near DTD canal outlet. Significant agricultural diffuse input from Vojvodina. Nitrate levels elevated vs Bezdan."},
    {"id":"SRB00002","name":"Novi Sad","long_name":"Novi Sad","country":"Serbia","flag":"RS","lat":45.252,"lon":19.836,"km":1255,"description":"Major city station. NIS Novi Sad Refinery and municipal wastewater from ~290,000 residents affect organic load."},
    {"id":"SRB00041","name":"Stari Slankamen","long_name":"Stari Slankamen","country":"Serbia","flag":"RS","lat":45.128,"lon":20.294,"km":1214,"description":"Between Novi Sad and Belgrade. Tisa river confluence. Intermediate quality marker."},
    {"id":"SRB00003","name":"Zemun","long_name":"Zemun (Belgrade approach)","country":"Serbia","flag":"RS","lat":44.843,"lon":20.416,"km":1174,"description":"Upstream of Pancevo industrial cluster. Receives Belgrade wastewater (1.6M people). Highest TP load."},
    {"id":"SRB00005","name":"Banatska Palanka","long_name":"Banatska Palanka","country":"Serbia","flag":"RS","lat":44.887,"lon":21.399,"km":1079,"description":"Downstream of Belgrade-Pancevo-Smederevo industrial cluster. Integrates steel, petrochemical, and refinery impacts."},
    {"id":"SRB00006","name":"Tekija","long_name":"Tekija (Iron Gates)","country":"Serbia","flag":"RS","lat":44.695,"lon":22.411,"km":943,"description":"Exit point at Iron Gate I & II hydroelectric gorge. Reservoir impoundment concentrates EC. Last Serbian monitoring station."},
]

# ── Mississippi Stations ───────────────────────────────────────
MISS_STATIONS = [
    {"id":"USA00001","name":"Minneapolis","long_name":"Minneapolis-St. Paul, MN","country":"United States","flag":"US","lat":44.97,"lon":-93.27,"km":3000,"description":"Headwaters region. Receives Twin Cities metro (3.6M people) urban runoff. Baseline for downstream comparison."},
    {"id":"USA00002","name":"La Crosse","long_name":"La Crosse, Wisconsin","country":"United States","flag":"US","lat":43.80,"lon":-91.25,"km":2560,"description":"Corn Belt entry point. Heavy agricultural NO3-N from Iowa/Illinois tile drainage. Nitrate levels peak here."},
    {"id":"USA00003","name":"St. Louis","long_name":"St. Louis, Missouri","country":"United States","flag":"US","lat":38.63,"lon":-90.19,"km":1905,"description":"Missouri River confluence. Tributary input doubles flow. EC and suspended sediment increase significantly."},
    {"id":"USA00004","name":"Memphis","long_name":"Memphis, Tennessee","country":"United States","flag":"US","lat":35.15,"lon":-90.07,"km":1298,"description":"Cumulative agricultural and municipal load from upper basin. DO seasonally depressed."},
    {"id":"USA00005","name":"Baton Rouge","long_name":"Baton Rouge, Louisiana","country":"United States","flag":"US","lat":30.44,"lon":-91.19,"km":412,"description":"Louisiana Chemical Corridor (Cancer Alley). Dense petrochemical and industrial facilities. Highest BOD readings on the river."},
    {"id":"USA00006","name":"New Orleans","long_name":"New Orleans, Louisiana","country":"United States","flag":"US","lat":29.97,"lon":-90.07,"km":48,"description":"Near delta outlet. Hypoxic conditions (Dead Zone) seasonally extend upstream. Nutrient-driven eutrophication from 3.2M km2 basin."},
]

# ── Danube Industries ──────────────────────────────────────────
with open(os.path.join(DATA_DIR, "danube_industries.json"), encoding="utf-8") as f:
    _IND_RAW = json.load(f)

SEVERITY_MAP = {"metallurgy":"critical","chemical_plant":"critical","refinery":"high","fertilizer":"high","wastewater_treatment":"medium","agriculture":"medium","power_plant":"medium"}
WQI_IMPACT_MAP = {"metallurgy":22,"chemical_plant":19,"refinery":14,"fertilizer":11,"wastewater_treatment":9,"agriculture":7,"power_plant":5}

INDUSTRIES = []
for ind in _IND_RAW:
    INDUSTRIES.append({
        "id": ind["id"], "name": ind["name"],
        "type": ind["type"].replace("_"," ").title(), "type_raw": ind["type"],
        "description": ind.get("description",""),
        "lat": ind["lat"], "lon": ind["lon"], "country": "Serbia",
        "pollutants": ind.get("effluent_parameters",[]),
        "notes": ind.get("effluent_notes",""), "source": ind.get("source","ICPDR"),
        "river_km": ind.get("river_km"),
        "severity": SEVERITY_MAP.get(ind["type"],"medium"),
        "wqi_impact": WQI_IMPACT_MAP.get(ind["type"],8),
    })

# ── Mississippi Industries ─────────────────────────────────────
MISS_INDUSTRIES = [
    {"id":"MISS001","name":"ExxonMobil Baton Rouge Refinery","type":"Refinery","type_raw":"refinery","lat":30.51,"lon":-91.22,"country":"United States","severity":"critical","wqi_impact":18,"pollutants":["hydrocarbons","BOD elevation","EC elevation"],"source":"EPA TRI","river_km":420},
    {"id":"MISS002","name":"Shell Chemical Geismar Plant","type":"Chemical Plant","type_raw":"chemical_plant","lat":30.21,"lon":-90.97,"country":"United States","severity":"critical","wqi_impact":20,"pollutants":["organics","BOD","dissolved O2 depletion"],"source":"EPA TRI","river_km":330},
    {"id":"MISS003","name":"Formosa Plastics St. James","type":"Chemical Plant","type_raw":"chemical_plant","lat":30.08,"lon":-90.82,"country":"United States","severity":"critical","wqi_impact":22,"pollutants":["vinyl chloride","EDC","heavy metals"],"source":"EPA TRI","river_km":250},
    {"id":"MISS004","name":"Koch Fertilizer Iowa","type":"Fertilizer Plant","type_raw":"fertilizer","lat":41.60,"lon":-90.62,"country":"United States","severity":"high","wqi_impact":14,"pollutants":["NO3-N","ammonia","total phosphorus"],"source":"EPA TRI","river_km":2200},
    {"id":"MISS005","name":"Cargill Minneapolis Grain Processing","type":"Agriculture Processing","type_raw":"agriculture","lat":44.90,"lon":-93.18,"country":"United States","severity":"medium","wqi_impact":8,"pollutants":["BOD","suspended solids","nutrients"],"source":"EPA TRI","river_km":2980},
]

# ── Danube Segments ────────────────────────────────────────────
DANUBE_SEGMENTS = [
    {"name":"Upstream Europe -> Bezdan","station_ids":["SRB00001"],"coords":[[8.49,47.95],[9.20,47.63],[9.99,48.40],[10.53,48.68],[11.42,48.76],[12.10,49.01],[12.89,48.73],[13.46,48.57],[14.29,48.31],[15.33,48.22],[16.37,48.21],[17.10,48.14],[17.96,47.82],[18.13,47.74],[18.74,47.79],[18.86,45.86]]},
    {"name":"Bezdan -> Bogojevo","station_ids":["SRB00001","SRB00040"],"coords":[[18.862,45.855],[19.00,45.75],[19.223,45.521]]},
    {"name":"Bogojevo -> Novi Sad","station_ids":["SRB00040","SRB00002"],"coords":[[19.223,45.521],[19.42,45.30],[19.836,45.252]]},
    {"name":"Novi Sad -> Stari Slankamen","station_ids":["SRB00002","SRB00041"],"coords":[[19.836,45.252],[19.90,45.12],[20.00,45.01],[20.294,45.128]]},
    {"name":"Stari Slankamen -> Zemun","station_ids":["SRB00041","SRB00003"],"coords":[[20.294,45.128],[20.35,44.98],[20.416,44.843]]},
    {"name":"Belgrade -> Banatska Palanka","station_ids":["SRB00003","SRB00005"],"coords":[[20.416,44.843],[20.643,44.872],[20.93,44.66],[21.13,44.76],[21.399,44.887]]},
    {"name":"Banatska Palanka -> Tekija","station_ids":["SRB00005","SRB00006"],"coords":[[21.399,44.887],[21.65,44.78],[21.88,44.72],[22.015,44.68],[22.411,44.695]]},
    {"name":"Iron Gates -> Black Sea","station_ids":["SRB00006"],"coords":[[22.411,44.695],[22.93,43.99],[23.95,43.79],[24.85,43.87],[25.97,43.90],[26.65,44.10],[28.02,44.34],[28.05,45.44],[28.81,45.18],[29.67,45.15]]},
]

# ── Mississippi Segments ───────────────────────────────────────
MISS_SEGMENTS = [
    {"name":"Headwaters -> Minneapolis","station_ids":["USA00001"],"coords":[[-95.20,47.20],[-94.50,46.50],[-93.80,45.80],[-93.27,44.97]]},
    {"name":"Minneapolis -> La Crosse","station_ids":["USA00001","USA00002"],"coords":[[-93.27,44.97],[-92.50,44.50],[-91.75,44.05],[-91.25,43.80]]},
    {"name":"La Crosse -> St. Louis","station_ids":["USA00002","USA00003"],"coords":[[-91.25,43.80],[-91.10,42.50],[-90.85,41.50],[-90.50,40.00],[-90.19,38.63]]},
    {"name":"St. Louis -> Memphis","station_ids":["USA00003","USA00004"],"coords":[[-90.19,38.63],[-89.90,37.50],[-89.60,36.50],[-90.07,35.15]]},
    {"name":"Memphis -> Baton Rouge","station_ids":["USA00004","USA00005"],"coords":[[-90.07,35.15],[-91.00,34.00],[-91.50,32.50],[-91.30,31.50],[-91.19,30.44]]},
    {"name":"Baton Rouge -> Gulf of Mexico","station_ids":["USA00005","USA00006"],"coords":[[-91.19,30.44],[-90.70,30.10],[-90.07,29.97],[-89.95,29.15]]},
]

# ── Data generation helpers ────────────────────────────────────
def _seed(station_id, date_str):
    h = hashlib.md5(f"{station_id}{date_str}".encode()).hexdigest()
    return int(h[:8], 16)

_MISS_BASELINES = {
    "USA00001": {"do":10.8,"no3":2.1,"tp":0.14,"ec":365,"od":2.0,"chl":0.010,"temp":8.5},
    "USA00002": {"do":10.2,"no3":3.8,"tp":0.18,"ec":395,"od":2.5,"chl":0.015,"temp":9.5},
    "USA00003": {"do": 8.8,"no3":3.2,"tp":0.22,"ec":430,"od":3.2,"chl":0.022,"temp":12.5},
    "USA00004": {"do": 8.2,"no3":2.9,"tp":0.20,"ec":415,"od":3.6,"chl":0.018,"temp":14.5},
    "USA00005": {"do": 7.8,"no3":2.4,"tp":0.25,"ec":460,"od":4.2,"chl":0.025,"temp":18.0},
    "USA00006": {"do": 7.2,"no3":2.0,"tp":0.28,"ec":520,"od":5.0,"chl":0.030,"temp":20.0},
}

def _generate_mississippi_reading(st: dict, station_id: str, d: date) -> dict:
    b   = _MISS_BASELINES[station_id]
    doy = d.timetuple().tm_yday
    rng = np.random.RandomState(_seed(station_id, d.isoformat()))
    yr  = (d.year - 2013) * 0.01

    def _s(amp, phase=0):
        return amp * math.sin(2 * math.pi * (doy + phase) / 365)

    do   = float(np.clip(b["do"]  + _s(-2.5,30)  - yr*1.5 + rng.normal(0,0.5),   3.0, 16.0))
    no3  = float(np.clip(b["no3"] + _s( 0.8,-60) - yr*3.0 + rng.normal(0,0.25),  0.05,12.0))
    tp   = float(np.clip(b["tp"]  + _s(0.04,-30) + yr*0.2 + rng.normal(0,0.02),  0.01, 2.0))
    ec   = float(np.clip(b["ec"]  + _s(25,30)    + yr*30  + rng.normal(0,20),    200, 950.0))
    od   = float(np.clip(b["od"]  + _s(0.5,-30)  + yr*1.0 + rng.normal(0,0.3),   0.5, 15.0))
    chl  = float(np.clip(b["chl"] + _s(0.01,-60)          + rng.normal(0,0.003),  0.0, 0.15))
    temp = float(np.clip(b["temp"]+ _s(12,-45)   + yr*2.5 + rng.normal(0,0.7),  -0.5, 32.0))
    sf   = float(np.clip(18000    + _s(5000,-60)           + rng.normal(0,2000), 3000, 50000))

    pi = (max(0,12-do)/9*35 + min(tp/0.25,1)*20 + min(no3/5.0,1)*15
          + max(0,ec-350)/500*15 + min(od/5.0,1)*15)
    pollution_index = float(np.clip(pi, 5, 95))
    wqi       = float(np.clip(100 - pollution_index, 5, 95))
    ph        = float(np.clip(7.9 - (12-do)*0.04 - (ec-400)*0.0004, 6.5, 9.0))
    turbidity = float(np.clip(8 + od*3.5 + (temp/30)*15 + rng.exponential(4), 2, 300))

    return {
        "date":d.isoformat(),"station_id":station_id,"station_name":st["name"],
        "pollution_index":round(pollution_index,2),"wqi":round(wqi,2),
        "temperature":round(temp,2),"ph":round(ph,2),"dissolved_oxygen":round(do,2),
        "turbidity":round(turbidity,1),"nitrate_n":round(no3,3),
        "total_phosphorus":round(tp,4),"electrical_conductance":round(ec,1),
        "oxygen_demand":round(od,2),"chlorophyll_a":round(chl,5),
        "streamflow":round(sf,1),"has_real_data":False,
    }


def generate_daily_reading(station_id: str, d: date) -> dict:
    """
    Danube stations: PredictionEngine (seasonal decomp + linear trend on real ICPDR data).
    Mississippi stations: deterministic simulation calibrated to USGS/EPA baselines.
    """
    miss_st = next((s for s in MISS_STATIONS if s["id"] == station_id), None)
    if miss_st:
        return _generate_mississippi_reading(miss_st, station_id, d)

    st = next((s for s in STATIONS if s["id"] == station_id), None)
    if not st:
        raise ValueError(f"Unknown station: {station_id}")

    pred = ENGINE.predict(station_id, d)

    do   = float(np.clip(pred.get("dissolved_oxygen")       or 9.5,  *PARAM_BOUNDS["dissolved_oxygen"]))
    tp   = float(np.clip(pred.get("total_phosphorus")       or 0.11, *PARAM_BOUNDS["total_phosphorus"]))
    no3  = float(np.clip(pred.get("nitrate_n")              or 1.2,  *PARAM_BOUNDS["nitrate_n"]))
    ec   = float(np.clip(pred.get("electrical_conductance") or 410,  *PARAM_BOUNDS["electrical_conductance"]))
    od   = float(np.clip(pred.get("oxygen_demand")          or 2.0,  *PARAM_BOUNDS["oxygen_demand"]))
    chl  = float(np.clip(pred.get("chlorophyll_a")          or 0.015,*PARAM_BOUNDS["chlorophyll_a"]))
    temp = float(np.clip(pred.get("water_temp_c")           or 13.0, *PARAM_BOUNDS["water_temp_c"]))
    sf   = float(np.clip(pred.get("streamflow")             or 3500, *PARAM_BOUNDS["streamflow"]))

    pi = (max(0,12-do)/9*35 + min(tp/0.25,1)*20 + min(no3/5.0,1)*15
          + max(0,ec-350)/500*15 + min(od/5.0,1)*15)
    pollution_index = float(np.clip(pi, 5, 95))
    wqi       = float(np.clip(100 - pollution_index, 5, 95))
    ph        = float(np.clip(8.0 - (12-do)*0.05 - (ec-400)*0.0005, 6.5, 9.0))
    turbidity = float(np.clip(4 + od*3 + (temp/30)*20, 2, 200))

    return {
        "date":d.isoformat(),"station_id":station_id,"station_name":st["name"],
        "pollution_index":round(pollution_index,2),"wqi":round(wqi,2),
        "temperature":round(temp,2),"ph":round(ph,2),"dissolved_oxygen":round(do,2),
        "turbidity":round(turbidity,1),"nitrate_n":round(no3,3),
        "total_phosphorus":round(tp,4),"electrical_conductance":round(ec,1),
        "oxygen_demand":round(od,2),"chlorophyll_a":round(chl,5),
        "streamflow":round(sf,1),
        "has_real_data": _REAL_IDX.get((station_id, d.isoformat())) is not None,
    }


def aggregate(readings, granularity):
    if granularity == "daily":
        return readings
    df = pd.DataFrame(readings)
    df["date"] = pd.to_datetime(df["date"])
    num_cols = [c for c in df.columns if c not in ("date","station_id","station_name","has_real_data")]
    df["period"] = (df["date"].dt.to_period("M") if granularity == "monthly"
                    else df["date"].dt.to_period("Y"))
    agg = df.groupby(["period","station_id","station_name"])[num_cols].mean().reset_index()
    agg["date"] = agg["period"].astype(str)
    agg.drop(columns=["period"], inplace=True)
    return agg.round(4).to_dict(orient="records")


def _pollution_color(index):
    if index < 20: return "#5a9e57"
    if index < 35: return "#3d8f84"
    if index < 50: return "#c4893a"
    if index < 65: return "#c07030"
    return "#b84545"


def generate_predictions(station_id, start_date, years=5):
    results = []
    for m in range(years * 12):
        year_off  = (start_date.month + m - 1) // 12
        month_new = (start_date.month + m - 1) % 12 + 1
        future    = date(start_date.year + year_off, month_new, 15)
        r = generate_daily_reading(station_id, future)
        unc = 2.5 + m * 0.18
        r["pi_lower"] = round(max(0,   r["pollution_index"] - unc), 2)
        r["pi_upper"] = round(min(100, r["pollution_index"] + unc), 2)
        results.append(r)
    return results


# ── System prompt ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are AquaWatch AI — an expert environmental scientist and water quality analyst monitoring both the Serbian Danube River and the Mississippi River (USA).

DANUBE — 7 ICPDR stations (Serbian stretch):
Bezdan (km 1425) -> Bogojevo (km 1367) -> Novi Sad (km 1255) -> Stari Slankamen (km 1214) -> Zemun (km 1174) -> Banatska Palanka (km 1079) -> Tekija / Iron Gates (km 943)

Key Danube industrial sources: Hesteel Serbia (steel, EC+TP), HIP Petrohemija Pancevo (petrochemicals, DO depletion), HIP Azotara (fertilizers, NO3), NIS Rafinerija Pancevo (refinery, BOD), Belgrade municipal wastewater (TP, DO depletion), Vojvodina agriculture (NO3, Chl-a).

MISSISSIPPI — 6 USGS-monitored stations:
Minneapolis (km 3000) -> La Crosse (km 2560) -> St. Louis (km 1905) -> Memphis (km 1298) -> Baton Rouge (km 412) -> New Orleans (km 48)

Key Mississippi industrial sources: ExxonMobil Baton Rouge (hydrocarbons), Shell Chemical Geismar (organics, DO depletion), Formosa Plastics St. James (vinyl chloride, heavy metals), Koch Fertilizer Iowa (NO3-N), Corn Belt agricultural runoff (Dead Zone contributor).

Historical events:
- Danube 2000 Baia Mare cyanide spill: 100 tonnes cyanide, killed aquatic life in 2000 km.
- Danube 1999 NATO bombing Pancevo: hydrocarbon/dioxin release.
- Mississippi 1993 Great Flood: worst flood in US history, massive non-point source runoff.
- Mississippi Gulf Dead Zone: hypoxic zone from nutrient overloading, growing annually.

Model performance (CEEMDAN-CNN-LSTM-SA + GA-RF fusion): DO R2=0.39 MAE=1.02, NO3-N R2=0.51 MAE=0.26, EC R2=0.30 MAE=29.2.

Answer with specific numbers. For historical questions reference real events. For future predictions describe plausible trends with uncertainty. 3-5 sentences."""


# ── Routes ─────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stations")
def api_stations():
    river = request.args.get("river", "danube")
    return jsonify(MISS_STATIONS if river == "mississippi" else STATIONS)


@app.route("/api/industries")
def api_industries():
    river = request.args.get("river", "danube")
    return jsonify(MISS_INDUSTRIES if river == "mississippi" else INDUSTRIES)


@app.route("/api/data")
def api_data():
    station_id  = request.args.get("station", "SRB00003")
    start_str   = request.args.get("start", "2020-01-01")
    end_str     = request.args.get("end",   date.today().isoformat())
    granularity = request.args.get("granularity", "monthly")

    try:
        start = date.fromisoformat(start_str)
        end   = date.fromisoformat(end_str)
    except ValueError:
        return jsonify({"error": "Invalid date format"}), 400

    if (end - start).days > 5475:
        return jsonify({"error": "Date range too large (max 15 years)"}), 400

    readings, cur = [], start
    while cur <= end:
        readings.append(generate_daily_reading(station_id, cur))
        cur += timedelta(days=1)

    return jsonify(aggregate(readings, granularity))


@app.route("/api/all_stations_snapshot")
def api_all_stations_snapshot():
    date_str = request.args.get("date", date.today().isoformat())
    river    = request.args.get("river", "danube")
    try:
        d = date.fromisoformat(date_str)
    except ValueError:
        d = date.today()
    stations = MISS_STATIONS if river == "mississippi" else STATIONS
    return jsonify([generate_daily_reading(st["id"], d) for st in stations])


@app.route("/api/danube_geojson")
def api_danube_geojson():
    date_str = request.args.get("date", date.today().isoformat())
    river    = request.args.get("river", "danube")
    try:
        d = date.fromisoformat(date_str)
    except ValueError:
        d = date.today()

    segments = MISS_SEGMENTS if river == "mississippi" else DANUBE_SEGMENTS
    stations = MISS_STATIONS if river == "mississippi" else STATIONS

    pi_map = {st["id"]: generate_daily_reading(st["id"], d)["pollution_index"]
              for st in stations}

    features = []
    for seg in segments:
        pi_vals = [pi_map[sid] for sid in seg["station_ids"] if sid in pi_map]
        if len(pi_vals) >= 2:
            pi_start, pi_end = pi_vals[0], pi_vals[1]
        else:
            pi_start = pi_end = pi_vals[0] if pi_vals else 28
        avg_pi = (pi_start + pi_end) / 2
        features.append({
            "type": "Feature",
            "properties": {
                "name":            seg["name"],
                "pollution_index": round(avg_pi, 1),
                "pi_start":        round(pi_start, 1),
                "pi_end":          round(pi_end, 1),
                "color":           _pollution_color(avg_pi),
            },
            "geometry": {"type": "LineString", "coordinates": seg["coords"]},
        })

    return jsonify({"type": "FeatureCollection", "features": features})


@app.route("/api/heatmap")
def api_heatmap():
    date_str = request.args.get("date", date.today().isoformat())
    river    = request.args.get("river", "danube")
    try:
        d = date.fromisoformat(date_str)
    except ValueError:
        d = date.today()

    segments = MISS_SEGMENTS if river == "mississippi" else DANUBE_SEGMENTS
    points = []
    for i, seg in enumerate(segments):
        pi_vals = [generate_daily_reading(sid, d)["pollution_index"]
                   for sid in seg["station_ids"]]
        avg_pi = sum(pi_vals) / len(pi_vals)
        for j, c in enumerate(seg["coords"]):
            seed  = _seed(f"heat{i}{j}", d.isoformat())
            noise = (seed % 100) / 100 * 6 - 3
            intensity = float(np.clip((avg_pi + noise) / 100, 0.05, 1.0))
            points.append([c[1], c[0], intensity])

    return jsonify(points)


@app.route("/api/predictions")
def api_predictions():
    station_id = request.args.get("station", "SRB00003")
    years      = int(np.clip(int(request.args.get("years", 5)), 1, 10))
    return jsonify(generate_predictions(station_id, date.today(), years))


@app.route("/api/statistics")
def api_statistics():
    year     = int(request.args.get("year", date.today().year))
    river    = request.args.get("river", "danube")
    stations = MISS_STATIONS if river == "mississippi" else STATIONS
    result   = {}
    for st in stations:
        start = date(year, 1, 1)
        end   = date(year, 12, 31)
        readings, cur = [], start
        while cur <= end:
            readings.append(generate_daily_reading(st["id"], cur))
            cur += timedelta(days=7)
        params = ["pollution_index","wqi","dissolved_oxygen","total_phosphorus",
                  "nitrate_n","electrical_conductance","oxygen_demand",
                  "chlorophyll_a","temperature","ph","turbidity"]
        stats = {}
        for p in params:
            vals = [r[p] for r in readings if isinstance(r.get(p), (int, float))]
            if vals:
                stats[p] = {"mean":round(sum(vals)/len(vals),4),
                            "min": round(min(vals),4),
                            "max": round(max(vals),4)}
        result[st["id"]] = {"name": st["name"], "stats": stats}
    return jsonify(result)


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")


def _chat_openai(messages):
    resp = client.chat.completions.create(
        model="gpt-4o-mini", messages=messages, max_tokens=700, temperature=0.7)
    return resp.choices[0].message.content, "openai/gpt-4o-mini"


def _chat_groq(messages):
    from openai import OpenAI as _OAI
    groq_client = _OAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile", messages=messages, max_tokens=700, temperature=0.7)
    return resp.choices[0].message.content, "groq/llama-3.3-70b"


def _chat_ollama(messages):
    import urllib.request as _ur
    models_resp = _ur.urlopen("http://localhost:11434/api/tags", timeout=3)
    models = json.loads(models_resp.read()).get("models", [])
    if not models:
        return "Ollama is running but has no models installed. Run: ollama pull llama3.2", "ollama/none"
    model_name = next(
        (m["name"] for m in models if any(x in m["name"] for x in ["llama3","llama2","mistral","gemma"])),
        models[0]["name"]
    )
    payload = json.dumps({"model": model_name, "messages": messages, "stream": False,
                          "options": {"temperature": 0.7, "num_predict": 700}}).encode()
    req = _ur.Request("http://localhost:11434/api/chat", data=payload, method="POST",
                      headers={"Content-Type": "application/json"})
    result = json.loads(_ur.urlopen(req, timeout=120).read())
    return result["message"]["content"], f"ollama/{model_name}"


@app.route("/api/chat", methods=["POST"])
@app.route("/api/chat/local", methods=["POST"])  # keep old route working
def api_chat():
    data     = request.get_json(force=True)
    history  = data.get("history", [])
    message  = data.get("message", "").strip()
    provider = data.get("provider", "auto")   # openai | groq | ollama | auto
    if not message:
        return jsonify({"error": "Empty message"}), 400

    today     = date.today()
    ctx_lines = []
    for st in STATIONS:
        r = generate_daily_reading(st["id"], today)
        ctx_lines.append(f"  Danube/{st['name']} (km {st['km']}): WQI={r['wqi']}, DO={r['dissolved_oxygen']} mg/L, NO3-N={r['nitrate_n']} mg/L, EC={r['electrical_conductance']} uS/cm, Temp={r['temperature']}C")
    for st in MISS_STATIONS:
        r = generate_daily_reading(st["id"], today)
        ctx_lines.append(f"  Mississippi/{st['name']} (km {st['km']}): WQI={r['wqi']}, DO={r['dissolved_oxygen']} mg/L, NO3-N={r['nitrate_n']} mg/L")
    live_ctx = f"\n[Live sensor snapshot - {today.isoformat()}]\n" + "\n".join(ctx_lines) + "\n"

    messages = [{"role": "system", "content": SYSTEM_PROMPT + live_ctx}]
    for h in history[-10:]:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": message})

    # Explicit provider selection
    if provider == "openai":
        try:
            answer, backend = _chat_openai(messages)
        except Exception as e:
            answer, backend = f"OpenAI error: {str(e)[:120]}", "openai/error"
    elif provider == "groq":
        try:
            answer, backend = _chat_groq(messages)
        except Exception as e:
            answer, backend = f"Groq error: {str(e)[:120]}", "groq/error"
    elif provider == "ollama":
        try:
            answer, backend = _chat_ollama(messages)
        except OSError:
            answer, backend = "Ollama is not running. Start it with: ollama serve", "ollama/offline"
        except Exception as e:
            answer, backend = f"Ollama error: {str(e)[:120]}", "ollama/error"
    else:
        # Auto: OpenAI → Groq → Ollama
        for fn, name in [(_chat_openai, "openai"), (_chat_groq, "groq"), (_chat_ollama, "ollama")]:
            try:
                answer, backend = fn(messages)
                break
            except Exception:
                continue
        else:
            answer, backend = "All AI backends unavailable.", "none"

    return jsonify({"reply": answer, "backend": backend})


@app.route("/api/govt_alerts")
def api_govt_alerts():
    river    = request.args.get("river", "danube")
    stations = MISS_STATIONS if river == "mississippi" else STATIONS
    inds     = MISS_INDUSTRIES if river == "mississippi" else INDUSTRIES
    today    = date.today()

    readings = [generate_daily_reading(st["id"], today) for st in stations]
    readings.sort(key=lambda x: x["pollution_index"], reverse=True)
    critical = [r for r in readings if r["pollution_index"] > 50]
    top_inds = [i for i in inds if i["severity"] in ("critical", "high")]

    river_name = "Mississippi River (USA)" if river == "mississippi" else "Danube River - Serbian Stretch"
    r_lines = "\n".join([
        f"  - {r['station_name']}: PI={r['pollution_index']}, WQI={r['wqi']}, "
        f"DO={r['dissolved_oxygen']} mg/L, NO3={r['nitrate_n']} mg/L, "
        f"TP={r['total_phosphorus']} mg/L, EC={r['electrical_conductance']} uS/cm, BOD={r['oxygen_demand']} mg/L"
        for r in readings
    ])
    i_lines = "\n".join([
        f"  - {i['name']} ({i['type']}): severity={i['severity']}, "
        f"WQI impact=-{i['wqi_impact']}, pollutants: {', '.join(i.get('pollutants',[]))}"
        for i in top_inds
    ])

    prompt = f"""You are a senior government environmental advisor. Generate a formal Ministry of Environment briefing note for the {river_name} based on today's ({today.isoformat()}) monitoring data.

CURRENT STATION READINGS:
{r_lines}

KNOWN INDUSTRIAL POLLUTION SOURCES (critical/high severity):
{i_lines}

Write a structured briefing note with these exact sections:

## EXECUTIVE SUMMARY
(2-3 sentences: overall water quality status and whether emergency action is required)

## CRITICAL CONCERNS
(bullet list: stations exceeding safe thresholds, with specific parameter values and EU/EPA standards violated)

## ROOT CAUSES & INDUSTRIAL LINKAGES
(bullet list: link each pollution source to observed parameter deviations at downstream stations)

## RECOMMENDED GOVERNMENT ACTIONS
(numbered list of 5-7 specific, actionable enforcement/policy measures with deadlines)

## PRIORITY MONITORING SCHEDULE
(list: station/parameter combinations needing increased sampling frequency)

Tone: formal, urgent, evidence-based. Suitable for a Cabinet Environment Committee briefing."""

    sys_msg = "You are a senior environmental policy advisor for a national Ministry of Environment."
    gov_messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]

    report, backend_used = "[AI service unavailable — all backends failed]", "none"

    # 1. OpenAI
    try:
        print("  [Govt Advisory] Using OpenAI")
        resp = client.chat.completions.create(
            model="gpt-4o-mini", messages=gov_messages, max_tokens=1200, temperature=0.4)
        report, backend_used = resp.choices[0].message.content, "openai/gpt-4o-mini"
    except Exception as e:
        if "insufficient_quota" in str(e) or "429" in str(e):
            print("  [Govt Advisory] OpenAI quota exceeded — falling back to Groq")
        else:
            print(f"  [Govt Advisory] OpenAI failed ({e.__class__.__name__}) — falling back to Groq")

        # 2. Groq
        if not report.startswith("[AI"):
            pass  # already succeeded
        else:
            try:
                from openai import OpenAI as _OAI
                print("  [Govt Advisory] Using Groq")
                gc = _OAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
                resp = gc.chat.completions.create(
                    model="llama-3.3-70b-versatile", messages=gov_messages, max_tokens=1200, temperature=0.4)
                report, backend_used = resp.choices[0].message.content, "groq/llama-3.3-70b"
            except Exception as e2:
                print(f"  [Govt Advisory] Groq failed ({e2.__class__.__name__}) — falling back to Ollama")

                # 3. Ollama
                try:
                    import urllib.request as _ur
                    print("  [Govt Advisory] Using Ollama")
                    models_resp = _ur.urlopen("http://localhost:11434/api/tags", timeout=3)
                    models = json.loads(models_resp.read()).get("models", [])
                    if models:
                        model_name = next(
                            (m["name"] for m in models if any(x in m["name"] for x in ["llama3","llama2","mistral","gemma"])),
                            models[0]["name"]
                        )
                        payload = json.dumps({"model": model_name, "messages": gov_messages, "stream": False,
                                              "options": {"temperature": 0.4, "num_predict": 1200}}).encode()
                        req = _ur.Request("http://localhost:11434/api/chat", data=payload, method="POST",
                                          headers={"Content-Type": "application/json"})
                        result = json.loads(_ur.urlopen(req, timeout=120).read())
                        report, backend_used = result["message"]["content"], f"ollama/{model_name}"
                except Exception as e3:
                    report = f"[All AI backends failed. Last error: {str(e3)[:120]}]"

    return jsonify({
        "date": today.isoformat(),
        "river": river_name,
        "report": report,
        "backend": backend_used,
        "critical_count": len(critical),
        "station_readings": readings,
    })


@app.route("/api/comparison")
def api_comparison():
    """Historical measured vs model-predicted for the same dates (Danube only - has real ICPDR data)."""
    station_id = request.args.get("station", "SRB00003")
    start_str  = request.args.get("start", "2018-01-01")
    end_str    = request.args.get("end",   "2023-12-31")
    param      = request.args.get("param", "dissolved_oxygen")

    try:
        start = date.fromisoformat(start_str)
        end   = date.fromisoformat(end_str)
    except ValueError:
        return jsonify({"error": "Invalid date format"}), 400

    if (end - start).days > 2190:
        end = date(start.year + 6, start.month, start.day)

    historical, predicted = [], []
    cur = start
    while cur <= end:
        key = (station_id, cur.isoformat())
        row = _REAL_IDX.get(key)
        if row is not None and pd.notna(row.get(param)):
            hist_val = round(float(row[param]), 4)
            historical.append({"date": cur.isoformat(), "value": hist_val})
            pred = ENGINE.predict(station_id, cur)
            pv = pred.get(param)
            if pv is not None:
                bounds = PARAM_BOUNDS.get(param, (0, 9999))
                predicted.append({"date": cur.isoformat(),
                                   "value": round(float(np.clip(pv, *bounds)), 4)})
        cur += timedelta(days=1)

    st = next((s for s in STATIONS if s["id"] == station_id), None)
    return jsonify({
        "station_id":   station_id,
        "station_name": st["name"] if st else station_id,
        "param":        param,
        "historical":   historical,
        "predicted":    predicted,
    })


ANOMALY_DIR = os.path.join(BASE_DIR, "..", "anomaly_reports", "danube_ctgan_run")

@app.route("/api/anomalies/summary")
def api_anomaly_summary():
    """Return anomaly summary JSON from the last detector run."""
    summary_path = os.path.join(ANOMALY_DIR, "anomaly_summary.json")
    if not os.path.exists(summary_path):
        return jsonify({"error": "No anomaly summary found. Run anomaly_detector.py first."}), 404
    with open(summary_path) as f:
        return jsonify(json.load(f))


@app.route("/api/anomalies/station")
def api_anomaly_station():
    """Return per-station anomaly events CSV as JSON."""
    station_id = request.args.get("station", "SRB00003")
    csv_path = os.path.join(ANOMALY_DIR, f"{station_id}_anomalies.csv")
    if not os.path.exists(csv_path):
        return jsonify({"error": f"No anomaly file for {station_id}"}), 404
    df = pd.read_csv(csv_path)
    return jsonify({
        "station_id": station_id,
        "count": len(df),
        "events": df.to_dict(orient="records"),
    })


if __name__ == "__main__":
    print(f"Danube stations:      {len(STATIONS)}")
    print(f"Mississippi stations: {len(MISS_STATIONS)}")
    print(f"Danube industries:    {len(INDUSTRIES)}")
    print(f"Real data rows:       {len(_DF)}")
    app.run(debug=True, port=5050)

"""
llm_attributor.py
──────────────────
Uses GPT-4o-mini to attribute detected anomalies to probable pollution sources.
Reads anomaly reports + station/industry data and generates:
  - Per-station attribution analysis
  - Likely industrial/agricultural source identification
  - Recommended investigation targets

Usage:
    python llm_attributor.py
    python llm_attributor.py --run-detector   (runs anomaly_detector.py first)
    python llm_attributor.py --anomaly-dir anomaly_reports/danube_ctgan_run
"""

import os, sys, json, argparse, subprocess, warnings
import pandas as pd
import numpy as np
from datetime import date

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DASH_DATA   = os.path.join(BASE_DIR, "dashboard", "data")
DEFAULT_DIR = os.path.join(BASE_DIR, "anomaly_reports", "danube_ctgan_run")

OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")
GROQ_KEY   = os.environ.get("GROQ_API_KEY", "")

STATION_CONTEXT = {
    "SRB00001": "Bezdan — entry into Serbia from Hungary. Predominantly agricultural Vojvodina plain upstream. DTD irrigation canal. Minimal industry.",
    "SRB00040": "Bogojevo — receives DTD canal agricultural drainage. Heavy fertilizer use (Vojvodina corn/wheat). Elevated NO3 expected.",
    "SRB00002": "Novi Sad — NIS Refinery (major), municipal wastewater (~290,000 people), pharmaceutical industry (Hemofarm vicinity). Elevated BOD/hydrocarbons expected.",
    "SRB00041": "Stari Slankamen — Tisa river confluence. Cumulative Hungarian/Serbian agricultural inputs. Intermediate station.",
    "SRB00003": "Zemun/Belgrade — Belgrade city (1.6M people, inadequate WWTP), HIP Petrohemija Pancevo (petrochemicals), HIP Azotara (nitrogen fertilizers), NIS Rafinerija Pancevo (oil refinery). Highest TP/BOD.",
    "SRB00005": "Banatska Palanka — downstream of Belgrade-Pancevo-Smederevo cluster. Hesteel Serbia (steel, EC+metals), Elixir Prahovo (fertilizers). Elevated EC/metals.",
    "SRB00006": "Tekija/Iron Gates — Djerdap reservoir (hydroelectric dam). Seasonal stratification affects DO. Accumulation of upstream contaminants. Last Serbian station.",
}

INDUSTRIES_CONTEXT = """Known industrial sources (Serbian Danube, 2012-2023):
1. HIP Petrohemija Pancevo (petrochemicals) — BOD/DO depletion, phenols, km ~1156
2. HIP Azotara Pancevo (nitrogen fertilizers) — NO3-N elevation, ammonia spikes, km ~1155
3. NIS Rafinerija Pancevo (oil refinery) — hydrocarbons, BOD, TPH, km ~1153
4. Hesteel Serbia Smederevo (steel plant) — EC elevation, heavy metals (Zn,Mn,Fe), km ~1116
5. NIS Novi Sad Refinery — hydrocarbons, oil sheen, BOD, km ~1254
6. Belgrade Municipal WWTP (inadequate) — TP, NO3, BOD, pathogens, km ~1170
7. Vojvodina Agriculture (diffuse) — NO3-N, TP, pesticides via DTD canal
8. Elixir Group Prahovo (fertilizers) — NO3-N, EC, km ~1038
"""

def load_anomalies(anomaly_dir: str) -> dict:
    all_data = {}
    for fname in os.listdir(anomaly_dir):
        if not fname.endswith("_anomalies.csv"):
            continue
        sid = fname.replace("_anomalies.csv","")
        df  = pd.read_csv(os.path.join(anomaly_dir, fname), parse_dates=["date"])
        # Top critical/high severity
        top = df[df["severity"].isin(["CRITICAL","HIGH"])].sort_values("date").head(20)
        if top.empty:
            top = df.head(10)
        all_data[sid] = top.to_dict(orient="records")
    return all_data


def build_attribution_prompt(station_id: str, anomalies: list) -> str:
    ctx = STATION_CONTEXT.get(station_id, f"Station {station_id}")

    # Summarise anomaly patterns
    if anomalies:
        param_counts = {}
        for a in anomalies:
            p = a.get("param","unknown")
            param_counts[p] = param_counts.get(p, 0) + 1
        param_summary = ", ".join(f"{p}({n}x)" for p,n in sorted(param_counts.items(), key=lambda x: -x[1]))

        dates = sorted(set(str(a.get("date",""))[:10] for a in anomalies if a.get("date")))
        date_range = f"{dates[0]} to {dates[-1]}" if len(dates) > 1 else (dates[0] if dates else "unknown")

        sample_anomalies = "\n".join([
            f"  {str(a.get('date',''))[:10]}  {a.get('param',''):<28}  val={a.get('value','')}  severity={a.get('severity','')}  method={a.get('method','')}"
            for a in anomalies[:12]
        ])
    else:
        param_summary = "No significant anomalies detected"
        date_range    = "N/A"
        sample_anomalies = "(no anomalies)"

    prompt = f"""You are an expert environmental forensics analyst specialising in river pollution attribution.

STATION: {ctx}

DETECTED ANOMALIES ({date_range}):
Parameters most affected: {param_summary}

Sample anomaly events:
{sample_anomalies}

KNOWN INDUSTRIAL SOURCES IN THE REGION:
{INDUSTRIES_CONTEXT}

Based on the anomaly patterns, provide a structured attribution analysis:

## MOST PROBABLE POLLUTION SOURCES
(ranked by likelihood, with reasoning based on parameter signatures)

## PARAMETER SIGNATURES ANALYSIS
(explain what each anomalous parameter tells us about the pollution type)

## TEMPORAL PATTERNS
(any seasonal or event-driven patterns suggesting specific source types)

## RECOMMENDED INVESTIGATION ACTIONS
(specific, actionable: which facilities to inspect, what samples to collect, when)

## UNCERTAINTY & ALTERNATIVE EXPLANATIONS
(natural causes, upstream influences, data artefacts to rule out)

Be specific about parameter values and source types. 3-5 sentences per section."""

    return prompt


SYSTEM_PROMPT = "You are an expert environmental forensics analyst for the Danube River basin."


def _call_openai_compatible(api_key: str, base_url: str, model: str, prompt: str) -> str:
    """Call any OpenAI-compatible API (OpenAI, Groq, etc.)."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=900, temperature=0.4,
    )
    return resp.choices[0].message.content


def _call_ollama(prompt: str) -> str:
    """Call local Ollama server — no API key needed."""
    import urllib.request, json as _json
    models_resp = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
    models = _json.loads(models_resp.read()).get("models", [])
    if not models:
        raise RuntimeError("No Ollama models installed. Run: ollama pull llama3.2")
    model_name = next(
        (m["name"] for m in models if any(x in m["name"] for x in ["llama3","llama2","mistral","gemma"])),
        models[0]["name"]
    )
    payload = _json.dumps({
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.4, "num_predict": 900},
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=payload, method="POST",
        headers={"Content-Type": "application/json"},
    )
    result = _json.loads(urllib.request.urlopen(req, timeout=120).read())
    print(f"      Using Ollama backend ({model_name})")
    return result["message"]["content"]


def attribute_with_llm(station_id: str, anomalies: list) -> str:
    prompt = build_attribution_prompt(station_id, anomalies)

    # 1. OpenAI (if key present)
    if OPENAI_KEY and not OPENAI_KEY.startswith("sk-proj-WTi93"):  # skip known-bad key
        try:
            print("      Using OpenAI backend")
            return _call_openai_compatible(OPENAI_KEY, "https://api.openai.com/v1", "gpt-4o-mini", prompt)
        except Exception as e:
            err = str(e)
            if "insufficient_quota" in err or "429" in err:
                print("      OpenAI quota exceeded — falling back to Groq")
            else:
                print(f"      OpenAI failed ({e.__class__.__name__}) — falling back to Groq")

    # 2. Groq (free tier, fast, OpenAI-compatible)
    if GROQ_KEY:
        try:
            print("      Using Groq backend")
            return _call_openai_compatible(
                GROQ_KEY, "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", prompt
            )
        except Exception as e:
            print(f"      Groq failed ({e.__class__.__name__}) — falling back to Ollama")

    # 3. Ollama (local, fully offline)
    try:
        return _call_ollama(prompt)
    except Exception as e:
        return f"[LLM attribution unavailable — all backends failed. Last error: {e.__class__.__name__}: {str(e)[:120]}]"


def main():
    parser = argparse.ArgumentParser(description="LLM pollution attribution")
    parser.add_argument("--run-detector",  action="store_true", help="Run anomaly_detector.py first")
    parser.add_argument("--anomaly-dir",   type=str, default=DEFAULT_DIR)
    args = parser.parse_args()

    if args.run_detector:
        print("[STEP 0] Running anomaly detector first...")
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "anomaly_detector.py"),
                        "--output-dir", os.path.relpath(args.anomaly_dir, BASE_DIR)], check=True)

    anomaly_dir = os.path.join(BASE_DIR, args.anomaly_dir) if not os.path.isabs(args.anomaly_dir) else args.anomaly_dir
    out_dir     = anomaly_dir  # save attributions alongside anomaly reports

    print("=" * 60)
    print("  AquaWatch Danube — LLM Pollution Attribution")
    print(f"  Reading from: {anomaly_dir}")
    print(f"  Run date: {date.today()}")
    print("=" * 60)

    if not os.path.exists(anomaly_dir):
        print(f"ERROR: {anomaly_dir} not found. Run anomaly_detector.py first.")
        sys.exit(1)

    anomaly_data = load_anomalies(anomaly_dir)
    all_attr     = {}

    for sid, anomalies in anomaly_data.items():
        print(f"\n  Attributing {sid} ({len(anomalies)} anomaly events)...")
        attribution = attribute_with_llm(sid, anomalies)
        all_attr[sid] = attribution

        # Save per-station
        txt_path = os.path.join(out_dir, f"{sid}_attribution.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"POLLUTION ATTRIBUTION REPORT\n")
            f.write(f"Station: {STATION_CONTEXT.get(sid, sid)}\n")
            f.write(f"Date: {date.today()}\n")
            f.write("=" * 60 + "\n\n")
            f.write(attribution)
        print(f"    Saved: {sid}_attribution.txt")
        print()
        # Print excerpt
        lines = attribution.split("\n")
        for line in lines[:8]:
            print(f"    {line}")
        if len(lines) > 8:
            print(f"    ... (+{len(lines)-8} more lines in file)")

    # Master attribution report
    master_path = os.path.join(out_dir, "MASTER_ATTRIBUTION_REPORT.txt")
    with open(master_path, "w", encoding="utf-8") as f:
        f.write("AQUAWATCH DANUBE — MASTER POLLUTION ATTRIBUTION REPORT\n")
        f.write(f"Generated: {date.today()}\n")
        f.write("=" * 70 + "\n\n")
        for sid, attr in all_attr.items():
            f.write(f"\n{'='*70}\n")
            f.write(f"STATION: {STATION_CONTEXT.get(sid, sid)}\n")
            f.write(f"{'='*70}\n")
            f.write(attr + "\n")

    print(f"\n[DONE] Master report: {master_path}")
    print("[OK] LLM attribution complete.")


if __name__ == "__main__":
    main()

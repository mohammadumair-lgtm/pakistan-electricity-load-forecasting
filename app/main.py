"""Forecast API + dashboard (historical demo, clearly labelled).

Author: Muhammad Umair Naveed

Run from the repository root:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/ for the dashboard.

The bundled data ends 30 April 2020, so this is a historical demo over
2015-2020 dates — never a live forecast. ``GET /forecast?date=YYYY-MM-DD``
returns the 24 day-ahead hourly predictions with conformalised P10/P90
bands, plus the actual load where it exists, from the saved LightGBM
models in ``models/``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import build_features, load_merged  # noqa: E402

app = FastAPI(title="Pakistan Electricity Load Forecasting — Muhammad Umair Naveed")

_state: dict = {}


def _load_state():
    if _state:
        return _state
    contract = json.loads((ROOT / "models" / "feature_columns.json").read_text())
    df, cols = build_features(load_merged(str(ROOT)), "day_ahead")
    assert cols == contract["day_ahead_features"]
    _state.update(
        df=df, cols=cols, correction=contract["conformal_correction_mw"],
        point=lgb.Booster(model_file=str(ROOT / "models" / "lightgbm_day_ahead.txt")),
        p10=lgb.Booster(model_file=str(ROOT / "models" / "lightgbm_quantile_10.txt")),
        p90=lgb.Booster(model_file=str(ROOT / "models" / "lightgbm_quantile_90.txt")),
    )
    return _state


@app.get("/health")
def health():
    state = _load_state()
    return {"status": "ok", "author": "Muhammad Umair Naveed",
            "demo": "historical", "data_start": str(state["df"]["timestamp"].min()),
            "data_end": str(state["df"]["timestamp"].max())}


@app.get("/forecast")
def forecast(date: str = Query(..., description="YYYY-MM-DD within 2015-01-15..2020-04-30")):
    state = _load_state()
    try:
        day = pd.Timestamp(date).normalize()
    except Exception:
        raise HTTPException(status_code=422, detail="date must be YYYY-MM-DD")
    rows = state["df"][state["df"]["timestamp"].dt.normalize() == day]
    if len(rows) != 24 or rows[state["cols"]].isna().any().any():
        raise HTTPException(
            status_code=404,
            detail="No complete feature rows for that date. The historical demo "
                   "covers 2015-01-15 to 2020-04-30 (lag warm-up excluded).")
    X = rows[state["cols"]]
    # Saved models predict the correction to yesterday's same-hour load.
    anchor = rows["load_lag_24"].to_numpy()
    point = anchor + state["point"].predict(X)
    lower = anchor + state["p10"].predict(X) - state["correction"]
    upper = anchor + state["p90"].predict(X) + state["correction"]
    hours = [{
        "timestamp": str(ts), "hour": int(ts.hour),
        "forecast_mw": round(float(point[i]), 1),
        "p10_mw": round(float(lower[i]), 1), "p90_mw": round(float(upper[i]), 1),
        "actual_mw": None if pd.isna(rows["load_mw"].iloc[i])
        else round(float(rows["load_mw"].iloc[i]), 1),
    } for i, ts in enumerate(rows["timestamp"])]
    peak = max(hours, key=lambda h: h["forecast_mw"])
    return {"date": str(day.date()), "author": "Muhammad Umair Naveed",
            "demo": "historical (data ends 2020-04-30)",
            "peak_forecast": peak, "hours": hours}


DASHBOARD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Pakistan Electricity Load Forecasting — Muhammad Umair Naveed</title>
<style>body{font-family:system-ui,sans-serif;margin:2rem auto;max-width:900px;padding:0 1rem}
canvas{width:100%;height:340px;border:1px solid #ccc} .note{color:#555}</style></head>
<body><h1>Pakistan Electricity Load Forecasting</h1>
<p><strong>Author: Muhammad Umair Naveed.</strong> Day-ahead hourly forecast with
P10–P90 uncertainty band. <span class="note">Historical demo — bundled NTDC data
ends 30 April 2020; this is not a live forecast. NTDC load excludes K-Electric
(Karachi). Weather: Open-Meteo ERA5, CC BY 4.0.</span></p>
<label>Date <input type="date" id="date" value="2020-04-15" min="2015-01-15" max="2020-04-30"></label>
<button id="go">Forecast</button> <span id="peak"></span>
<canvas id="chart" width="880" height="340"></canvas>
<script>
async function draw(){
  const d=document.getElementById('date').value;
  const r=await fetch('/forecast?date='+d); const data=await r.json();
  if(!r.ok){document.getElementById('peak').textContent=data.detail;return;}
  document.getElementById('peak').textContent=
    'Peak forecast '+data.peak_forecast.forecast_mw.toLocaleString()+' MW at '+
    String(data.peak_forecast.hour).padStart(2,'0')+':00';
  const c=document.getElementById('chart'),x=c.getContext('2d');
  const vals=data.hours.flatMap(h=>[h.p10_mw,h.p90_mw,h.actual_mw||0]);
  const lo=Math.min(...vals)*0.95, hi=Math.max(...vals)*1.03;
  const px=i=>40+i*(c.width-60)/23, py=v=>c.height-30-(v-lo)/(hi-lo)*(c.height-60);
  x.clearRect(0,0,c.width,c.height);
  x.beginPath(); data.hours.forEach((h,i)=>i?x.lineTo(px(i),py(h.p90_mw)):x.moveTo(px(i),py(h.p90_mw)));
  [...data.hours].reverse().forEach((h,j)=>x.lineTo(px(23-j),py(h.p10_mw)));
  x.closePath(); x.fillStyle='rgba(11,110,79,0.18)'; x.fill();
  const line=(key,color)=>{x.beginPath();data.hours.forEach((h,i)=>{
    if(h[key]==null)return; i?x.lineTo(px(i),py(h[key])):x.moveTo(px(i),py(h[key]));});
    x.strokeStyle=color;x.lineWidth=2;x.stroke();};
  line('forecast_mw','#0b6e4f'); line('actual_mw','#b3541e');
  x.fillStyle='#333'; x.fillText('Forecast (green) vs actual (orange), band = P10-P90',40,18);
  x.fillText(hi.toFixed(0)+' MW',2,py(hi)+4); x.fillText(lo.toFixed(0)+' MW',2,py(lo)+4);
}
document.getElementById('go').onclick=draw; draw();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD

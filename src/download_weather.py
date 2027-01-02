"""Download hourly weather for 8 Pakistani cities from Open-Meteo.

Author: Muhammad Umair Naveed
Date: 2 January 2027

Source: Open-Meteo Historical Weather API (ERA5 reanalysis),
https://open-meteo.com/en/docs/historical-weather-api
Licence: CC BY 4.0 -- attribution to Open-Meteo / ERA5 (Copernicus)
is given in README.md and reports/2027-01-02-weather-data.md.
Free, no API key. Raw JSON responses are cached per city in
``data/raw/weather/`` and are never re-downloaded while the cache
exists (delete a cache file to force a refresh).

Outputs:
* ``data/raw/weather/<city>.json``        -- untouched API responses
* ``data/processed/weather_hourly.csv``    -- one row per hour, aligned
  1:1 with ``data/processed/load_hourly_clean.csv`` timestamps, with
  per-city temperature/humidity plus three national aggregates:
  population-weighted, equal-weighted, and population-weighted
  excluding Karachi.

Why three aggregates? The NTDC load series excludes K-Electric
(Karachi), so a population weighting that includes Karachi -- the
largest city -- may misrepresent the weather driving the observed
load. All three versions are kept so the ablation stage can measure
which weighting actually forecasts best instead of assuming.

City weights are approximate 2017-census city populations (millions),
used only as relative weights; exact census precision does not change
the weighted series materially, and the equal-weight series bounds
the sensitivity. Standard library only.
"""

import csv
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_WEATHER_DIR = os.path.join(BASE_DIR, "data", "raw", "weather")
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "weather_hourly.csv")
LOAD_PATH = os.path.join(BASE_DIR, "data", "processed", "load_hourly_clean.csv")

API_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2015-01-01"
END_DATE = "2020-04-30"  # matches the cleaned load grid exactly
HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "dew_point_2m",
]

# name, latitude, longitude, approx. 2017 census city population (millions)
CITIES = [
    ("lahore", 31.5497, 74.3436, 11.13),
    ("karachi", 24.8607, 67.0011, 14.91),
    ("islamabad", 33.7294, 73.0931, 1.01),
    ("faisalabad", 31.4504, 73.1350, 3.20),
    ("multan", 30.1575, 71.5249, 1.87),
    ("peshawar", 34.0151, 71.5805, 1.97),
    ("quetta", 30.1798, 66.9750, 1.00),
    ("rawalpindi", 33.5651, 73.0169, 2.10),
]

# Plausible physical ranges used only to flag, never to delete.
RANGES = {
    "temperature_2m": (-20.0, 55.0),
    "relative_humidity_2m": (0.0, 100.0),
    "apparent_temperature": (-25.0, 60.0),
    "dew_point_2m": (-30.0, 35.0),
}


def city_url(latitude, longitude):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "Asia/Karachi",
    }
    return API_URL + "?" + urllib.parse.urlencode(params)


def fetch_city(name, latitude, longitude, retries=4):
    """Return parsed JSON for one city, from cache if present."""
    os.makedirs(RAW_WEATHER_DIR, exist_ok=True)
    cache_path = os.path.join(RAW_WEATHER_DIR, name + ".json")
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            return json.load(fh), True
    url = city_url(latitude, longitude)
    last_error = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "pakistan-load-forecasting-research"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
            data = json.loads(payload.decode("utf-8"))
            if "hourly" not in data or "time" not in data["hourly"]:
                raise ValueError("Unexpected API response: %s" % str(data)[:200])
            with open(cache_path, "wb") as fh:
                fh.write(payload)
            return data, False
        except Exception as exc:  # retry with backoff, then give up loudly
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 5)
    raise RuntimeError("Download failed for %s: %s" % (name, last_error))


def expected_timestamps():
    start = datetime(2015, 1, 1)
    end = datetime(2020, 4, 30, 23)
    stamps, current = [], start
    while current <= end:
        stamps.append(current.strftime("%Y-%m-%d %H:%M:%S"))
        current += timedelta(hours=1)
    return stamps


def weighted_mean(values, weights):
    """Weighted mean ignoring None values; None if all missing."""
    total, weight_sum = 0.0, 0.0
    for value, weight in zip(values, weights):
        if value is not None:
            total += value * weight
            weight_sum += weight
    if weight_sum == 0:
        return None
    return total / weight_sum


def build_rows(city_data):
    """Merge per-city hourly dicts into aligned rows + integrity summary.

    ``city_data`` maps city name -> API JSON dict. Pure function so the
    merging/weighting logic is unit-testable without the network.
    """
    stamps = expected_timestamps()
    index = {stamp: i for i, stamp in enumerate(stamps)}
    per_city = {}
    summary = {}
    for name, _lat, _lon, _pop in CITIES:
        hourly = city_data[name]["hourly"]
        times = hourly["time"]
        series = {var: [None] * len(stamps) for var in HOURLY_VARS}
        seen = set()
        duplicates = 0
        for pos, raw_time in enumerate(times):
            stamp = raw_time.replace("T", " ") + ":00"
            if stamp not in index:
                continue
            if stamp in seen:
                duplicates += 1
                continue
            seen.add(stamp)
            for var in HOURLY_VARS:
                series[var][index[stamp]] = hourly[var][pos]
        per_city[name] = series
        city_summary = {"hours_returned": len(times), "duplicates": duplicates}
        for var in HOURLY_VARS:
            values = [v for v in series[var] if v is not None]
            low, high = RANGES[var]
            city_summary[var] = {
                "missing": len(stamps) - len(values),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "out_of_range": sum(1 for v in values if v < low or v > high),
            }
        summary[name] = city_summary

    populations = [pop for _n, _la, _lo, pop in CITIES]
    names = [name for name, _la, _lo, _p in CITIES]
    rows = []
    for i, stamp in enumerate(stamps):
        row = {"timestamp": stamp}
        for name in names:
            row[name + "_temperature_c"] = per_city[name]["temperature_2m"][i]
            row[name + "_humidity_pct"] = per_city[name]["relative_humidity_2m"][i]
        for var, suffix in (
            ("temperature_2m", "temperature_c"),
            ("relative_humidity_2m", "humidity_pct"),
            ("apparent_temperature", "apparent_temperature_c"),
            ("dew_point_2m", "dew_point_c"),
        ):
            values = [per_city[name][var][i] for name in names]
            row["weighted_" + suffix] = weighted_mean(values, populations)
            row["equal_weight_" + suffix] = weighted_mean(
                values, [1.0] * len(values)
            )
            no_karachi_values = [
                v for n, v in zip(names, values) if n != "karachi"
            ]
            no_karachi_weights = [
                p for n, p in zip(names, populations) if n != "karachi"
            ]
            row["weighted_no_karachi_" + suffix] = weighted_mean(
                no_karachi_values, no_karachi_weights
            )
        rows.append(row)
    return rows, summary


def check_alignment(rows):
    """Compare weather timestamps 1:1 with the cleaned load file."""
    if not os.path.exists(LOAD_PATH):
        return "load file not found, alignment not checked"
    with open(LOAD_PATH, newline="", encoding="utf-8") as fh:
        load_stamps = [r["timestamp"] for r in csv.DictReader(fh)]
    weather_stamps = [r["timestamp"] for r in rows]
    if load_stamps == weather_stamps:
        return "exact 1:1 match with load_hourly_clean.csv (%d hours)" % len(rows)
    return "MISMATCH: load %d hours vs weather %d hours" % (
        len(load_stamps),
        len(weather_stamps),
    )


def main():
    city_data = {}
    for name, latitude, longitude, _pop in CITIES:
        data, from_cache = fetch_city(name, latitude, longitude)
        city_data[name] = data
        print("%s: %s" % (name, "cache" if from_cache else "downloaded"))
    rows, summary = build_rows(city_data)
    fieldnames = list(rows[0].keys())
    os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
    with open(PROCESSED_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: ("" if value is None else
                          "%.2f" % value if isinstance(value, float) else value)
                    for key, value in row.items()
                }
            )
    print("Wrote %s (%d rows)" % (PROCESSED_PATH, len(rows)))
    print("Alignment:", check_alignment(rows))
    for name, _la, _lo, _p in CITIES:
        s = summary[name]
        print(
            "%s: returned=%d duplicates=%d temp missing=%d range=%.1f..%.1f "
            "humidity missing=%d out_of_range(temp)=%d"
            % (
                name,
                s["hours_returned"],
                s["duplicates"],
                s["temperature_2m"]["missing"],
                s["temperature_2m"]["min"],
                s["temperature_2m"]["max"],
                s["relative_humidity_2m"]["missing"],
                s["temperature_2m"]["out_of_range"],
            )
        )
    return rows, summary


if __name__ == "__main__":
    main()

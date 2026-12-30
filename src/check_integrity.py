"""Integrity checks for the NTDC hourly load series.

Author: Muhammad Umair Naveed
Created: 30 December 2026

Data format (verified from the real file): DATE (DD/MM/YYYY), HOUR (1-24),
SYSLOAD (MW, thousands separators). Timestamp = DATE + (HOUR-1) hours.
Reports row count, time range, duplicates, hourly gaps, missing loads,
load range, and anomalies. Standard library only.
"""
import csv, pathlib, sys
from collections import Counter
from datetime import datetime, timedelta

PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" / "NTDC_2015_2020.csv"

def main() -> int:
    if not PATH.exists():
        print(f"Missing file: {PATH}")
        print("Run src/download_data.py first.")
        return 1
    with PATH.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)
    print(f"Columns: {cols}")
    print(f"Rows: {len(rows)}")
    stamps, loads, bad_ts, missing_load, anomalies = [], [], 0, 0, []
    for i, r in enumerate(rows):
        try:
            d = datetime.strptime(str(r.get("DATE", "")).strip(), "%d/%m/%Y")
            ts = d + timedelta(hours=int(r.get("HOUR")) - 1)
            if d.year < 2015 or d.year > 2020:
                anomalies.append(f"row {i}: out-of-range date {r}")
            else:
                stamps.append(ts)
        except (ValueError, TypeError):
            bad_ts += 1
        v = str(r.get("SYSLOAD", "")).strip().replace(",", "")
        if not v:
            missing_load += 1
        else:
            try:
                loads.append(float(v))
            except ValueError:
                missing_load += 1
    dup = sum(v - 1 for v in Counter(stamps).values() if v > 1)
    uniq = sorted(set(stamps))
    gaps = [(a, b, (b - a).total_seconds() / 3600) for a, b in zip(uniq, uniq[1:]) if b - a != timedelta(hours=1)]
    missing_hours = sum(int(h) - 1 for _, _, h in gaps)
    print(f"Parsed timestamps: {len(stamps)} (unparseable: {bad_ts}, out-of-range anomalies: {len(anomalies)})")
    for a in anomalies:
        print(f"  anomaly {a}")
    print(f"Range: {uniq[0]} to {uniq[-1]}")
    print(f"Unique timestamps: {len(uniq)}")
    print(f"Duplicate timestamps: {dup}")
    print(f"Non-hourly gaps: {len(gaps)} (missing hours inside span: {missing_hours})")
    for a, b, h in gaps[:10]:
        print(f"  gap {a} -> {b} ({h:.0f}h)")
    print(f"Missing/non-numeric load values: {missing_load}")
    if loads:
        print(f"Load MW: min={min(loads):.1f} max={max(loads):.1f} mean={sum(loads)/len(loads):.1f}")
    print("Published dataset claim: 46,944 hours, 2015-01-01 to 2020-04-30.")
    print(f"Actual rows: {len(rows)}; actual span ends {uniq[-1]} (includes 2020-05-01).")
    return 0

if __name__ == "__main__":
    sys.exit(main())

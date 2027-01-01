"""Clean the raw NTDC hourly load file into a continuous hourly series.

Author: Muhammad Umair Naveed
Date: 1 January 2027

Implements exactly the rules fixed in
``reports/2026-12-31-cleaning-design.md``:

* keep the analysis window 2015-01-01 00:00 to 2020-04-30 23:00
  (Asia/Karachi wall-clock, no daylight saving in this period) and drop
  the trailing placeholder rows outside it, including the corrupted
  31/12/1904 row;
* resolve duplicate timestamps by their mean, flagging them and keeping
  the disagreement as ``duplicate_spread_mw``;
* linearly interpolate short gaps (<= 3 missing hours) and flag them;
  leave long gaps missing -- a full invented day would fabricate a
  daily profile;
* flag, but never delete, outlier hours: collapse/blackout hours below
  3,000 MW and single-hour spikes exceeding both neighbours by more
  than 4,000 MW (the latter also ``is_spike_suspect``).

Standard library only, so the cleaning step runs anywhere Python does.
Interpolated and spike-suspect hours are excluded as training /
evaluation targets in the modelling stage; they stay in the file, with
flags, for provenance.
"""

import csv
import os
from collections import defaultdict
from datetime import datetime, timedelta

WINDOW_START = datetime(2015, 1, 1, 0, 0)
WINDOW_END = datetime(2020, 4, 30, 23, 0)
MAX_INTERPOLATE_HOURS = 3
LOW_LOAD_THRESHOLD_MW = 3000.0
SPIKE_JUMP_MW = 4000.0

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "NTDC_2015_2020.csv")
PROCESSED_PATH = os.path.join(
    BASE_DIR, "data", "processed", "load_hourly_clean.csv"
)

FIELDNAMES = [
    "timestamp",
    "load_mw",
    "is_interpolated",
    "is_missing",
    "was_duplicate",
    "duplicate_spread_mw",
    "is_outlier_flagged",
    "is_spike_suspect",
]


def parse_timestamp(date_str, hour):
    """DATE is DD/MM/YYYY and HOUR is 1-24; HOUR 24 means 23:00."""
    day = datetime.strptime(date_str.strip(), "%d/%m/%Y")
    hour = int(hour)
    if not 1 <= hour <= 24:
        raise ValueError("HOUR must be 1-24, got %r" % (hour,))
    return day + timedelta(hours=hour - 1)


def parse_load(value):
    """Return the load in MW as a float, or None for an empty cell."""
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    return float(text)


def clean_rows(rows, start=WINDOW_START, end=WINDOW_END):
    """Clean raw row dicts (DATE/HOUR/SYSLOAD) onto an hourly grid.

    Returns ``(records, summary)`` where each record is a dict with the
    processed-data schema from the cleaning design, and ``summary``
    counts every row dropped, changed, interpolated or flagged.
    """
    rows = list(rows)
    grouped = defaultdict(list)
    placeholder_dropped = 0
    for row in rows:
        stamp = parse_timestamp(row["DATE"], row["HOUR"])
        if not start <= stamp <= end:
            placeholder_dropped += 1
            continue
        grouped[stamp].append(parse_load(row["SYSLOAD"]))

    grid_hours = int((end - start).total_seconds() // 3600) + 1
    records = []
    for offset in range(grid_hours):
        stamp = start + timedelta(hours=offset)
        values = [v for v in grouped.get(stamp, []) if v is not None]
        records.append(
            {
                "timestamp": stamp,
                "load_mw": (sum(values) / len(values)) if values else None,
                "is_interpolated": 0,
                "is_missing": 0,
                "was_duplicate": 1 if len(grouped.get(stamp, [])) > 1 else 0,
                "duplicate_spread_mw": (
                    (max(values) - min(values)) if len(values) > 1 else 0.0
                ),
                "is_outlier_flagged": 0,
                "is_spike_suspect": 0,
            }
        )

    # Gaps: interpolate short runs bounded by observed hours; leave the
    # rest missing. No filling across the window edges.
    index = 0
    while index < len(records):
        if records[index]["load_mw"] is not None:
            index += 1
            continue
        run_start = index
        while index < len(records) and records[index]["load_mw"] is None:
            index += 1
        run = records[run_start:index]
        before = records[run_start - 1] if run_start > 0 else None
        after = records[index] if index < len(records) else None
        if (
            before is not None
            and after is not None
            and len(run) <= MAX_INTERPOLATE_HOURS
        ):
            step = (after["load_mw"] - before["load_mw"]) / (len(run) + 1)
            for position, record in enumerate(run, start=1):
                record["load_mw"] = before["load_mw"] + step * position
                record["is_interpolated"] = 1
        else:
            for record in run:
                record["is_missing"] = 1

    # Outliers: flag, never delete. Blackout/collapse hours are real
    # grid events; a single-hour spike is a suspected data error.
    for position, record in enumerate(records):
        load = record["load_mw"]
        if load is None:
            continue
        if load < LOW_LOAD_THRESHOLD_MW:
            record["is_outlier_flagged"] = 1
        previous = records[position - 1]["load_mw"] if position > 0 else None
        following = (
            records[position + 1]["load_mw"]
            if position + 1 < len(records)
            else None
        )
        if (
            previous is not None
            and following is not None
            and load - previous > SPIKE_JUMP_MW
            and load - following > SPIKE_JUMP_MW
        ):
            record["is_outlier_flagged"] = 1
            record["is_spike_suspect"] = 1

    summary = {
        "rows_in": len(rows),
        "placeholder_rows_dropped": placeholder_dropped,
        "grid_hours": len(records),
        "observed_hours": sum(
            1
            for r in records
            if r["load_mw"] is not None and not r["is_interpolated"]
        ),
        "duplicates_resolved": sum(r["was_duplicate"] for r in records),
        "hours_interpolated": sum(r["is_interpolated"] for r in records),
        "hours_left_missing": sum(r["is_missing"] for r in records),
        "outliers_flagged": sum(r["is_outlier_flagged"] for r in records),
        "spike_suspects": sum(r["is_spike_suspect"] for r in records),
        "window_start": start,
        "window_end": end,
    }
    return records, summary


def write_processed(records, path=PROCESSED_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "timestamp": record["timestamp"].strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "load_mw": (
                        ""
                        if record["load_mw"] is None
                        else "%.2f" % record["load_mw"]
                    ),
                    "is_interpolated": record["is_interpolated"],
                    "is_missing": record["is_missing"],
                    "was_duplicate": record["was_duplicate"],
                    "duplicate_spread_mw": "%.2f"
                    % record["duplicate_spread_mw"],
                    "is_outlier_flagged": record["is_outlier_flagged"],
                    "is_spike_suspect": record["is_spike_suspect"],
                }
            )


def main(raw_path=RAW_PATH, processed_path=PROCESSED_PATH):
    with open(raw_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    records, summary = clean_rows(rows)
    write_processed(records, processed_path)
    print("NTDC load cleaning summary (Muhammad Umair Naveed)")
    print("  rows in:                  %d" % summary["rows_in"])
    print(
        "  placeholder rows dropped: %d"
        % summary["placeholder_rows_dropped"]
    )
    print(
        "  window:                   %s to %s"
        % (summary["window_start"], summary["window_end"])
    )
    print("  grid hours out:           %d" % summary["grid_hours"])
    print("  observed hours:           %d" % summary["observed_hours"])
    print(
        "  duplicates resolved:      %d" % summary["duplicates_resolved"]
    )
    print(
        "  hours interpolated:       %d" % summary["hours_interpolated"]
    )
    print(
        "  hours left missing:       %d" % summary["hours_left_missing"]
    )
    print("  outliers flagged:         %d" % summary["outliers_flagged"])
    print("  spike suspects:           %d" % summary["spike_suspects"])
    print("  written:                  %s" % processed_path)
    return summary


if __name__ == "__main__":
    main()

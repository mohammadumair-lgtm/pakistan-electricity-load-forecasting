# Data Cleaning Design — NTDC Hourly Load

**Author:** Muhammad Umair Naveed
**Date:** 31 December 2026
**Project:** Pakistan Electricity Load Forecasting
**Status:** Design fixed before implementation. No data has been changed yet;
`src/clean_load.py` is implemented next, against exactly these rules.

> © 2026 Muhammad Umair Naveed. Reuse requires written permission and clear,
> visible credit — see `LICENSE`. NTDC load data itself is CC0 1.0
> (Zenodo record 24023127).

## 1. What the raw file actually contains (evidence)

From `reports/2026-12-30-integrity-check.txt`, plus the duplicate/gap/outlier
inspection done today on the same raw file
(`data/raw/NTDC_2015_2020.csv`, SHA-256 in README):

| Fact | Value |
|---|---|
| Rows in file | 46,632 |
| Columns | `DATE` (DD/MM/YYYY), `HOUR` (1–24), `SYSLOAD` (MW, thousands separators) |
| Timestamp rule | `DATE + (HOUR − 1) hours`, Asia/Karachi wall-clock |
| First timestamp | 2015-01-01 00:00 |
| Last timestamp with a real load value | 2020-04-30 23:00 |
| Trailing placeholder rows | 24 rows after 2020-04-30 23:00 with empty `SYSLOAD`: one corrupted `31/12/1904, HOUR 1` row, then `01/05/2020` HOUR 2–24 |
| Duplicate timestamps | 51 timestamps appear twice (51 extra rows); only 3 pairs have identical values, 48 pairs differ |
| Missing hours inside the span | 172 hours in 50 gaps: 38 gaps of 1 h, 7 gaps of 2 h, 5 gaps of 24 h (a full day each) |
| Empty load values inside the real span | 2 isolated hours: 2018-02-25 20:00 and 2019-06-25 23:00 |
| Load range | min 473 MW, max 24,786 MW, mean ≈ 12,773 MW |
| Very low values (< 3,000 MW) | 17 hours, all inside multi-hour collapse-and-recovery episodes (see §5) |

The published description (46,944 hours, 2015-01-01 to 2020-04-30) does not
match the file. The cleaning pipeline therefore trusts the file, documents
every deviation, and never silently "repairs" the series into the published
claim.

## 2. Analysis window

- **Keep:** 2015-01-01 00:00 → 2020-04-30 23:00 Asia/Karachi, a continuous
  hourly grid of **46,728 hours**.
- **Drop:** the 24 trailing placeholder rows (the corrupted 1904 row and the
  empty 2020-05-01 rows). They carry no load value and sit outside the
  documented period; keeping them would add a fake empty day to the test
  period. The drop is counted in the cleaning summary.
- Timestamps are stored as naive Asia/Karachi wall-clock
  (`YYYY-MM-DD HH:MM:SS`). Pakistan does not observe daylight saving time in
  this period, so no ambiguous/nonexistent local hours arise.

## 3. Duplicate timestamps — take the mean, keep the evidence

51 timestamps appear twice. Evidence check today: in the 48 pairs whose
values differ, neither the first nor the second value is systematically
closer to the neighbouring hours (first closer in 26 cases, second in 22,
judged against the midpoint of the previous and next hour). There is
therefore no honest basis for "keep first" or "keep last".

**Rule:** average the duplicate values into one `load_mw`, set
`was_duplicate = 1`, and record the disagreement in `duplicate_spread_mw`
(max − min of the pair; 0 for the 3 identical pairs). A later sensitivity
run can exclude duplicated hours as training targets and check whether
results move.

## 4. Gaps and empty loads — interpolate short, never invent long

- **Short gaps (≤ 3 missing hours):** linear interpolation between the
  bounding observed hours, flagged `is_interpolated = 1`. This covers the
  38 one-hour and 7 two-hour gaps (52 hours) and the 2 isolated empty-load
  hours, which are treated the same way. Interpolated hours may serve as
  lag/rolling *features* but are excluded as training/evaluation *targets*,
  so no model is ever scored against a value we invented.
- **Long gaps (the five 24-hour gaps, 120 hours):** left missing
  (`load_mw` empty, `is_missing = 1`). A full invented day would fabricate
  a daily profile. Training rows whose lag window crosses a long gap are
  dropped by the feature builder's documented warm-up/NaN rule, and the
  gap dates are listed in the cleaning report. (Notable: 2016-02-29, the
  leap day, is one of the missing days — the pipeline must not assume
  calendar completeness.)
- No forward-fill, no backward-fill, no filling across the window edges.

## 5. Outliers — flag, do not delete; blackouts are real

- The 17 hours below 3,000 MW are **not** single-point errors. They sit in
  multi-hour episodes with a sharp collapse and a gradual recovery — e.g.
  2015-01-24 23:00 → 2015-01-25 07:00 (637 → 473 → 754 → … → 3,493 MW),
  2015-01-08 05:00–12:00, 2016-01-15 09:00–15:00 and 2016-01-21
  15:00–20:00. That shape is consistent with real grid-collapse/blackout
  events, which are part of Pakistan's load reality. **Rule:** keep these
  values, flag the episode hours `is_outlier_flagged = 1`, and run a
  sensitivity check later (train with vs without flagged hours as targets).
  Deleting them would teach the model a grid that never fails.
- One value does look like a data error: **24,786 MW at 2016-07-30 00:00**,
  a single midnight spike between 15,852 MW (23:00) and 14,688 MW (01:00);
  the next-highest value in the whole series is 22,696 MW. **Rule:** flag
  it `is_outlier_flagged = 1` and additionally set `is_spike_suspect = 1`;
  keep the value in the cleaned file (provenance), but exclude
  spike-suspect hours as training/evaluation targets in the main runs, with
  the sensitivity run reporting the difference.
- Flagging rule to implement (documented, deterministic): an hour is
  outlier-flagged if `load_mw < 3,000` (collapse episodes) or it is a
  single-hour spike exceeding both neighbours by more than 4,000 MW.
  Thresholds are stated here so they cannot drift silently later; any
  change requires a dated note.

## 6. Processed-data schema

`data/processed/load_hourly_clean.csv`, one row per hour on the continuous
grid (46,728 rows), columns:

| Column | Type | Meaning |
|---|---|---|
| `timestamp` | datetime | Asia/Karachi wall-clock hour start |
| `load_mw` | float, may be empty | Cleaned load in MW (empty only inside long gaps) |
| `is_interpolated` | 0/1 | Value came from short-gap interpolation |
| `is_missing` | 0/1 | Hour lies in a long gap; no value invented |
| `was_duplicate` | 0/1 | Timestamp appeared twice in the raw file (mean taken) |
| `duplicate_spread_mw` | float | Max − min of the duplicate pair (0 if not duplicated) |
| `is_outlier_flagged` | 0/1 | Collapse-episode hour or spike suspect (value kept) |
| `is_spike_suspect` | 0/1 | Single-hour spike; excluded as a target in main runs |

## 7. Acceptance checks for the implementation

The cleaning script must print (and the cleaning report must record):
rows in/out, placeholder rows dropped, duplicates resolved, hours
interpolated, hours left missing, outliers flagged, spike suspects, and
the final grid size. Unit tests must cover: timestamp parsing including
HOUR 24 → 23:00, the corrupted-row drop, duplicate averaging + spread,
interpolation stopping at the 3-hour limit, long gaps staying missing,
flag correctness on the known episodes above, and no timestamp outside
2015-01-01 00:00 → 2020-04-30 23:00.

## 8. What this design deliberately does not do

- It does not force the series to match the published 46,944-hour claim.
- It does not remove blackout hours to make the series look smooth.
- It does not fill full missing days.
- It does not use weather or calendar information to "correct" load values;
  those enter only as model features later, so cleaning stays independent
  of the features whose value the ablations will measure.

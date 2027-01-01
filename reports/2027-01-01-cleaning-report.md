# Load Cleaning Report — NTDC Hourly Load

**Author:** Muhammad Umair Naveed
**Date:** 1 January 2027
**Project:** Pakistan Electricity Load Forecasting
**Implements:** `reports/2026-12-31-cleaning-design.md` exactly, in
`src/clean_load.py` (standard library only).

> © 2027 Muhammad Umair Naveed. Reuse requires written permission and clear,
> visible credit — see `LICENSE`. NTDC load data itself is CC0 1.0
> (Zenodo record 24023127).

## What was run

```bash
python src/clean_load.py
python -m unittest discover -s tests -v   # 21 tests, all pass
```

Input: `data/raw/NTDC_2015_2020.csv` (unchanged).
Output: `data/processed/load_hourly_clean.csv`,
SHA-256 `f56fedffc4087dafb897a253f7db01ce6bfb442d20941b893a90e6cad49090fb`.

## Before / after counts (executed, not estimated)

| Measure | Count |
|---|---|
| Rows in raw file | 46,632 |
| Placeholder rows dropped (corrupted 31/12/1904 row + empty 2020-05-01 rows) | 24 |
| Analysis window | 2015-01-01 00:00 → 2020-04-30 23:00 (Asia/Karachi) |
| Continuous hourly grid out | 46,728 hours |
| Observed hours (real values, duplicates averaged) | 46,555 |
| Duplicate timestamps resolved by mean (`was_duplicate`) | 51 (max spread 3,489 MW, 2019-10-03 00:00) |
| Short-gap hours linearly interpolated (`is_interpolated`) | 53 |
| Long-gap hours left missing (`is_missing`) | 120 (five 24-hour gaps) |
| Outlier hours flagged, values kept (`is_outlier_flagged`) | 18 |
| Spike suspects (`is_spike_suspect`) | 1 |
| Cleaned load range / mean | 473–24,786 MW / ≈12,774 MW |

Check: 46,555 observed + 53 interpolated + 120 missing = 46,728 grid hours.

## The five long gaps left missing

Each is 24 hours; no value was invented for any of them:

- 2015-06-05 08:00 → 2015-06-06 07:00
- 2016-02-29 00:00 → 2016-02-29 23:00 (the leap day is absent from the raw file)
- 2016-06-05 08:00 → 2016-06-06 07:00
- 2017-06-05 08:00 → 2017-06-06 07:00
- 2018-06-05 08:00 → 2018-06-06 07:00

## Outliers: flagged, not deleted

- 17 hours below 3,000 MW sit inside multi-hour collapse-and-recovery
  episodes (e.g. 2015-01-25 00:00 at 473 MW). These are consistent with
  real grid-collapse/blackout events, so the values stay in the series
  with `is_outlier_flagged = 1`.
- 1 spike suspect: 24,786 MW at 2016-07-30 00:00, between 15,852 MW and
  14,688 MW — the single-hour jump rule (> 4,000 MW above both
  neighbours) from the design. Value kept for provenance;
  `is_spike_suspect = 1` excludes it as a training/evaluation target in
  the main modelling runs.

## One correction to yesterday's design note

The cleaning design (31 Dec 2026) counted 172 absent hours in 50 gaps
(38 one-hour gaps) plus 2 empty-load hours, which would have meant 54
interpolated hours. Executing the pipeline against the file shows
171 absent hours (37 one-hour gaps) plus the same 2 empty-load hours:
173 hours with no observed value, of which 53 are in short gaps and
were interpolated, and 120 are in the five long gaps. The design note
overcounted by one one-hour gap; the rules themselves are unchanged,
and the executed counts above are the ones the tests assert.

## What this means for modelling

- Interpolated hours may be used as lag/rolling *features* but never as
  training/evaluation *targets* — no model is scored against an invented
  value.
- Spike-suspect hours are excluded as targets in the main runs; a
  sensitivity run will report the difference.
- Training rows whose lag window crosses a long gap are dropped by the
  feature builder's documented NaN rule.
- The series still excludes K-Electric (Karachi) and Gilgit-Baltistan:
  it is national-grid supplied load, not total Pakistan demand.

## Tests

14 new tests in `tests/test_clean_load.py` (timestamp parsing incl.
HOUR 24 → 23:00, corrupted-row drop, duplicate mean + spread,
interpolation stopping at the 3-hour limit, empty-load handling, long
gaps staying missing, collapse/spike flag correctness, and the real
file's end-to-end counts) plus the 7 raw-data contract tests:
**21 tests, all passing** on 1 January 2027.

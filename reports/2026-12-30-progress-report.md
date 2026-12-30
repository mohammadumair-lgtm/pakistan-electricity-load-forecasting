# Progress Report — 30 December 2026

**Author:** Muhammad Umair Naveed
**Project:** Pakistan Electricity Load Forecasting

## Done
- Project scope, data sources, benchmark, and evaluation design documented.
- Repository created: https://github.com/mohammadumair-lgtm/pakistan-electricity-load-forecasting
- NTDC data downloaded from Zenodo record 24023127 and saved as
  `data/raw/NTDC_2015_2020.csv` (1.1 MB,
  SHA-256 `82d8dc58b89da9fd7be04f0e4b9bc84e592895feb54bbf5ab7fd261f766bec39`).
- Integrity checker (`src/check_integrity.py`) fixed for the real file
  format `DATE` (DD/MM/YYYY), `HOUR` (1-24), `SYSLOAD` (MW) and run on
  the real data. Full output: `reports/2026-12-30-integrity-check.txt`.
- `LICENSE` added: credit/watermark requirement — reuse needs written
  permission and visible credit to Muhammad Umair Naveed. NTDC data
  itself remains CC0 under its original terms.

## Integrity results (executed 30 December 2026)
- Columns: `DATE`, `HOUR`, `SYSLOAD`
- Rows: **46,632** (published claim was 46,944 — actual file differs)
- Range: 2015-01-01 00:00 to **2020-05-01 23:00** (includes 1 May 2020)
- Unique timestamps: 46,580; duplicate timestamps: **51**
- Non-hourly gaps: **50**, totalling **172 missing hours** inside the span
  (largest: 25-hour gaps, e.g. 2015-06-05 07:00 to 2015-06-06 08:00)
- Missing/non-numeric load values: **26**
- Load: min **473 MW** (25/01/2015 hour 1 — likely outage/data error,
  to be handled in cleaning), max **24,786 MW** (30/07/2016 hour 1),
  mean **12,773.4 MW**
- Anomaly: 1 row dated **31/12/1904** with empty load (row 46608) —
  clearly a corrupted timestamp, to be dropped in cleaning.

## Honest notes
The real file does not match the published 46,944-row description, and
it contains duplicates, gaps, missing values, and one corrupted date.
None of this is hidden: cleaning rules will be documented and tested
before any modelling, and results will state exactly what was dropped
or imputed. The NTDC series also excludes K-Electric (Karachi) and
Gilgit-Baltistan.

## Next
1. Cleaning pipeline: drop corrupted row, resolve 51 duplicates,
   reindex to a continuous hourly grid, document gap/missing handling.
2. Weather download for 8 cities from Open-Meteo.
3. Calendar/Ramadan feature table.

---
© 2026 Muhammad Umair Naveed — credit required, see `LICENSE`.

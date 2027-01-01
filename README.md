# Pakistan Electricity Load Forecasting

**Author:** Muhammad Umair Naveed
**Started:** 30 December 2026
**Status:** Research project in progress — NTDC data downloaded and integrity-checked on 30 December 2026; cleaning rules designed on 31 December 2026 and implemented on 1 January 2027 (`src/clean_load.py`, report in `reports/2027-01-01-cleaning-report.md`)

Day-ahead (next 24 hours, hourly) forecasting of Pakistan's national electricity demand (MW), to support generation planning and load-shedding decisions. Peak-hour accuracy is treated as a first-class metric, not an afterthought.

## Why this project
Short-term load forecasting (STLF) decides how much generation to schedule. In Pakistan, where supply is tight and load-shedding is a lived reality, a forecast that is wrong at the evening peak is wrong where it matters most. This project builds an open, reproducible forecasting pipeline and measures — honestly — how much weather, calendar (including Ramadan/Eid), and lag features actually help.

## Data
| Source | What | Period | Licence |
|---|---|---|---|
| NTDC hourly national load (Zenodo record 24023127) | Hourly supplied load, MW | 2015-01-01 to 2020-04-30 (46,728-hour grid after cleaning) | CC0 1.0 |
| Open-Meteo Historical API (ERA5) | Hourly temperature/humidity, 8 cities | Same period | CC BY 4.0 |
| Pakistan calendar (built in this repo) | Holidays, Ramadan/Eid, cyclic time | 2015-2020 | — |

**Cleaned series (1 January 2027):** `data/processed/load_hourly_clean.csv` is a continuous hourly grid of 46,728 hours (2015-01-01 00:00 to 2020-04-30 23:00, Asia/Karachi): 46,555 observed hours, 51 duplicate timestamps averaged and flagged, 53 short-gap hours interpolated and flagged, 120 hours in five 24-hour gaps left missing, 18 outlier hours flagged but kept (17 blackout/collapse hours below 3,000 MW and one 24,786 MW spike suspect). Every changed or removed value is counted in `reports/2027-01-01-cleaning-report.md`; interpolated and spike-suspect hours are never used as training/evaluation targets.

**Known limitation, stated up front:** the NTDC series excludes K-Electric (Karachi) and Gilgit-Baltistan. It is the national grid supplied load, not total Pakistan demand. Results will be reported with that scope.

## Method (planned)
Seasonal-naive and Ridge baselines → Random Forest → LightGBM/XGBoost → LSTM/TCN → ensemble, plus quantile/conformal uncertainty bands. Strictly time-based splits (train 2015-2018, validation 2019, test Jan-Apr 2020), no shuffling, leakage-safe lag/rolling features. Metrics: MAPE, MAE, RMSE, peak-hour MAPE. Ablations for weather, Ramadan/calendar, and lags.

**Published benchmark on this dataset:** Ullah et al. (2023), PeerJ Computer Science 9:e1487 — single-step MAPE 2.38%, multi-step MAPE 3.72%. This project aims to match or beat it with a fully open pipeline, and will report whatever the executed results show.

## Repository layout
- `PROJECT_PLAN.md` — detailed day-by-day project plan: daily tasks, deliverables, acceptance criteria and commit messages for the full 18 working days
- `src/` — download, integrity-check, feature and model code
- `reports/` — dated research notes and progress reports
- `results/` — metrics tables from executed runs
- `data/processed/load_hourly_clean.csv` — cleaned continuous hourly series with quality flags (see cleaning report)
- `data/raw/NTDC_2015_2020.csv` — NTDC hourly load (CC0, Zenodo 24023127), SHA-256 `82d8dc58b89da9fd7be04f0e4b9bc84e592895feb54bbf5ab7fd261f766bec39`
- `LICENSE` — credit/watermark requirement: reuse needs permission and visible credit to Muhammad Umair Naveed

## Reproduce the data step
```bash
python src/download_data.py
python src/check_integrity.py
python src/clean_load.py
python -m unittest discover -s tests -v
```

## Research log
Dated notes are in `reports/`, starting with `reports/2026-12-30-research-notes.md`.

## Credit
© 2026–2027 Muhammad Umair Naveed. Reuse requires written permission and visible credit — see `LICENSE`. Third-party data keeps its original licence (NTDC CC0, Open-Meteo CC BY 4.0).

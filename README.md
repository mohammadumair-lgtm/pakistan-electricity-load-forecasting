# Pakistan Electricity Load Forecasting

**Author:** Muhammad Umair Naveed
**Started:** 30 December 2026 · **Completed:** 2 January 2027
**Status:** Complete — full pipeline, model ladder, uncertainty bands, ablations, forecast API/dashboard and research paper (`paper/paper.md`, `paper/paper.pdf`)

Day-ahead (next 24 hours, hourly) forecasting of Pakistan's national-grid electricity load (MW), built to support generation planning and load-shedding decisions. Peak-hour accuracy is a first-class metric, not an afterthought: a forecast that is wrong at the evening peak is wrong where it matters most.

## Headline results (executed, in `results/`)

Day-ahead, test period Jan-Apr 2020 (train 2015-2018, validation 2019, strictly time-based):

| Model | MAPE | MAE (MW) | Peak-hour MAPE |
|---|---|---|---|
| LightGBM | 3.90% | 387 | 3.09% |
| Ensemble stacking (Ridge on val) | 3.95% | 393 | 3.40% |
| LightGBM per-horizon | 3.95% | 391 | 3.01% |
| Ensemble average (5 models) | 4.18% | 411 | 3.74% |
| MLP ensemble (deep) | 4.42% | 432 | 3.25% |
| Seasonal naive (lag 24h) | 4.52% | 455 | 3.91% |
| Ridge | 4.57% | 448 | 3.43% |
| Random Forest | 4.78% | 472 | 4.86% |
| LSTM (NumPy) | 4.81% | 475 | 4.20% |
| XGBoost | 5.03% | 496 | 5.23% |
| Seasonal naive (lag 168h) | 8.16% | 845 | 6.63% |

- One-step-ahead best: **LightGBM, 2.29% MAPE** on the same test period. Published benchmark on this dataset: Ullah et al. (2023), *PeerJ Computer Science* 9:e1487 — single-step MAPE 2.38%, multi-step 3.72% (different split/protocol, so a reference point, not a like-for-like score).
- Uncertainty: conformalised P10-P90 bands cover **90.9%** of test hours (nominal 80%, mean width 1829 MW). Over-coverage is reported honestly in the paper — test errors are smaller than 2019 calibration errors.
- Ablations (`results/ablations.csv`): removing weather or load lags hurts on both splits; calendar/Ramadan features help on the full 2019 validation year but not on the Jan-Apr 2020 test window, which contains almost no Ramadan/Eid days.
- Key modelling choice: tabular models learn the **correction to yesterday's same-hour load** (anchor), not the raw level — tree ensembles cannot extrapolate load growth beyond training years. LightGBM uses an MAE objective, selected on validation.

## Data

| Source | What | Period | Licence |
|---|---|---|---|
| NTDC hourly national load (Zenodo record 24023127) | Hourly supplied load, MW | 2015-01-01 to 2020-04-30 (46,728-hour cleaned grid) | CC0 1.0 |
| Open-Meteo Historical API (ERA5) | Hourly temperature/humidity, 8 cities | Same period, aligned 1:1, 0 missing | CC BY 4.0 |
| Pakistan calendar (built in this repo) | Public holidays, Ramadan, Eid spans + shoulders, Ashura | 2015-2020, observed dates | — |

**Known limitations, stated up front:** the NTDC series excludes K-Electric (Karachi) and Gilgit-Baltistan — it is national-grid supplied load, not total Pakistan demand, and supplied load can be capped by load-shedding. Weather at the target hour is observed ERA5 used as a proxy for a weather forecast. Data ends April 2020 (test period includes COVID-19 onset); retrain on current data before any operational use. Cleaning provenance: 46,555 observed hours, 51 duplicates averaged, 53 hours interpolated, 120 left missing, 18 outliers flagged and kept — see `reports/2027-01-01-cleaning-report.md`.

## Repository layout

- `PROJECT_PLAN.md` — original day-by-day plan (completed in compressed form on 2 Jan 2027; deviations noted in `reports/2027-01-02-final-report.md`)
- `src/` — download, integrity, cleaning, weather, calendar, features, evaluation, EDA, training (`train_all.py`), figures; `src/models/lstm_numpy.py` — dependency-free NumPy LSTM
- `app/main.py` — FastAPI forecast service + dashboard (historical demo, labelled)
- `models/` — saved LightGBM boosters (point + quantile) and feature contract for the API
- `results/` — every metrics/ablation/uncertainty table from executed runs
- `figures/` — watermarked plots (regenerable: `python src/eda.py && python src/make_figures.py`)
- `notebooks/eda_load_profiles.ipynb` — executed EDA notebook
- `paper/` — research paper source, Markdown and PDF, generated from `results/` only
- `reports/` — dated research notes and progress/final reports
- `tests/` — 35 unit tests (cleaning, calendar, features/leakage, metrics, API)
- `LICENSE` — reuse requires written permission and visible credit to Muhammad Umair Naveed

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py            # clean -> weather -> calendar -> EDA -> train -> figures -> paper
python -m unittest discover -s tests -v
uvicorn app.main:app --reload   # dashboard at http://127.0.0.1:8000/ (historical demo)
```

## Credit

© 2026-2027 Muhammad Umair Naveed. Reuse requires written permission and visible credit — see `LICENSE`. Third-party data keeps its original licence (NTDC CC0, Open-Meteo CC BY 4.0).

# Final report — Pakistan Electricity Load Forecasting

**Author:** Muhammad Umair Naveed
**Date:** 2 January 2027
**Repository:** https://github.com/mohammadumair-lgtm/pakistan-electricity-load-forecasting

> © 2027 Muhammad Umair Naveed — Pakistan Electricity Load Forecasting.
> NTDC load data CC0 1.0 (Zenodo 24023127); weather Open-Meteo/ERA5 CC BY 4.0.

## What was built

The full project, completed on 2 January 2027 in compressed form (the
original 18-day plan in `PROJECT_PLAN.md` was accelerated at the author's
instruction; every planned deliverable exists, with the deviations below):

- Cleaning pipeline with quality flags (46,728-hour grid) and weather
  pipeline (8 cities, ERA5, three national aggregates, exact 1:1 alignment).
- Pakistan calendar 2015-2020: fixed holidays, Ramadan, Eid spans with
  shoulder flags, Ashura, Eid Milad-un-Nabi (observed dates).
- Executed EDA notebook, watermarked figures, descriptive calendar effects.
- Leakage-safe feature module; day-ahead and one-step framings; strictly
  time-based splits (train 2015-2018, validation 2019, test Jan-Apr 2020).
- Model ladder: seasonal-naive, Ridge, Random Forest, LightGBM (MAE
  objective, validation-selected), XGBoost, MLP ensemble, per-horizon
  LightGBM, NumPy LSTM, average + stacking ensembles.
- Quantile LightGBM with conformal calibration; ablations (weather,
  calendar, lags, weather weighting); per-horizon and monthly errors;
  worst-day analysis.
- FastAPI forecast service + dashboard (historical demo, labelled), saved
  model boosters, 35 passing unit tests, pinned requirements, `run_all.py`.
- Research paper (`paper/paper.md` / `paper/paper.pdf`) generated from
  `results/` only, with verified references.

## Headline results

- Day-ahead test MAPE: LightGBM **3.90%** (MAE 387 MW, peak-hour MAPE
  3.09%) vs seasonal-naive 4.52%; per-horizon LightGBM 3.95% with the best
  peak-hour MAPE (3.01%); MLP ensemble 4.42%; NumPy LSTM 4.81%.
- One-step test MAPE: LightGBM **2.29%**, against the published
  single-step benchmark of 2.38% (Ullah et al. 2023, different protocol).
- Conformalised P10-P90 coverage on test: 90.9% (nominal 80%) — honest
  over-coverage, discussed in the paper.
- Ablations: weather and lags matter on both splits; calendar features
  help in 2019 (full Ramadan/Eids) but not in the Jan-Apr 2020 test
  window (almost no Ramadan/Eid days).

## Deviations from the original plan, honestly

- Timeline compressed from 18 working days to completion on 2 January 2027.
- No TCN: the deep-learning comparison is the NumPy LSTM plus MLP
  ensemble. A tuned TCN/PyTorch model remains future work.
- Figures and the paper PDF are binary; they are regenerable from code
  (`src/eda.py`, `src/make_figures.py`, `paper/build_paper.py`) if a given
  upload route cannot carry binaries.
- The processed weather CSV (7.3 MB) exceeds the single-file upload limit
  of the publishing route used; it is published split by year in
  `data/processed/weather_by_year/` and regenerable from the cached raw
  weather JSONs via `src/download_weather.py`.

## Limitations

K-Electric exclusion, data ending April 2020, ERA5-as-forecast proxy, and
load-shedding censoring — all stated in README and paper. Retrain on
current ISMO/NTDC data before operational use.

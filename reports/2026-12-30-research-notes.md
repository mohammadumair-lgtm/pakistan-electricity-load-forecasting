# Research Notes — 30 December 2026

**Author:** Muhammad Umair Naveed
**Project:** Pakistan Electricity Load Forecasting

## Decision
This is a multi-week research project with daily commits, ending in a research paper draft. It replaces a series of small daily projects that were not credible enough.

## Data sources identified
1. **NTDC hourly national load, 2015-01-01 to 2020-04-30 (46,944 hourly samples).**
   CC0 copy on Zenodo, record 24023127, file `NTDC_2015_2020.csv`.
   Excludes K-Electric/Karachi and Gilgit-Baltistan — limitation to state in every report.
2. **Open-Meteo Historical Weather API (ERA5 reanalysis), CC BY 4.0, no key.**
   Hourly temperature/humidity for Lahore, Karachi, Islamabad, Faisalabad, Multan, Peshawar, Quetta, Rawalpindi; population-weighted national temperature to be built and sensitivity-checked against equal weighting.
3. **Calendar features built in-repo:** Pakistan public holidays, Ramadan/Eid dates, cyclic hour/day encodings. Ramadan demand retiming is a Pakistan-specific research angle.

## Benchmark to beat
Ullah et al. (2023), *Multi-horizon short-term load forecasting using hybrid of LSTM and modified split convolution*, PeerJ CS 9:e1487, DOI 10.7717/peerj-cs.1487.
NTDC dataset: single-step MAPE 2.38% (MAE 244.22 MW, RMSE 322.90 MW); multi-step MAPE 3.72% (MAE 372.62 MW, RMSE 500.98 MW).

## Evaluation design (fixed before modelling)
- Time-based split only: train 2015-2018, validation 2019, test Jan-Apr 2020.
- COVID onset (Mar-Apr 2020) treated as a distribution-shift analysis, not hidden.
- Metrics: MAPE, MAE, RMSE, peak-hour MAPE, peak magnitude error, breakdowns by season/month/hour.
- Ablations: no weather, no calendar/Ramadan, no lags, single-city vs weighted weather.

## Next steps
Download and integrity-check the load series, build the weather pipeline, then EDA on daily/weekly/annual profiles and temperature-load relationship.

---
© 2026 Muhammad Umair Naveed — credit required, see `LICENSE`.

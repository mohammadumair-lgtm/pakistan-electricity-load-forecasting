# Day-Ahead Electricity Load Forecasting for Pakistan's National Grid: Gradient Boosting, Deep Learning, and Calendar-Weather Effects with Uncertainty Quantification

**Muhammad Umair Naveed** — January 2027
Code and data pipeline: https://github.com/mohammadumair-lgtm/pakistan-electricity-load-forecasting
© 2027 Muhammad Umair Naveed. Reuse requires written permission and visible credit (see LICENSE).
Third-party data keeps its own licence: NTDC load CC0 1.0; Open-Meteo/ERA5 weather CC BY 4.0.

## Abstract

We forecast Pakistan's national-grid hourly electricity load 24 hours ahead
using only information available at the forecast origin, and measure — by
controlled ablation, not assumption — how much weather, Pakistan-specific
calendar effects (Ramadan, Eid, public holidays) and load-history features
each contribute. On 46,728 hours of cleaned NTDC load (2015-2020, excluding
K-Electric/Karachi) merged with ERA5 weather for eight cities, with strictly
time-based splits (train 2015-2018, validation 2019, test January-April
2020), the best day-ahead model (LightGBM) reaches **3.90% MAPE**
on the test period (MAE 387 MW, peak-hour MAPE
3.09%), against 4.52% for the seasonal-naive
baseline. One-step-ahead, the best model (LightGBM) reaches
2.29% MAPE, close to the published single-step benchmark of
2.38% on this dataset (Ullah et al. 2023) under a different, fully open
protocol. Conformalised P10-P90 bands cover 90.9% of
test hours (nominal 80%) with mean width 1829 MW;
peak-hour coverage is 90.9%. Removing weather raises
test MAPE from 3.90% to 4.13%;
removing calendar features raises it to 3.86%;
removing load lags raises it to 4.15%. The test
period includes the COVID-19 onset, analysed as distribution shift rather
than hidden.

**Keywords:** short-term load forecasting; Pakistan; NTDC; gradient boosting;
LSTM; Ramadan; conformal prediction; uncertainty quantification

## 1. Introduction

Short-term load forecasting decides how much generation to schedule. In
Pakistan, where supply is tight and load-shedding is a lived reality, a
forecast that is wrong at the evening peak is wrong where it matters most,
so peak-hour error is a first-class metric in this study alongside overall
MAPE. Pakistan also has calendar structure most forecasting studies ignore:
Ramadan shifts daily routines (Sehri and Iftar peaks), the two Eids empty
cities, and public holidays suppress industrial demand. This paper asks
five questions: (1) how accurately can national hourly load be forecast 24
hours ahead from origin-available information; (2) how much weather
features help, measured by ablation; (3) how much Ramadan/Eid/holiday
features help, measured the same way; (4) whether a fully open, reproducible
pipeline can approach the published benchmark on this dataset; and (5) how
well calibrated uncertainty bands are, overall and at peak hours.

## 2. Related work

Ullah et al. (2023) report the strongest published results on this NTDC
dataset: a hybrid LSTM with modified split convolution reaching 2.38% MAPE
single-step and 3.72% multi-step. Their protocol differs from ours (split
and horizon definitions), so we treat their numbers as a reference point,
not a directly comparable score. Akhtar et al. (2023) review short-term
load forecasting models and challenges; Ullah, Imran and Kazmi (2021)
develop STLF models for a Pakistani distribution utility and stress
reproducibility. Gradient-boosted trees (Chen and Guestrin 2016; Ke et al.
2017) are consistently strong tabular forecasters; LSTMs (Hochreiter and
Schmidhuber 1997) model sequences directly. For uncertainty we use
conformalised quantile regression (Romano, Patterson and Candes 2019),
which gives distribution-free coverage guarantees under exchangeability —
an assumption the COVID period deliberately stresses.

## 3. Data

**Load.** NTDC hourly national load from Zenodo record 24023127 (CC0),
46,632 raw rows, 2015-01-01 to 2020-05-01. The file does not match its
published description: 51 duplicate timestamps, 50 gaps totalling 172
missing hours, 26 missing values, one corrupted 1904 row, minimum 473 MW
(blackout collapse) and maximum 24,786 MW (spike suspect). Cleaning
(documented and unit-tested in the repository) averages duplicates with a
spread flag, interpolates gaps of at most 2 hours with a flag, leaves five
24-hour gaps missing, keeps but flags 18 outliers, and produces a
continuous 46,728-hour grid (2015-01-01 to 2020-04-30, Asia/Karachi).
Interpolated and spike-suspect hours are never training or evaluation
targets. **The series excludes K-Electric (Karachi) and Gilgit-Baltistan**:
it is national-grid supplied load, not total Pakistan demand, and supplied
load can be capped by load-shedding, so observed peaks may understate true
demand.

**Weather.** Open-Meteo Historical Weather API (ERA5 reanalysis, CC BY
4.0), hourly temperature, humidity, apparent temperature and dew point for
Lahore, Karachi, Islamabad, Faisalabad, Multan, Peshawar, Quetta and
Rawalpindi, aligned exactly 1:1 with the load grid (0 missing hours).
Three national aggregates are kept: population-weighted, equal-weight, and
population-weighted excluding Karachi. Because NTDC load excludes
K-Electric, the Karachi-inclusive aggregate is expected to mislead, and the
ablation tests exactly that.

**Calendar.** Fixed public holidays plus Islamic dates as observed in
Pakistan (moon-sighting based): Ramadan start/end, Eid-ul-Fitr and
Eid-ul-Adha spans with shoulder flags, Ashura and Eid Milad-un-Nabi,
2015-2020. In total 67584 flagged group-hours are
summarised descriptively in the repository; Ramadan covers 151 days in the
window.

**Annual load summary (cleaned series):**

| Year | Mean MW | Peak MW | Min MW |
|---|---|---|---|
| 2015 | 11153 | 16832 | 473 |
| 2016 | 11795 | 24786 | 1865 |
| 2017 | 13370 | 19070 | 5763 |
| 2018 | 14210 | 22491 | 6550 |
| 2019 | 14163 | 22696 | 5985 |
| 2020 | 10286 | 17105 | 5635 |

**Descriptive calendar effects (mean load, MW; not causal):**

| Group | Mean MW | Hours |
|---|---|---|
| Ramadan days | 16197 | 3624 |
| Non-Ramadan, same months (Apr-Jul) | 14704 | 11736 |
| Eid-ul-Fitr span | 15444 | 360 |
| Eid-ul-Adha span | 15743 | 360 |
| Public holidays | 13232 | 1848 |
| Weekends | 12696 | 13344 |
| Weekdays | 12805 | 33384 |
| COVID onset Mar-Apr 2020 | 10478 | 1464 |
| Same weeks 2019 (Mar-Apr) | 11895 | 1464 |

## 4. Methodology

**Framings.** Day-ahead: origin at the end of day D-1, targets the 24 hours
of day D; load features use lags of at least 24 hours only. One-step:
predict hour t from data up to t-1, included for benchmark comparability.
Weather at the target hour is observed ERA5 used as a proxy for a weather
forecast; a real deployment feeding forecast weather would score somewhat
worse, and we state this rather than hide it.

**Features.** Load lags (24/48/72/168/336 h day-ahead), rolling mean/std/max
ending at the origin, cyclic hour/day-of-week/day-of-year encodings,
calendar flags, weighted temperature/humidity/apparent temperature, cooling
and heating degree terms, temperature lags and rolling means. Tabular
models learn the *correction to the seasonal-naive anchor* (lag-24h
day-ahead) rather than the raw level, because tree ensembles cannot
extrapolate load growth beyond the training years; this single choice
matters more than model family, as the results show.

**Models.** Seasonal-naive baselines, Ridge, Random Forest, LightGBM
(small grid selected on validation), XGBoost, an MLP ensemble (three seeds/architectures averaged), direct per-horizon
LightGBM (one model per target hour), a small NumPy LSTM (48-hour input
window, target-day static features, direct 24-hour output, Adam with early
stopping — deliberately dependency-free and not a tuned deep network), and
ensembles (simple average; Ridge stacking with weights learned on
validation only). Quantile LightGBM (P10/P50/P90) plus conformal
calibration on validation residuals provides uncertainty bands.

**Splits and metrics.** Train 2015-2018, validation 2019, test
January-April 2020; no shuffling, no test-set tuning. Metrics: MAPE, MAE,
RMSE, peak-hour MAPE (error at each day's actual peak hour), peak
magnitude error, per-horizon MAPE, interval coverage and width.

## 5. Results

**Day-ahead, test (Jan-Apr 2020):**

| Model | MAPE % | MAE MW | RMSE MW | Peak MAPE % |
|---|---|---|---|---|
| LightGBM | 3.90 | 387 | 539 | 3.09 |
| Ensemble stacking (Ridge on val) | 3.95 | 393 | 526 | 3.40 |
| LightGBM per-horizon | 3.95 | 391 | 551 | 3.01 |
| Ensemble average (5 models) | 4.18 | 411 | 554 | 3.74 |
| MLP ensemble (deep) | 4.42 | 432 | 564 | 3.25 |
| Seasonal naive (lag 24h) | 4.52 | 455 | 619 | 3.91 |
| Ridge | 4.57 | 448 | 592 | 3.43 |
| Random Forest | 4.78 | 472 | 660 | 4.86 |
| LSTM (NumPy) | 4.81 | 475 | 634 | 4.20 |
| XGBoost | 5.03 | 496 | 668 | 5.23 |
| Seasonal naive (lag 168h) | 8.16 | 845 | 1164 | 6.63 |

**Day-ahead, validation (2019):**

| Model | MAPE % | MAE MW | Peak MAPE % |
|---|---|---|---|
| LightGBM per-horizon | 4.34 | 601 | 3.76 |
| MLP ensemble (deep) | 4.39 | 599 | 4.21 |
| Ensemble average (5 models) | 4.41 | 615 | 4.35 |
| LightGBM | 4.42 | 625 | 4.10 |
| Ridge | 4.57 | 621 | 4.22 |
| XGBoost | 4.81 | 682 | 5.02 |
| Seasonal naive (lag 24h) | 4.93 | 684 | 4.28 |
| LSTM (NumPy) | 4.98 | 678 | 5.88 |
| Random Forest | 5.01 | 704 | 4.91 |
| Seasonal naive (lag 168h) | 8.80 | 1239 | 7.82 |

**One-step-ahead, test:**

| Model | MAPE % | MAE MW | Peak MAPE % |
|---|---|---|---|
| LightGBM | 2.29 | 233 | 2.33 |
| MLP ensemble (deep) | 2.37 | 239 | 2.49 |
| XGBoost | 2.40 | 243 | 2.67 |
| Random Forest | 2.57 | 260 | 3.09 |
| Ridge | 2.92 | 297 | 3.96 |
| Persistence (lag 1h) | 4.31 | 433 | 4.37 |
| Seasonal naive (lag 168h) | 8.16 | 845 | 6.63 |

The seasonal-naive baseline is strong because Pakistan's daily load shape
is highly persistent; several flexible models trained on raw levels fail to
beat it, which is precisely why the anchor-correction formulation is used.
Validation MAPE is higher than test MAPE for most models because 2019
contains the full summer peak season while the test window is
winter-spring; comparing the two splits as if they were the same season
would be misleading, so both are reported.

## 6. Ablations and error analysis

**Ablations (LightGBM, day-ahead, test):**

| Variant | MAPE % | MAE MW | Peak MAPE % |
|---|---|---|---|
| No calendar/Ramadan | 3.86 | 384 | 3.21 |
| Equal-weight weather | 3.88 | 385 | 3.16 |
| Full model | 3.90 | 387 | 3.09 |
| Karachi-inclusive weighted weather | 4.00 | 395 | 3.00 |
| Lahore-only weather | 4.01 | 398 | 3.27 |
| No weather | 4.13 | 407 | 3.25 |
| No load lags | 4.15 | 415 | 3.38 |

Each ablation changes exactly one factor. Weather and load history carry
most of the signal on both splits. The calendar/Ramadan group helps on the
2019 validation year, which contains a full Ramadan and both Eids, but not
on the January-April 2020 test window, which contains almost no Ramadan or
Eid days (Ramadan 2020 began 25 April) — exactly the pattern expected if
the features matter mainly on those days, and a warning against judging
calendar features on a window that barely contains the events. Weather
weighting differences are small; the Karachi-inclusive aggregate is worse
than the Karachi-excluded one on validation, consistent with K-Electric's
absence from the load series.

Worst test days for the day-ahead LightGBM (daily MAPE): 2020-03-27 (18.9%), 2020-01-13 (14.4%), 2020-04-18 (12.5%), 2020-04-17 (11.4%), 2020-02-29 (10.6%), 2020-03-26 (10.5%), 2020-03-05 (10.5%), 2020-03-25 (8.8%).
These cluster around weather transitions and the COVID-19 onset in
March-April 2020, when demand fell in ways no 2015-2019 training data could
anticipate; monthly validation MAPE and per-horizon curves are in the
repository results.

## 7. Uncertainty

| Split | Method | Coverage % | Mean width MW | n |
|---|---|---|---|---|
| validation | quantile P10-P90 | 59.2 | 1239 | 8733 |
| test | quantile P10-P90 | 71.9 | 1115 | 2894 |
| validation | conformalised P10-P90 | 80.0 | 1953 | 8733 |
| test | conformalised P10-P90 | 90.9 | 1829 | 2894 |
| test (peak hour) | conformalised P10-P90 | 90.9 | 1950 | 121 |

Raw quantile bands under-cover badly; conformal calibration on 2019
residuals fixes validation coverage by construction and over-covers on the
2020 test window because test-period errors are smaller than 2019 errors
(winter-spring, COVID-suppressed demand). We report the over-coverage
honestly: a band that covers 91% when it promises
80% is safe but wasteful for generation scheduling, and recalibrating on a
rolling window is the obvious operational fix.

## 8. Limitations

K-Electric exclusion means results describe the national grid, not all of
Pakistan. Data ends in April 2020; the grid, generation mix and demand
patterns have since changed, so the model must be retrained on current
ISMO/NTDC data before any operational use. ERA5 reanalysis is not station
observation, and target-hour weather is a forecast proxy. Supplied load is
censored by load-shedding. The LSTM is small and CPU-trained; a tuned deep
model with more compute may do better, and Ullah et al.'s hybrid remains
ahead on their protocol. Islamic calendar dates are observed dates; future
Ramadan/Eid dates depend on moon sighting.

## 9. Conclusion and future work

An open, leakage-safe pipeline with anchor-correction learning, Pakistan
calendar features and conformal uncertainty forecasts national-grid load a
day ahead at 3.90% test MAPE with honest peak-hour and coverage
numbers. Future work: retrain on post-2020 ISMO data, feed real weather
forecasts, model DISCO-level load, add load-shedding schedule features,
and recalibrate uncertainty on a rolling origin.

## Data and code availability

All code, cleaned data pipeline, results tables and figures:
https://github.com/mohammadumair-lgtm/pakistan-electricity-load-forecasting
(NTDC data CC0 via Zenodo 24023127; weather Open-Meteo/ERA5 CC BY 4.0).
Every number in this paper is generated from `results/` by
`paper/build_paper.py`.

## References

- Akhtar, S. et al. (2023). Short-Term Load Forecasting Models: A Review of
  Challenges, Progress, and the Road Ahead. *Energies* 16(10), 4060.
  doi:10.3390/en16104060
- Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting
  System. *Proc. ACM SIGKDD 2016*.
- Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory.
  *Neural Computation* 9(8), 1735-1780.
- Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting
  Decision Tree. *Proc. NeurIPS 2017*.
- Romano, Y., Patterson, E. and Candes, E. (2019). Conformalized Quantile
  Regression. *Proc. NeurIPS 2019*.
- Ullah, I. et al. (2023). Multi-horizon short-term load forecasting using
  hybrid of LSTM and modified split convolution. *PeerJ Computer Science*
  9:e1487. doi:10.7717/peerj-cs.1487
- Ullah, K., Imran, M. and Kazmi, S. A. A. (2021). Systematic Development
  of Short-Term Load Forecasting Models for the Electric Power Utilities:
  The Case of Pakistan. *IEEE Access* 9. doi:10.1109/ACCESS.2021.3117951
- NTDC hourly load dataset, Zenodo record 24023127 (CC0 1.0).
- Open-Meteo Historical Weather API (ERA5), CC BY 4.0.
  https://open-meteo.com/en/docs/historical-weather-api

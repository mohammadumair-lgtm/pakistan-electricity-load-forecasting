# Pakistan Electricity Load Forecasting — Detailed Project Plan

**Author:** Muhammad Umair Naveed
**GitHub:** https://github.com/mohammadumair-lgtm/pakistan-electricity-load-forecasting
**Started:** 30 December 2026
**Planned duration:** 18 working days, 30 December 2026 – 16 January 2027
**Status:** Complete (2 January 2027, compressed schedule — see `reports/2027-01-02-final-report.md` for deliverables and honest deviations, incl. no TCN)

> © 2026 Muhammad Umair Naveed. Reuse requires written permission and clear,
> visible credit — see `LICENSE`. Do not remove the author's name, watermark,
> or credit line from any file, figure, report, or derivative work.
> Third-party data keeps its original licence (NTDC load data CC0 1.0,
> Open-Meteo / ERA5 weather CC BY 4.0 with attribution).

---

## 1. What this project is

Day-ahead (next 24 hours, hourly) forecasting of Pakistan's national
electricity demand in megawatts (MW), built as a proper research project —
not a one-day demo. The project runs for roughly three weeks of daily work:
data engineering first, then exploratory analysis, then a ladder of models
from simple baselines to gradient boosting and deep learning, then
uncertainty quantification, ablations, a forecast API/dashboard, and finally
a research paper written from the real executed results.

Peak-hour accuracy is treated as a first-class metric. In Pakistan, where
supply is tight and load-shedding is a lived reality, a forecast that is
wrong at the evening peak is wrong where it matters most.

## 2. Research questions

1. How accurately can Pakistan's national hourly load be forecast 24 hours
   ahead using only information available at forecast time?
2. How much do weather features (temperature, humidity) actually improve
   the forecast, measured by ablation rather than assumed?
3. How much do Pakistan-specific calendar effects — Ramadan, Eid, public
   holidays, weekends — contribute, measured the same way?
4. Can a fully open, reproducible pipeline match or beat the published
   benchmark on this dataset (Ullah et al. 2023: single-step MAPE 2.38%,
   multi-step MAPE 3.72%)?
5. How well calibrated are uncertainty bands (quantile / conformal) around
   the point forecast, overall and at peak hours?

## 3. Data

| Source | What | Period | Licence |
|---|---|---|---|
| NTDC hourly national load, Zenodo record 24023127 | Hourly supplied load, MW (`DATE`, `HOUR`, `SYSLOAD`) | 2015-01-01 to 2020-05-01 in the actual file | CC0 1.0 |
| Open-Meteo Historical Weather API (ERA5 reanalysis) | Hourly temperature, humidity, apparent temperature, dew point for 8 cities | Same period | CC BY 4.0 |
| Pakistan calendar (built in this repo) | Public holidays, Ramadan/Eid dates, cyclic time features | 2015–2020 | — |

**Known limitations, stated up front and repeated in every report:**

- The NTDC series excludes K-Electric (Karachi) and Gilgit-Baltistan. It is
  national-grid supplied load, not total Pakistan demand.
- The downloaded file does not match its published description: 46,632 rows
  (not 46,944), 51 duplicate timestamps, 50 gaps totalling 172 missing
  hours, 26 missing/non-numeric load values, one corrupted 31/12/1904 row,
  minimum 473 MW (likely outage/data error), maximum 24,786 MW.
  See `reports/2026-12-30-integrity-check.txt`. Cleaning rules will be
  documented and tested before any modelling, and every result will state
  exactly what was dropped or imputed.
- Weather is ERA5 reanalysis, not station observations.
- Data ends in 2020; the test period (Jan–Apr 2020) includes the COVID-19
  onset, which is analysed as a distribution shift, not hidden.

## 4. Method in one page

- **Task framing:** day-ahead 24-hour forecast (direct per-horizon models),
  plus 1-step-ahead forecasting for comparability with the published
  benchmark.
- **Splits:** strictly time-based. Train 2015–2018, validation 2019, test
  Jan–Apr 2020. No random shuffling anywhere. Rolling-origin backtest as a
  secondary check.
- **Features:** load lags (1, 2, 3, 24, 48, 168 h), rolling mean/std
  (24 h, 168 h), cyclic hour/day/month encodings, weekend/holiday/Ramadan
  flags, population-weighted national temperature and humidity,
  cooling/heating degree terms, temperature lags. All features
  leakage-safe: only information available at forecast origin.
- **Model ladder:** seasonal-naive → Ridge/polynomial regression →
  Random Forest → LightGBM → XGBoost → LSTM → TCN or LSTM variant →
  ensemble/stacking → quantile LightGBM + conformal calibration.
- **Metrics:** MAPE, MAE, RMSE, peak-hour MAPE, peak magnitude error,
  breakdowns by horizon, hour, month, and season.
- **Ablations:** no-weather, no-calendar/Ramadan, no-lags, single-city vs
  weighted weather. Error analysis on Eid, heatwaves, and the COVID period.
- **Honesty rules:** every number in README, reports, and the paper comes
  from an executed run saved in `results/`; no invented citations; failed
  experiments are reported, not deleted.

## 5. Working rules for every day

1. One meaningful commit per working day, using the commit message planned
   below (adjusted only if the work genuinely changed).
2. A short dated progress note in `reports/` for every milestone, with the
   author's name and the date.
3. Every figure carries a visible credit line:
   "© Muhammad Umair Naveed — Pakistan Electricity Load Forecasting".
4. Tests pass before commit; scripts run from a clean checkout.
5. No result is claimed before it is executed and saved.
6. LinkedIn posts only at milestones (start, first model results, final
   paper), each with a new visual style, short easy text, and a link to
   this repository.

## 6. Repository layout (target)

```text
.
├── PROJECT_PLAN.md          ← this file
├── README.md
├── LICENSE                  ← credit/watermark requirement
├── requirements.txt
├── data/
│   ├── raw/                 ← downloaded source data, untouched
│   └── processed/           ← cleaned/merged tables (regenerable)
├── src/
│   ├── download_data.py
│   ├── check_integrity.py
│   ├── clean_load.py
│   ├── download_weather.py
│   ├── calendar_features.py
│   ├── features.py
│   ├── evaluate.py
│   └── models/              ← one module per model family
├── notebooks/               ← EDA and experiment notebooks, executed
├── results/                 ← metrics CSVs from executed runs
├── figures/                 ← watermarked plots
├── reports/                 ← dated research notes and progress reports
├── app/                     ← FastAPI forecast API + dashboard page
├── paper/                   ← research paper draft and final PDF
└── tests/                   ← unit tests for cleaning/features/metrics
```

---

## 7. Daily task plan

### 30 December 2026 — Project start: scope, data download, integrity check ✅ Done

**Objective:** Start the project honestly — real data in hand, its problems
documented before any modelling.

**Tasks:**
- [x] Deep research: dataset sources, licences, published benchmarks,
      method ladder, evaluation design fixed before modelling.
- [x] Create public repository `pakistan-electricity-load-forecasting`.
- [x] Write README with author name, start date, scope, data table,
      K-Electric exclusion, and benchmark (Ullah et al. 2023).
- [x] Download NTDC hourly load from Zenodo record 24023127 into
      `data/raw/NTDC_2015_2020.csv`; record SHA-256.
- [x] Write `src/download_data.py` (rejects HTML error pages) and
      `src/check_integrity.py` (rows, columns, time range, duplicates,
      hourly gaps, missing values, MW range).
- [x] Run integrity check on the real file; save full output to
      `reports/2026-12-30-integrity-check.txt`.
- [x] Write dated research notes and progress report in `reports/`.
- [x] Add `LICENSE` with credit/watermark requirement.

**Deliverables:** repository live, raw data + checksum, integrity report,
research notes, progress report, LICENSE.
**Acceptance:** integrity numbers in the report match the executed checker
output exactly; README states limitations up front.
**Commit:** `Start Pakistan Electricity Load Forecasting research project: NTDC data, integrity checks, reports, credit license - Muhammad Umair Naveed, 30 Dec 2026`

---

### 31 December 2026 — Detailed project plan and cleaning pipeline design

**Objective:** Publish this full plan and design the data-cleaning rules
before touching the data.

**Tasks:**
- [x] Write and commit this `PROJECT_PLAN.md` (daily tasks, deliverables,
      acceptance criteria, commit messages for the whole project).
- [x] Link `PROJECT_PLAN.md` from README.
- [x] Design cleaning rules in `reports/2026-12-31-cleaning-design.md`:
      drop the corrupted 31/12/1904 row; duplicate-timestamp resolution
      rule (keep first vs mean — decide with evidence, document why);
      reindex to a continuous hourly grid; gap policy (short gaps ≤ 3 h
      interpolated and flagged, longer gaps left missing and excluded from
      training targets); missing-load policy; outlier policy for values
      like 473 MW (flag, do not silently delete; sensitivity check later).
- [x] Define the processed-data schema: timestamp (Asia/Karachi), load MW,
      quality flags (`is_interpolated`, `is_outlier_flagged`,
      `was_duplicate`).
- [x] Set up `tests/` skeleton and `requirements.txt` with pinned core
      libraries (pandas, numpy, scikit-learn, matplotlib).

**Deliverables:** `PROJECT_PLAN.md`, cleaning design note, tests skeleton.
**Acceptance:** every cleaning decision written down with a reason before
implementation; plan covers all remaining days with commit messages.
**Commit:** `Add detailed project plan and data cleaning design - Muhammad Umair Naveed`

*Note (31 Dec 2026): `requirements.txt` carries compatible version ranges for now; exact pins are frozen on 14 January 2027 against a verified run, as recorded in the file itself. The plan itself was committed on 30 December 2026; the cleaning design, schema and tests skeleton are the 31 December deliverables.*

---

### 1 January 2027 — Load cleaning pipeline implementation

**Objective:** Turn the raw NTDC file into a clean, continuous hourly series
with full provenance.

**Tasks:**
- [x] Implement `src/clean_load.py`: parse `DATE` (DD/MM/YYYY) + `HOUR`
      (1–24) into timestamps; sort; drop corrupted row; resolve 51
      duplicates by the documented rule; reindex to continuous hourly grid
      2015-01-01 00:00 → 2020-04-30 23:00 (grid end corrected to match
      the 31 Dec cleaning design; the 2020-05-01 rows are empty placeholders); apply gap/missing policy;
      attach quality flags; write `data/processed/load_hourly_clean.csv`.
- [x] Print a cleaning summary: rows in/out, duplicates resolved, hours
      interpolated, hours left missing, outliers flagged.
- [x] Unit tests: timestamp parsing (including hour 24), duplicate
      handling, gap interpolation limits, flag correctness, no timestamp
      outside the expected range.
- [x] Save cleaning summary to `reports/2027-01-01-cleaning-report.md`
      with before/after counts.
- [x] Update README data section with cleaned-series facts.

**Deliverables:** `src/clean_load.py`, cleaned CSV, tests, cleaning report.
**Acceptance:** cleaned series is continuous hourly; every removed/changed
value is counted and explained; tests pass.
**Commit:** `Implement NTDC load cleaning pipeline with quality flags and tests`


*Done 1 January 2027: 46,728-hour grid, 46,555 observed, 51 duplicates
averaged, 53 hours interpolated, 120 left missing, 18 outliers flagged
(1 spike suspect), 21 tests passing. See
`reports/2027-01-01-cleaning-report.md`, including a one-hour count
correction to the design note.*
---

### 2 January 2027 — Weather data download (8 cities, Open-Meteo ERA5)

**Objective:** Build the weather feature source with documented weighting.

**Tasks:**
- [x] Implement `src/download_weather.py` using the Open-Meteo Historical
      API (free, no key): Lahore, Karachi, Islamabad, Faisalabad, Multan,
      Peshawar, Quetta, Rawalpindi; hourly `temperature_2m`,
      `relative_humidity_2m`, `apparent_temperature`, `dew_point_2m`;
      2015-01-01 → 2020-05-01, timezone Asia/Karachi; retry/backoff;
      cache raw JSON per city in `data/raw/weather/`.
- [x] Document city coordinates and population weights in the script and
      in `reports/2027-01-02-weather-data.md`; note Karachi weather is a
      proxy even though K-Electric load is excluded.
- [x] Build population-weighted national temperature/humidity series;
      also keep equal-weight version for the weighting sensitivity ablation.
- [x] Integrity checks: hourly continuity per city, missing hours,
      plausible ranges; merge test against cleaned load timestamps.
- [x] Attribution: Open-Meteo CC BY 4.0 credited in README and reports.

**Deliverables:** weather download script, raw weather cache, weighted
national weather table, weather data report.
**Acceptance:** weather table aligns 1:1 with cleaned load timestamps or
every mismatch is listed; weights documented with source.
**Commit:** `Add Open-Meteo weather download for 8 cities and weighted national series`

*Done 2 January 2027: all 8 cities returned exactly 46,728 hours, 0 missing, exact 1:1 alignment with the cleaned load grid, 25 tests passing. Three national aggregates kept (population-weighted, equal-weight, weighted excluding Karachi, since NTDC load excludes K-Electric); descriptively the Karachi-inclusive weighting correlates weakest with load (0.746 vs 0.778 equal-weight) — the ablation stage will decide. See `reports/2027-01-02-weather-data.md`.*

---

### 3 January 2027 — Pakistan calendar features (holidays, Ramadan, Eid)

**Objective:** Encode the Pakistan-specific calendar — a core research
angle of this project.

**Tasks:**
- [ ] Build `data/processed/pakistan_calendar_2015_2020.csv`: date,
      day-of-week, weekend flag, public-holiday flag + name, Ramadan flag,
      Ramadan day number, Eid-ul-Fitr / Eid-ul-Adha flags (including
      ±1 day shoulder flags), from a cited public source list.
- [ ] Implement `src/calendar_features.py` to expand the calendar to
      hourly features and merge with load/weather.
- [ ] Sanity-check Ramadan/Eid dates against known references for
      2015–2020; document the source for every date.
- [ ] Quick descriptive check: average load on Ramadan vs non-Ramadan
      days in the same month, Eid days vs neighbouring days — saved as a
      table in `reports/2027-01-03-calendar-features.md` (descriptive
      only, no causal claim yet).
- [ ] Unit tests: known holiday dates flagged, Ramadan ranges contiguous,
      hourly expansion length correct.

**Deliverables:** calendar CSV, calendar feature module, descriptive
calendar-effect table, tests.
**Acceptance:** every holiday/Ramadan/Eid date traceable to a cited source;
no hand-waved dates.
**Commit:** `Add Pakistan calendar features: holidays, Ramadan and Eid 2015-2020`

---

### 4 January 2027 — EDA: load profiles, peaks, weather, Ramadan and COVID

**Objective:** Understand the load series before modelling it.

**Tasks:**
- [ ] Executed notebook `notebooks/eda_load_profiles.ipynb`: yearly trend,
      monthly seasonality, average daily profile by season, weekday vs
      weekend profile, hour-of-day distribution.
- [ ] Peak analysis: annual peak MW and its date/hour each year, top-20
      peak hours, evening-peak timing by season, load-duration curve.
- [ ] Growth analysis: year-on-year change in mean/peak load; note where
      supplied-load constraints (load-shedding) may cap observed demand.
- [ ] Figures saved to `figures/` with credit line; key numbers table to
      `results/eda_load_summary.csv`.
- [ ] Findings written in `reports/2027-01-04-eda-load-profiles.md`:
      what the profiles imply for feature design (e.g. which lags matter).

**Deliverables:** executed EDA notebook, watermarked figures, summary CSV,
findings report.
**Acceptance:** notebook runs top-to-bottom; every figure has title, axis
labels, units, and credit line.
**Commit:** `EDA: load profiles, seasonality and peak analysis with figures`


**EDA part 2 — weather, Ramadan and COVID effects (same working day):**

**Objective:** Measure the relationships the models will exploit — and
their limits.

**Tasks:**
- [ ] Executed notebook `notebooks/eda_weather_calendar.ipynb`:
      temperature–load scatter/hexbin by season, cooling-degree response,
      humidity effect at fixed temperature, lagged temperature effect.
- [ ] Ramadan/Eid descriptive analysis: daily profile shift during
      Ramadan (Sehri/Iftar peaks), Eid trough depth, recovery after Eid.
- [ ] COVID period: Mar–Apr 2020 load vs same weeks in 2019 and vs
      temperature-matched expectation; quantify the dip descriptively.
- [ ] Correlation table (load vs temperature, humidity, lags) saved to
      `results/eda_correlations.csv`; figures watermarked in `figures/`.
- [ ] Findings in `reports/2027-01-04-eda-weather-calendar.md`, including
      what EDA cannot prove (correlation ≠ forecast value — ablations
      will decide).

**Deliverables:** executed EDA notebook, figures, correlation table,
findings report.
**Acceptance:** Ramadan/COVID claims are descriptive with numbers, not
causal overclaims.
**Commit:** `EDA: temperature-load relationship, Ramadan/Eid and COVID effects`

---

### 5 January 2027 — Feature engineering module with leakage controls

**Objective:** One tested feature builder used by every model.

**Tasks:**
- [ ] Implement `src/features.py`: lag features (1, 2, 3, 24, 48, 168 h),
      rolling mean/std (24 h, 168 h, shifted to avoid leakage), cyclic
      sin/cos for hour/day-of-year, calendar flags, weighted temperature/
      humidity, cooling degree `(temp − 24)+`, heating degree, temperature
      lags; target definitions for 1-step and 24-horizon day-ahead tasks.
- [ ] Explicit leakage rules documented in the module docstring: features
      at forecast origin use only data up to the origin; weather for the
      forecast day uses observed ERA5 as a proxy for a weather forecast —
      this assumption stated in README and paper limitations.
- [ ] Time-based split helper: train 2015–2018, validation 2019, test
      Jan–Apr 2020; assert no overlap and chronological order.
- [ ] Unit tests: lag correctness on a toy series, rolling windows exclude
      the current target, split boundaries exact, feature matrix has no
      NaNs after documented warm-up drop.
- [ ] Feature dictionary table in `reports/2027-01-05-feature-design.md`.

**Deliverables:** `src/features.py`, split helper, tests, feature
dictionary.
**Acceptance:** leakage tests pass; feature list frozen for the model
ladder (changes later are versioned and noted).
**Commit:** `Add leakage-safe feature engineering module and time-based splits`

---

### 6 January 2027 — Evaluation harness and baselines

**Objective:** Fix how every model is judged, then set the bar to beat.

**Tasks:**
- [ ] Implement `src/evaluate.py`: MAPE, MAE, RMSE, peak-hour MAPE (daily
      peak hour), peak magnitude error, per-horizon and per-hour
      breakdowns; writes one row per model/run to
      `results/metrics.csv` with date, split, and feature-set version.
- [ ] Baselines: seasonal-naive (same hour yesterday; same hour last
      week), Ridge regression, polynomial regression (interpretable
      reference in the spirit of the IESCO study).
- [ ] Run baselines on validation (2019) and test (Jan–Apr 2020) for both
      1-step and day-ahead framings; save predictions for plotting.
- [ ] First results table + actual-vs-forecast figure for a sample week;
      `reports/2027-01-06-baselines.md` interprets the numbers and states
      the benchmark gap (Ullah et al. 2.38% / 3.72%).
- [ ] Milestone LinkedIn post draft (first results) — short text, new
      visual style, repo link; post only after approval.

**Deliverables:** evaluation harness, baseline models, `results/metrics.csv`
v1, baseline report, milestone post draft.
**Acceptance:** metrics recomputed from saved predictions match the table;
no test-set tuning.
**Commit:** `Add evaluation harness and seasonal-naive/Ridge baselines with first results`

---

### 7 January 2027 — Random Forest and LightGBM with time-series tuning

**Objective:** First strong machine-learning models.

**Tasks:**
- [ ] Implement `src/models/tree_models.py`: Random Forest and LightGBM
      training with the frozen feature set; fixed random seeds recorded.
- [ ] Hyperparameter tuning by expanding-window time-series CV on
      train+validation only (never test); search spaces documented;
      best parameters saved to `results/best_params.json`.
- [ ] Evaluate on validation and test; append rows to
      `results/metrics.csv`; per-horizon error curve figure.
- [ ] Feature importance (permutation on validation) with figure;
      check whether Ramadan/weather features rank as EDA suggested.
- [ ] `reports/2027-01-07-tree-models.md`: what improved, what did not,
      training time, honest comparison vs baselines and benchmark.

**Deliverables:** tree model module, tuned parameters, metrics rows,
importance figure, report.
**Acceptance:** tuning never touches test data; seeds and versions logged.
**Commit:** `Add Random Forest and LightGBM models with time-series CV tuning`

---

### 8 January 2027 — XGBoost and direct per-horizon day-ahead models

**Objective:** Proper 24-hour day-ahead forecasting, horizon by horizon.

**Tasks:**
- [ ] Add XGBoost to the model ladder; same features, same splits, same
      tuning protocol for a fair comparison.
- [ ] Direct per-horizon strategy: separate model (or multi-output) for
      each of the 24 horizons; compare against recursive forecasting on
      validation.
- [ ] Peak-hour deep dive: error at daily peak by model, peak timing
      error, worst 10 peak days inspected (heatwave? Eid? outage?).
- [ ] Actual-vs-forecast figures for a summer peak week and a winter
      week, watermarked.
- [ ] `reports/2027-01-08-xgboost-horizons.md` with per-horizon MAPE
      table saved to `results/per_horizon_metrics.csv`.

**Deliverables:** XGBoost model, per-horizon models, peak analysis,
figures, report.
**Acceptance:** day-ahead results reported per horizon, not hidden in a
single average.
**Commit:** `Add XGBoost and direct per-horizon day-ahead forecasting with peak analysis`

---

### 9 January 2027 — LSTM deep-learning model

**Objective:** Test whether sequence learning beats gradient boosting here.

**Tasks:**
- [ ] Implement `src/models/lstm.py` (PyTorch, CPU-feasible): input
      window design documented (e.g. past 168 h load + weather/calendar),
      scaling fitted on train only, early stopping on validation.
- [ ] Train with recorded seed, epochs, and training curves saved to
      `figures/`; log wall-clock training time honestly.
- [ ] Evaluate 1-step and day-ahead on validation/test; append metrics;
      compare directly with LightGBM/XGBoost on identical splits.
- [ ] If LSTM underperforms, report it plainly with hypotheses (data size,
      feature richness of GBM, tuning budget) — no silent dropping.
- [ ] `reports/2027-01-09-lstm.md`.

**Deliverables:** LSTM module, training curves, metrics rows, report.
**Acceptance:** scaling/leakage rules identical to tree models; comparison
is apples-to-apples.
**Commit:** `Add LSTM sequence model and compare against gradient boosting`

---

### 10 January 2027 — TCN variant and ensemble/stacking

**Objective:** Squeeze out remaining accuracy and test model combination.

**Tasks:**
- [ ] Implement a TCN (temporal convolutional network) or a documented
      LSTM variant (e.g. bidirectional/attention) — choice justified in
      the report before training.
- [ ] Ensemble: simple average and stacking (Ridge meta-learner trained
      on validation predictions only) of best GBM + best deep model.
- [ ] Evaluate ensemble on test once; per-horizon and peak metrics;
      check whether ensemble gains are consistent or driven by a few days.
- [ ] Rolling-origin backtest of the chosen final model across 2019 for
      stability (monthly MAPE table).
- [ ] `reports/2027-01-10-ensemble.md`; update README results table with
      the current best model.

**Deliverables:** TCN/variant model, ensemble, backtest table, report,
README results update.
**Acceptance:** stacking weights learned without test data; final model
choice justified by validation + backtest, not test peeking.
**Commit:** `Add TCN variant, GBM+deep ensemble and rolling-origin backtest`

---

### 11 January 2027 — Uncertainty: quantile bands and conformal calibration

**Objective:** Forecasts with honest confidence ranges.

**Tasks:**
- [ ] Quantile LightGBM models for P10/P50/P90 (pinball loss); evaluate
      empirical coverage and interval width on validation and test.
- [ ] Conformal calibration on validation residuals to correct coverage;
      report coverage before/after, overall and at peak hours.
- [ ] Calibration plot + example forecast-with-band figures (summer week,
      Eid week), watermarked.
- [ ] Sharpness vs coverage trade-off discussed; failure cases where the
      band misses (outages, COVID shift) listed honestly.
- [ ] `reports/2027-01-11-uncertainty.md`; coverage table to
      `results/uncertainty_metrics.csv`.

**Deliverables:** quantile models, conformal calibration, calibration
figures, coverage table, report.
**Acceptance:** stated 80% band coverage measured on test and reported
whatever it is; no cherry-picked weeks only.
**Commit:** `Add quantile forecasting with conformal-calibrated uncertainty bands`

---

### 12 January 2027 — Ablations and error analysis

**Objective:** Answer the research questions with controlled experiments.

**Tasks:**
- [ ] Ablation runs with the best model family: (a) no weather,
      (b) no calendar/Ramadan, (c) no lag features, (d) single-city
      (Lahore) vs population-weighted weather, (e) equal-weight vs
      population-weight weather. Same splits/seeds; results to
      `results/ablations.csv` with a summary figure.
- [ ] Error analysis: worst 20 forecast days on test with cause
      investigation (Eid, heatwave, COVID, data gaps/outliers flagged in
      cleaning); error by month/hour/season heatmap figure.
- [ ] Sensitivity: does excluding flagged outlier/interpolated hours from
      training change test MAPE materially?
- [ ] `reports/2027-01-12-ablations-errors.md` answering research
      questions 2 and 3 with numbers.

**Deliverables:** ablation table/figure, error analysis, report.
**Acceptance:** each ablation changes exactly one factor; conclusions
follow the numbers even if a favourite feature does not help.
**Commit:** `Run weather/calendar/lag ablations and worst-day error analysis`

---

### 13 January 2027 — Forecast API and dashboard

**Objective:** Make the model usable, not just measurable.

**Tasks:**
- [ ] `app/` FastAPI service: `POST /forecast` takes a forecast origin
      (and optional weather override), returns 24 hourly predictions with
      P10/P90 bands; `GET /health`; model artefact loaded from a saved,
      versioned file; input validation and clear error responses.
- [ ] Simple dashboard page: date picker, actual-vs-forecast chart with
      uncertainty band, peak callout, author credit and data attribution
      on the page.
- [ ] Demo mode on historical test-period dates (data ends 2020 — labelled
      clearly as historical demo, never presented as live forecasting).
- [ ] API tests: valid request shape, invalid date handling, band
      ordering P10 ≤ P50 ≤ P90.
- [ ] README section: how to run the API/dashboard locally, with a
      screenshot figure (watermarked).

**Deliverables:** FastAPI app, dashboard, API tests, README run guide.
**Acceptance:** fresh clone + documented commands runs the demo; historical
demo labelling visible.
**Commit:** `Add FastAPI forecast service and dashboard with uncertainty bands`

---

### 14 January 2027 — Reproducibility, documentation and final results freeze

**Objective:** Anyone can rerun this project and get the same numbers.

**Tasks:**
- [ ] `run_all` script (or Makefile) executing the full pipeline in order:
      download → clean → weather → calendar → features → train best model
      → evaluate → figures; each stage skippable if outputs exist.
- [ ] Pin `requirements.txt`; record Python/library versions in
      `reports/2027-01-14-reproducibility.md`; clean-checkout smoke test
      in a fresh folder; fix what breaks.
- [ ] Freeze final results: regenerate `results/metrics.csv`,
      `results/ablations.csv`, per-horizon and uncertainty tables from
      the frozen pipeline; regenerate final figures with credit lines.
- [ ] README final form: problem, data, method, results table vs
      benchmark, limitations, how to reproduce, credit/licence.
- [ ] Data attribution check: NTDC CC0, Open-Meteo CC BY 4.0, calendar
      sources — all credited.

**Deliverables:** run-all pipeline, pinned requirements, frozen results,
final README, reproducibility report.
**Acceptance:** clean-checkout run reproduces headline metrics within
floating-point tolerance; README numbers match `results/` exactly.
**Commit:** `Freeze final results and add full reproducibility pipeline`

---

### 15 January 2027 — Research paper draft

**Objective:** Write the paper from executed results only.

**Tasks:**
- [ ] Paper in `paper/` (LaTeX or Markdown→PDF) with working title:
      *Day-Ahead Electricity Load Forecasting for Pakistan's National
      Grid: Gradient Boosting, Deep Learning, and Calendar–Weather
      Effects with Uncertainty Quantification* — author Muhammad Umair
      Naveed, dated.
- [ ] Sections: abstract (real best MAPE/peak numbers), introduction and
      contributions, related work (Ullah et al. 2023 and other verified
      citations only), data (sources, exclusions, cleaning, EDA),
      methodology (framing, features, model ladder, splits, leakage
      controls), results (main table vs benchmark, per-horizon, peak,
      seasonal), ablations and error analysis, uncertainty coverage,
      limitations (K-Electric exclusion, data ends 2020, reanalysis
      weather, weather-forecast proxy assumption), conclusion and future
      work (ISMO newer data, DISCO-level forecasting).
- [ ] Every table/figure in the paper generated from `results/` and
      `figures/`; numbers cross-checked against CSVs before commit.
- [ ] References verified one by one (title, venue, year, DOI/link);
      no invented citations; sceptical treatment of implausible claims
      in prior work discussed where relevant.
- [ ] Draft PDF committed to `paper/` with author name and credit line.

**Deliverables:** paper draft source + PDF, verified references.
**Acceptance:** no number in the paper that is not in `results/`; no
reference that was not verified.
**Commit:** `Add research paper draft with verified results and references`

---

### 16 January 2027 — Paper revision, final polish, launch and close-out

**Objective:** Make the paper and repo submission-ready.

**Tasks:**
- [ ] Revise paper: tighten abstract/introduction, check every claim
      against results, strengthen limitations and threats-to-validity,
      add data/code availability statement with repo link and licence.
- [ ] Consistency audit: README, reports, paper, and `results/` agree on
      every headline number, date, and dataset fact.
- [ ] Final figure pass: readable fonts, units, credit/watermark line on
      every figure, consistent colour style.
- [ ] Repo tidy: remove scratch files, ensure `.gitignore` covers caches,
      tag the release (e.g. `v1.0`) if appropriate.
- [ ] `reports/2027-01-16-final-report.md`: what was built, headline
      results, what failed, what would be done with more time/data.

**Deliverables:** revised paper PDF, consistency audit, final report.
**Acceptance:** audit finds zero mismatched numbers; limitations section
is complete and honest.
**Commit:** `Revise research paper, audit number consistency and add final report`


**Launch and close-out (same working day):**

**Objective:** Publish the finished work properly.

**Tasks:**
- [ ] Final LinkedIn post: short easy text, headline result, one strong
      watermarked figure (new style, different from milestone posts),
      repo link; post only after approval.
- [ ] Update private project log with repo, paper, and post links.
- [ ] Close-out checklist in `reports/2027-01-16-closeout.md`: deliverables
      vs this plan, deviations and why, lessons for the next project
      (Urdu Handwritten Text Recognition).
- [ ] Mark this plan's checkboxes to reflect actual completion; note any
      slipped items honestly rather than rewriting history.

**Deliverables:** launch post, updated log, close-out report.
**Acceptance:** every planned deliverable either exists in the repo or is
listed as not done with a reason.
**Commit:** `Project close-out: final report and launch materials`

---

## 8. Buffer and risk handling

- **Buffer:** if a day slips (exams, data/API problems), the next day
  absorbs it; the paper days are protected — scope cuts come from model
  variants first, never from evaluation honesty.
- **Weather API limits:** cache raw responses; never re-download what is
  already cached.
- **Deep model too slow on CPU:** shrink the LSTM/TCN and document the
  compute budget; a smaller honest model beats an unfinished large one.
- **Benchmark not beaten:** report the gap and analyse why (features,
  tuning budget, split differences). Matching with a fully open pipeline
  is still a contribution; hiding the gap is not an option.
- **Data surprises:** any new data problem found mid-project gets a dated
  note in `reports/` and, if it affects results, a rerun — not a quiet
  patch.

## 9. Definition of done

The project is done when all of the following exist in this repository:

1. Cleaned, documented dataset pipeline (load + weather + calendar).
2. Executed EDA notebooks with watermarked figures.
3. Model ladder results in `results/metrics.csv`, including baselines,
   tree models, deep models, and ensemble, on identical time-based splits.
4. Uncertainty bands with measured coverage.
5. Ablations answering the weather/Ramadan/lag research questions.
6. Working forecast API + dashboard (historical demo, clearly labelled).
7. Reproducibility: pinned requirements and a run-all pipeline verified
   from a clean checkout.
8. Research paper PDF whose every number traces to `results/`.
9. Dated progress reports covering the whole project, author name and
   credit/watermark throughout.

---

*Plan written 30 December 2026 by Muhammad Umair Naveed. Dates are working
targets; the commit history and dated reports in `reports/` are the record
of what actually happened.*

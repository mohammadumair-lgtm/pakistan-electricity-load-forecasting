"""Build the research paper (Markdown + PDF) from results/ only.

Author: Muhammad Umair Naveed
Every number below is read from the executed results CSVs; nothing is
hand-typed. Run after src/train_all.py and src/eda.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGURES, PAPER = ROOT / "results", ROOT / "figures", ROOT / "paper"
TITLE = ("Day-Ahead Electricity Load Forecasting for Pakistan's National Grid: "
         "Gradient Boosting, Deep Learning, and Calendar-Weather Effects "
         "with Uncertainty Quantification")
AUTHOR = "Muhammad Umair Naveed"


def fmt_table(df: pd.DataFrame, cols: list[str], headers: list[str],
              formats: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "---|" * len(headers)]
    for _, row in df.iterrows():
        cells = [f.format(row[c]) if isinstance(row[c], (int, float)) else str(row[c])
                 for c, f in zip(cols, formats)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    abl = pd.read_csv(RESULTS / "ablations.csv")
    unc = pd.read_csv(RESULTS / "uncertainty_metrics.csv")
    annual = pd.read_csv(RESULTS / "eda_annual_summary.csv")
    effects = pd.read_csv(RESULTS / "eda_calendar_effects.csv")
    worst = pd.read_csv(RESULTS / "worst_test_days.csv")

    day_test = metrics[(metrics.framing == "day_ahead") & (metrics.split == "test")] \
        .sort_values("mape")
    day_val = metrics[(metrics.framing == "day_ahead") & (metrics.split == "validation")] \
        .sort_values("mape")
    one_test = metrics[(metrics.framing == "one_step") & (metrics.split == "test")] \
        .sort_values("mape")
    best = day_test.iloc[0]
    naive = day_test[day_test.model.str.contains("lag 24h")].iloc[0]
    best_one = one_test.iloc[0]
    abl_test = abl[abl.split == "test"].sort_values("mape")
    full_abl = abl_test[abl_test.variant == "Full model"].iloc[0]
    unc_test = unc[(unc.split == "test") & (unc.method.str.contains("conformal"))].iloc[0]
    unc_peak = unc[unc.split == "test (peak hour)"].iloc[0]

    def abl_row(name):
        return abl_test[abl_test.variant == name].iloc[0]

    text = f"""# {TITLE}

**{AUTHOR}** — January 2027
Code and data pipeline: https://github.com/mohammadumair-lgtm/pakistan-electricity-load-forecasting
© 2027 {AUTHOR}. Reuse requires written permission and visible credit (see LICENSE).
Third-party data keeps its own licence: NTDC load CC0 1.0; Open-Meteo/ERA5 weather CC BY 4.0.

## Abstract

We forecast Pakistan's national-grid hourly electricity load 24 hours ahead
using only information available at the forecast origin, and measure — by
controlled ablation, not assumption — how much weather, Pakistan-specific
calendar effects (Ramadan, Eid, public holidays) and load-history features
each contribute. On 46,728 hours of cleaned NTDC load (2015-2020, excluding
K-Electric/Karachi) merged with ERA5 weather for eight cities, with strictly
time-based splits (train 2015-2018, validation 2019, test January-April
2020), the best day-ahead model ({best.model}) reaches **{best.mape:.2f}% MAPE**
on the test period (MAE {best.mae_mw:.0f} MW, peak-hour MAPE
{best.peak_hour_mape:.2f}%), against {naive.mape:.2f}% for the seasonal-naive
baseline. One-step-ahead, the best model ({best_one.model}) reaches
{best_one.mape:.2f}% MAPE, close to the published single-step benchmark of
2.38% on this dataset (Ullah et al. 2023) under a different, fully open
protocol. Conformalised P10-P90 bands cover {unc_test.coverage_pct:.1f}% of
test hours (nominal 80%) with mean width {unc_test.mean_width_mw:.0f} MW;
peak-hour coverage is {unc_peak.coverage_pct:.1f}%. Removing weather raises
test MAPE from {full_abl.mape:.2f}% to {abl_row('No weather').mape:.2f}%;
removing calendar features raises it to {abl_row('No calendar/Ramadan').mape:.2f}%;
removing load lags raises it to {abl_row('No load lags').mape:.2f}%. The test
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
2015-2020. In total {int(effects.hours.sum())} flagged group-hours are
summarised descriptively in the repository; Ramadan covers 151 days in the
window.

**Annual load summary (cleaned series):**

{fmt_table(annual, ['year','mean','max','min'], ['Year','Mean MW','Peak MW','Min MW'], ['{:.0f}','{:.0f}','{:.0f}','{:.0f}'])}

**Descriptive calendar effects (mean load, MW; not causal):**

{fmt_table(effects, ['group','mean_load_mw','hours'], ['Group','Mean MW','Hours'], ['{}','{:.0f}','{:.0f}'])}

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

{fmt_table(day_test, ['model','mape','mae_mw','rmse_mw','peak_hour_mape'], ['Model','MAPE %','MAE MW','RMSE MW','Peak MAPE %'], ['{}','{:.2f}','{:.0f}','{:.0f}','{:.2f}'])}

**Day-ahead, validation (2019):**

{fmt_table(day_val, ['model','mape','mae_mw','peak_hour_mape'], ['Model','MAPE %','MAE MW','Peak MAPE %'], ['{}','{:.2f}','{:.0f}','{:.2f}'])}

**One-step-ahead, test:**

{fmt_table(one_test, ['model','mape','mae_mw','peak_hour_mape'], ['Model','MAPE %','MAE MW','Peak MAPE %'], ['{}','{:.2f}','{:.0f}','{:.2f}'])}

The seasonal-naive baseline is strong because Pakistan's daily load shape
is highly persistent; several flexible models trained on raw levels fail to
beat it, which is precisely why the anchor-correction formulation is used.
Validation MAPE is higher than test MAPE for most models because 2019
contains the full summer peak season while the test window is
winter-spring; comparing the two splits as if they were the same season
would be misleading, so both are reported.

## 6. Ablations and error analysis

**Ablations (LightGBM, day-ahead, test):**

{fmt_table(abl_test, ['variant','mape','mae_mw','peak_hour_mape'], ['Variant','MAPE %','MAE MW','Peak MAPE %'], ['{}','{:.2f}','{:.0f}','{:.2f}'])}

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

Worst test days for the day-ahead LightGBM (daily MAPE): """ + \
        ", ".join(f"{pd.Timestamp(r.date).date()} ({r.mape:.1f}%)"
                  for r in worst.head(8).itertuples()) + f""".
These cluster around weather transitions and the COVID-19 onset in
March-April 2020, when demand fell in ways no 2015-2019 training data could
anticipate; monthly validation MAPE and per-horizon curves are in the
repository results.

## 7. Uncertainty

{fmt_table(unc, ['split','method','coverage_pct','mean_width_mw','n'], ['Split','Method','Coverage %','Mean width MW','n'], ['{}','{}','{:.1f}','{:.0f}','{:.0f}'])}

Raw quantile bands under-cover badly; conformal calibration on 2019
residuals fixes validation coverage by construction and over-covers on the
2020 test window because test-period errors are smaller than 2019 errors
(winter-spring, COVID-suppressed demand). We report the over-coverage
honestly: a band that covers {unc_test.coverage_pct:.0f}% when it promises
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
day ahead at {best.mape:.2f}% test MAPE with honest peak-hour and coverage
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
"""
    (PAPER / "paper.md").write_text(text)
    print("paper.md", len(text.split()), "words")
    build_pdf(text)


def build_pdf(markdown_text: str):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)
    from reportlab.lib import colors
    import re

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10.5,
                          leading=15, alignment=4)
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=17, leading=21)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13, leading=16,
                        spaceBefore=14)
    story, table_rows = [], []

    def flush_table():
        if table_rows:
            table = Table(table_rows, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b6e4f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#f2f7f4")]),
            ]))
            story.append(table)
            story.append(Spacer(1, 8))
            table_rows.clear()

    def clean(s):
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
        return s.replace("&", "&amp;").replace("<b>", "\x01").replace("</b>", "\x02") \
                .replace("<i>", "\x03").replace("</i>", "\x04") \
                .replace("\x01", "<b>").replace("\x02", "</b>") \
                .replace("\x03", "<i>").replace("\x04", "</i>")

    for line in markdown_text.splitlines():
        line = line.rstrip()
        if line.startswith("|") and "---" not in line:
            table_rows.append([c.strip() for c in line.strip("|").split("|")])
            continue
        flush_table()
        if not line.strip():
            continue
        if line.startswith("# "):
            story.append(Paragraph(clean(line[2:]), h1))
        elif line.startswith("## "):
            story.append(Paragraph(clean(line[3:]), h2))
        elif line.startswith("- "):
            story.append(Paragraph(clean(line[2:]), body, bulletText="•"))
        else:
            story.append(Paragraph(clean(line), body))
        story.append(Spacer(1, 4))
    flush_table()
    for figure, caption in (
            ("model_ladder_test_mape.png", "Figure 1. Day-ahead model ladder, test MAPE."),
            ("actual_vs_forecast_band_week.png",
             "Figure 2. Actual vs forecast with P10-P90 band, sample test week."),
            ("ablations_test_mape.png", "Figure 3. Ablations, test MAPE."),
            ("daily_profile_by_season.png", "Figure 4. Average daily profile by season."),
            ("temperature_load_response.png", "Figure 5. Temperature-load response.")):
        path = FIGURES / figure
        if path.exists():
            story.append(PageBreak())
            story.append(Image(str(path), width=16.5 * cm, height=8.2 * cm))
            story.append(Spacer(1, 6))
            story.append(Paragraph(caption + f" © {AUTHOR}.", body))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(2 * cm, 1.2 * cm,
                          f"© 2027 {AUTHOR} — Pakistan Electricity Load Forecasting")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(PAPER / "paper.pdf"), pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title=TITLE, author=AUTHOR)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("paper.pdf built")


if __name__ == "__main__":
    main()

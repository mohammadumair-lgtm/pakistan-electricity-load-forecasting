"""Result figures from results/ CSVs (run after train_all.py).

Author: Muhammad Umair Naveed. Every figure carries the credit line.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"
CREDIT = "© Muhammad Umair Naveed — Pakistan Electricity Load Forecasting"


def save(fig, name):
    fig.text(0.99, 0.01, CREDIT, ha="right", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)
    print("figure", name)


def main():
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    day = metrics[(metrics["framing"] == "day_ahead") & (metrics["split"] == "test")] \
        .sort_values("mape")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    colours = ["#0b6e4f" if m == day.iloc[0]["model"] else "#7aa5c4" for m in day["model"]]
    ax.barh(day["model"], day["mape"], color=colours)
    for i, value in enumerate(day["mape"]):
        ax.text(value + 0.05, i, f"{value:.2f}%", va="center", fontsize=9)
    ax.set_xlabel("Test MAPE % (Jan-Apr 2020, lower is better)")
    ax.set_title("Day-ahead model ladder — test MAPE")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "model_ladder_test_mape.png")

    pred = pd.read_csv(RESULTS / "test_predictions_day_ahead.csv", parse_dates=["timestamp"])
    week = pred[(pred["timestamp"] >= "2020-04-13") & (pred["timestamp"] < "2020-04-20")]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.fill_between(week["timestamp"], week["p10_mw"], week["p90_mw"],
                    color="#0b6e4f", alpha=0.18, label="P10-P90 band (conformalised)")
    ax.plot(week["timestamp"], week["actual_mw"], color="#b3541e", lw=1.6, label="Actual")
    ax.plot(week["timestamp"], week["lightgbm_mw"], color="#0b6e4f", lw=1.4,
            label="LightGBM day-ahead")
    ax.set_title("Actual vs day-ahead forecast with uncertainty band — sample test week")
    ax.set_ylabel("Load (MW)"); ax.legend(); ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    save(fig, "actual_vs_forecast_band_week.png")

    per_hour = pd.read_csv(RESULTS / "per_horizon_metrics.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(per_hour["hour"], per_hour["mape"], color="#0b2a4a")
    ax.set_xlabel("Target hour (horizon = hour + 1)"); ax.set_ylabel("MAPE %")
    ax.set_title("Day-ahead error by horizon (LightGBM, test)")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "per_horizon_mape.png")

    abl = pd.read_csv(RESULTS / "ablations.csv")
    abl = abl[abl["split"] == "test"].sort_values("mape")
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.barh(abl["variant"], abl["mape"],
            color=["#0b6e4f" if v == "Full model" else "#c47a7a" for v in abl["variant"]])
    for i, value in enumerate(abl["mape"]):
        ax.text(value + 0.05, i, f"{value:.2f}%", va="center", fontsize=9)
    ax.set_xlabel("Test MAPE % (lower is better)")
    ax.set_title("Ablations — what each feature group is worth (LightGBM, day-ahead)")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "ablations_test_mape.png")

    imp = pd.read_csv(RESULTS / "feature_importance.csv").head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(imp["feature"], imp["gain"], color="#0b6e4f")
    ax.set_xlabel("LightGBM gain importance")
    ax.set_title("Top 15 features (day-ahead LightGBM)")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "feature_importance.png")

    monthly = pd.read_csv(RESULTS / "monthly_validation_mape.csv")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(monthly["month"], monthly["mape"], color="#7aa5c4")
    ax.set_ylabel("MAPE %"); ax.set_title("Monthly day-ahead MAPE across validation year 2019")
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save(fig, "monthly_validation_mape.png")


if __name__ == "__main__":
    main()

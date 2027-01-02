"""Exploratory analysis: figures + summary tables from the real merged data.

Author: Muhammad Umair Naveed
Run from repository root:  python src/eda.py
Every figure carries the credit line. Findings are descriptive; forecast
value of each feature group is decided by the ablations, not by EDA.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from calendar_features import add_calendar_features  # noqa: E402
from features import load_merged  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"
FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
CREDIT = "© Muhammad Umair Naveed — Pakistan Electricity Load Forecasting"


def save(fig, name):
    fig.text(0.99, 0.01, CREDIT, ha="right", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)
    print("figure", name)


def main():
    df = add_calendar_features(load_merged(str(ROOT)))
    df["date"] = df["timestamp"].dt.normalize()
    df["hour"] = df["timestamp"].dt.hour
    df["month"] = df["timestamp"].dt.month
    df["year"] = df["timestamp"].dt.year
    temp = "weighted_no_karachi_temperature_c"

    # Annual summary + peaks.
    annual = df.groupby("year")["load_mw"].agg(["mean", "max", "min", "count"]).reset_index()
    peak_idx = df.groupby("year")["load_mw"].idxmax()
    annual["peak_timestamp"] = df.loc[peak_idx, "timestamp"].to_numpy()
    annual.to_csv(RESULTS / "eda_annual_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    daily = df.groupby("date")["load_mw"].mean()
    ax.plot(daily.index, daily.values, lw=0.7, color="#0b6e4f")
    ax.set_title("Pakistan national grid load — daily mean (NTDC, excl. K-Electric)")
    ax.set_ylabel("Load (MW)")
    save(fig, "daily_mean_load_2015_2020.png")

    # Average daily profile by season.
    df["season"] = np.select(
        [df["month"].isin([12, 1, 2]), df["month"].isin([3, 4, 5]),
         df["month"].isin([6, 7, 8, 9])],
        ["Winter (Dec-Feb)", "Spring (Mar-May)", "Summer (Jun-Sep)"], "Autumn (Oct-Nov)")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for season, group in df.groupby("season"):
        profile = group.groupby("hour")["load_mw"].mean()
        ax.plot(profile.index, profile.values, marker="o", ms=3, label=season)
    ax.set_title("Average daily load profile by season")
    ax.set_xlabel("Hour of day (Asia/Karachi)"); ax.set_ylabel("Load (MW)")
    ax.legend(); ax.grid(alpha=0.3)
    save(fig, "daily_profile_by_season.png")

    # Weekday vs weekend, Ramadan vs not (same profile view).
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for label, mask in (("Weekday", df["is_weekend"] == 0), ("Weekend", df["is_weekend"] == 1)):
        p = df[mask].groupby("hour")["load_mw"].mean()
        axes[0].plot(p.index, p.values, marker="o", ms=3, label=label)
    axes[0].set_title("Weekday vs weekend profile"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_xlabel("Hour"); axes[0].set_ylabel("Load (MW)")
    summer = df[df["month"].isin([5, 6, 7])]
    for label, mask in (("Ramadan (May-Jul)", summer["is_ramadan"] == 1),
                        ("Non-Ramadan (May-Jul)", summer["is_ramadan"] == 0)):
        p = summer[mask].groupby("hour")["load_mw"].mean()
        axes[1].plot(p.index, p.values, marker="o", ms=3, label=label)
    axes[1].set_title("Ramadan profile shift (descriptive)"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[1].set_xlabel("Hour")
    save(fig, "weekend_ramadan_profiles.png")

    # Temperature response.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sample = df.dropna(subset=["load_mw"]).sample(8000, random_state=42)
    ax.scatter(sample[temp], sample["load_mw"], s=4, alpha=0.25, color="#b3541e")
    bins = pd.cut(df[temp], bins=np.arange(0, 46, 2))
    binned = df.groupby(bins, observed=True)["load_mw"].mean()
    centres = [interval.mid for interval in binned.index]
    ax.plot(centres, binned.values, color="#0b2a4a", lw=2.5, label="Mean load per 2°C bin")
    ax.set_title("Load vs national weighted temperature (excl. Karachi)")
    ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("Load (MW)"); ax.legend(); ax.grid(alpha=0.3)
    save(fig, "temperature_load_response.png")

    # Monthly seasonality + load duration curve.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    monthly = df.groupby("month")["load_mw"].mean()
    axes[0].bar(monthly.index, monthly.values, color="#0b6e4f")
    axes[0].set_title("Mean load by month"); axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Load (MW)"); axes[0].grid(alpha=0.3)
    sorted_load = np.sort(df["load_mw"].dropna().to_numpy())[::-1]
    axes[1].plot(np.linspace(0, 100, len(sorted_load)), sorted_load, color="#0b2a4a")
    axes[1].set_title("Load duration curve"); axes[1].set_xlabel("% of hours above")
    axes[1].set_ylabel("Load (MW)"); axes[1].grid(alpha=0.3)
    save(fig, "monthly_seasonality_duration.png")

    # Descriptive calendar effects table.
    def mean_load(mask):
        return float(df.loc[mask, "load_mw"].mean())
    effects = pd.DataFrame([
        {"group": "Ramadan days", "mean_load_mw": mean_load(df["is_ramadan"] == 1),
         "hours": int((df["is_ramadan"] == 1).sum())},
        {"group": "Non-Ramadan, same months (Apr-Jul)",
         "mean_load_mw": mean_load((df["is_ramadan"] == 0) & df["month"].isin([4, 5, 6, 7])),
         "hours": int(((df["is_ramadan"] == 0) & df["month"].isin([4, 5, 6, 7])).sum())},
        {"group": "Eid-ul-Fitr span", "mean_load_mw": mean_load(df["is_eid_fitr"] == 1),
         "hours": int((df["is_eid_fitr"] == 1).sum())},
        {"group": "Eid-ul-Adha span", "mean_load_mw": mean_load(df["is_eid_adha"] == 1),
         "hours": int((df["is_eid_adha"] == 1).sum())},
        {"group": "Public holidays", "mean_load_mw": mean_load(df["is_holiday"] == 1),
         "hours": int((df["is_holiday"] == 1).sum())},
        {"group": "Weekends", "mean_load_mw": mean_load(df["is_weekend"] == 1),
         "hours": int((df["is_weekend"] == 1).sum())},
        {"group": "Weekdays", "mean_load_mw": mean_load(df["is_weekend"] == 0),
         "hours": int((df["is_weekend"] == 0).sum())},
        {"group": "COVID onset Mar-Apr 2020",
         "mean_load_mw": mean_load((df["timestamp"] >= "2020-03-01")),
         "hours": int((df["timestamp"] >= "2020-03-01").sum())},
        {"group": "Same weeks 2019 (Mar-Apr)",
         "mean_load_mw": mean_load((df["timestamp"] >= "2019-03-01") & (df["timestamp"] < "2019-05-01")),
         "hours": int(((df["timestamp"] >= "2019-03-01") & (df["timestamp"] < "2019-05-01")).sum())},
    ])
    effects.to_csv(RESULTS / "eda_calendar_effects.csv", index=False)

    corr = pd.DataFrame({
        "variable": [temp, "weighted_no_karachi_humidity_pct", "lahore_temperature_c",
                     "weighted_temperature_c", "equal_weight_temperature_c"],
    })
    corr["pearson_with_load"] = [df[["load_mw", v]].corr().iloc[0, 1] for v in corr["variable"]]
    corr.to_csv(RESULTS / "eda_correlations.csv", index=False)
    print(annual.to_string(index=False))
    print(effects.to_string(index=False))
    print(corr.to_string(index=False))


if __name__ == "__main__":
    main()

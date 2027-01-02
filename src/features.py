"""Leakage-safe feature engineering.

Author: Muhammad Umair Naveed

Two framings, both honest about what is known at forecast time:

* ``day_ahead`` — forecast origin is the end of day D-1; targets are the 24
  hours of day D. Load features therefore use lags >= 24 h only (lag 24 =
  same hour yesterday, known at origin). Rolling statistics end at t-24.
* ``one_step`` — predict hour t given everything up to t-1 (lags >= 1 h).
  This framing exists for comparability with the published single-step
  benchmark; it is not the operational task.

Weather at target hour t is observed ERA5 reanalysis used as a proxy for a
day-ahead weather forecast. That assumption is stated in the README and the
paper limitations; a real deployment would feed forecast weather instead and
accuracy would be somewhat lower.

Targets that were interpolated or spike-suspect in cleaning are excluded from
training and evaluation (``target_valid``), never silently scored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from calendar_features import CALENDAR_COLUMNS, add_calendar_features

WEATHER_BASE = ["weighted_no_karachi_temperature_c", "weighted_no_karachi_humidity_pct",
                "weighted_no_karachi_apparent_temperature_c"]


def load_merged(root: str = ".") -> pd.DataFrame:
    load = pd.read_csv(f"{root}/data/processed/load_hourly_clean.csv",
                       parse_dates=["timestamp"])
    weather = pd.read_csv(f"{root}/data/processed/weather_hourly.csv",
                          parse_dates=["timestamp"])
    df = load.merge(weather, on="timestamp", how="inner", validate="one_to_one")
    assert len(df) == len(load) == 46728, (len(df), len(load))
    return df.sort_values("timestamp").reset_index(drop=True)


def build_features(df: pd.DataFrame, framing: str = "day_ahead",
                   weather_cols: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    if framing not in ("day_ahead", "one_step"):
        raise ValueError(framing)
    out = add_calendar_features(df)
    load = out["load_mw"]
    min_lag = 24 if framing == "day_ahead" else 1
    lags = [24, 48, 72, 168, 336] if framing == "day_ahead" else [1, 2, 3, 24, 48, 168]
    feature_cols: list[str] = []
    for lag in lags:
        col = f"load_lag_{lag}"
        out[col] = load.shift(lag)
        feature_cols.append(col)
    # Rolling stats end at t-min_lag so nothing after the origin leaks in.
    shifted = load.shift(min_lag)
    for window in (24, 168):
        for stat, series in (("mean", shifted.rolling(window).mean()),
                             ("std", shifted.rolling(window).std()),
                             ("max", shifted.rolling(window).max())):
            col = f"load_roll{window}_{stat}"
            out[col] = series
            feature_cols.append(col)
    out["load_same_hour_last_week_diff"] = out["load_lag_168"] - out["load_lag_336"] \
        if framing == "day_ahead" else out["load_lag_24"] - out["load_lag_168"]
    feature_cols.append("load_same_hour_last_week_diff")

    ts = out["timestamp"]
    hour, dow, doy = ts.dt.hour, ts.dt.dayofweek, ts.dt.dayofyear
    out["hour"] = hour
    out["month"] = ts.dt.month
    for name, values, period in (("hour", hour, 24), ("dow", dow, 7), ("doy", doy, 365.25)):
        out[f"{name}_sin"] = np.sin(2 * np.pi * values / period)
        out[f"{name}_cos"] = np.cos(2 * np.pi * values / period)
        feature_cols += [f"{name}_sin", f"{name}_cos"]
    feature_cols += ["hour", "month"] + CALENDAR_COLUMNS

    weather_cols = weather_cols if weather_cols is not None else WEATHER_BASE
    temp_col = weather_cols[0] if weather_cols else WEATHER_BASE[0]
    for col in weather_cols:
        feature_cols.append(col)
    out["cooling_degree"] = (out[temp_col] - 24).clip(lower=0)
    out["heating_degree"] = (18 - out[temp_col]).clip(lower=0)
    out["temp_lag_24"] = out[temp_col].shift(24)
    out["temp_roll24_mean"] = out[temp_col].shift(min_lag).rolling(24).mean()
    out["temp_x_hour_sin"] = out[temp_col] * out["hour_sin"]
    feature_cols += ["cooling_degree", "heating_degree", "temp_lag_24",
                     "temp_roll24_mean", "temp_x_hour_sin"]
    out["target_valid"] = ((out["is_interpolated"] == 0)
                           & (out["is_spike_suspect"] == 0)
                           & out["load_mw"].notna()).astype(int)
    return out, feature_cols


def split_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    ts = df["timestamp"]
    masks = {
        "train": (ts < "2019-01-01"),
        "validation": (ts >= "2019-01-01") & (ts < "2020-01-01"),
        "test": (ts >= "2020-01-01"),
    }
    assert not (masks["train"] & masks["validation"]).any()
    assert not (masks["validation"] & masks["test"]).any()
    return masks


def xy(df: pd.DataFrame, feature_cols: list[str], mask: pd.Series):
    sub = df[mask & (df["target_valid"] == 1)].dropna(subset=feature_cols)
    return sub, sub[feature_cols], sub["load_mw"]

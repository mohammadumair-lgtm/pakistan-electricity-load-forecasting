"""Evaluation harness: one definition of every metric, used by all models.

Author: Muhammad Umair Naveed
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clean(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[mask], y_pred[mask]


def mape(y_true, y_pred) -> float:
    y_true, y_pred = _clean(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred) / np.abs(y_true)) * 100)


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _clean(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = _clean(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def peak_metrics(timestamps, y_true, y_pred) -> dict:
    """Error at each day's actual peak hour, and peak magnitude error."""
    df = pd.DataFrame({"ts": pd.to_datetime(timestamps), "y": y_true, "p": y_pred})
    df = df.dropna()
    df["date"] = df["ts"].dt.normalize()
    idx = df.groupby("date")["y"].idxmax()
    peaks = df.loc[idx]
    return {
        "peak_hour_mape": mape(peaks["y"], peaks["p"]),
        "peak_magnitude_mae_mw": mae(peaks["y"], peaks["p"]),
        "peak_days": int(len(peaks)),
    }


def evaluate(timestamps, y_true, y_pred) -> dict:
    out = {"mape": mape(y_true, y_pred), "mae_mw": mae(y_true, y_pred),
           "rmse_mw": rmse(y_true, y_pred), "n": int(len(_clean(y_true, y_pred)[0]))}
    out.update(peak_metrics(timestamps, y_true, y_pred))
    return out


def interval_metrics(y_true, lower, upper) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
    y_true, lower, upper = y_true[mask], lower[mask], upper[mask]
    return {
        "coverage_pct": float(np.mean((y_true >= lower) & (y_true <= upper)) * 100),
        "mean_width_mw": float(np.mean(upper - lower)),
        "n": int(len(y_true)),
    }

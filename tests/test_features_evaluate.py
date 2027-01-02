import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import interval_metrics, mape, peak_metrics  # noqa: E402
from features import build_features, split_masks  # noqa: E402


def toy_frame(hours=24 * 400):
    ts = pd.date_range("2018-01-01", periods=hours, freq="h")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "timestamp": ts,
        "load_mw": 10000 + 2000 * np.sin(2 * np.pi * ts.hour / 24) + rng.normal(0, 50, hours),
        "is_interpolated": 0, "is_spike_suspect": 0,
        "weighted_no_karachi_temperature_c": 25 + 5 * np.sin(2 * np.pi * ts.hour / 24),
        "weighted_no_karachi_humidity_pct": 50.0,
        "weighted_no_karachi_apparent_temperature_c": 27.0,
    })


class TestFeatures(unittest.TestCase):
    def test_day_ahead_lags_never_use_same_day_load(self):
        df, cols = build_features(toy_frame(), "day_ahead")
        row = df.iloc[24 * 30]
        self.assertEqual(row["load_lag_24"], df.iloc[24 * 30 - 24]["load_mw"])
        self.assertNotIn("load_lag_1", cols)

    def test_splits_disjoint_and_chronological(self):
        df, _ = build_features(toy_frame(), "day_ahead")
        masks = split_masks(df)
        self.assertFalse((masks["train"] & masks["validation"]).any())
        self.assertLess(df.loc[masks["train"], "timestamp"].max(),
                        df.loc[masks["validation"], "timestamp"].min())


class TestEvaluate(unittest.TestCase):
    def test_mape(self):
        self.assertAlmostEqual(mape([100, 200], [110, 180]), 10.0)

    def test_peak_and_interval(self):
        ts = pd.date_range("2020-01-01", periods=48, freq="h")
        y = np.tile(np.arange(24, dtype=float) + 100, 2)
        peaks = peak_metrics(ts, y, y * 1.1)
        self.assertEqual(peaks["peak_days"], 2)
        self.assertAlmostEqual(peaks["peak_hour_mape"], 10.0)
        cov = interval_metrics([5, 15], [0, 0], [10, 10])
        self.assertEqual(cov["coverage_pct"], 50.0)


if __name__ == "__main__":
    unittest.main()

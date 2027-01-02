"""Unit tests for the weather download/merge logic (no network).

Author: Muhammad Umair Naveed, 2 January 2027.
Run: python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

import download_weather as dw


def fake_city(temp, humidity=50.0):
    stamps = dw.expected_timestamps()
    return {
        "hourly": {
            "time": [s[:13] + ":00" for s in stamps],
            "temperature_2m": [temp] * len(stamps),
            "relative_humidity_2m": [humidity] * len(stamps),
            "apparent_temperature": [temp] * len(stamps),
            "dew_point_2m": [temp - 10.0] * len(stamps),
        }
    }


class TestWeather(unittest.TestCase):
    def test_expected_grid_matches_load_window(self):
        stamps = dw.expected_timestamps()
        self.assertEqual(len(stamps), 46728)
        self.assertEqual(stamps[0], "2015-01-01 00:00:00")
        self.assertEqual(stamps[-1], "2020-04-30 23:00:00")

    def test_weighted_mean_ignores_missing(self):
        self.assertAlmostEqual(dw.weighted_mean([10.0, None, 20.0], [1, 5, 1]), 15.0)
        self.assertIsNone(dw.weighted_mean([None, None], [1, 1]))

    def test_url_has_all_vars_and_karachi_timezone(self):
        url = dw.city_url(31.5497, 74.3436)
        for var in dw.HOURLY_VARS:
            self.assertIn(var, url)
        self.assertIn("Asia%2FKarachi", url)

    def test_build_rows_weighting_and_no_karachi(self):
        # Karachi hot (40C), every other city 20C: population weighting
        # must sit above equal weighting, and excluding Karachi must
        # give exactly 20C.
        data = {name: fake_city(20.0) for name, *_ in dw.CITIES}
        data["karachi"] = fake_city(40.0)
        rows, summary = dw.build_rows(data)
        self.assertEqual(len(rows), 46728)
        row = rows[0]
        self.assertAlmostEqual(row["weighted_no_karachi_temperature_c"], 20.0)
        self.assertAlmostEqual(row["equal_weight_temperature_c"], 22.5)
        self.assertGreater(
            row["weighted_temperature_c"], row["equal_weight_temperature_c"]
        )
        self.assertEqual(summary["lahore"]["temperature_2m"]["missing"], 0)
        self.assertEqual(summary["lahore"]["duplicates"], 0)


if __name__ == "__main__":
    unittest.main()

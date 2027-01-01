"""Tests for src/clean_load.py against the 31 Dec 2026 cleaning design.

Author: Muhammad Umair Naveed
Date: 1 January 2027
"""

import os
import sys
import unittest
from datetime import datetime

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
    ),
)

from clean_load import clean_rows, parse_load, parse_timestamp  # noqa: E402


def row(date, hour, load):
    return {"DATE": date, "HOUR": str(hour), "SYSLOAD": str(load)}


class TestParsing(unittest.TestCase):
    def test_hour_1_is_midnight_and_hour_24_is_23_oclock(self):
        self.assertEqual(
            parse_timestamp("01/01/2015", 1), datetime(2015, 1, 1, 0)
        )
        self.assertEqual(
            parse_timestamp("01/01/2015", 24), datetime(2015, 1, 1, 23)
        )

    def test_hour_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            parse_timestamp("01/01/2015", 25)

    def test_load_with_thousands_separator_and_empty(self):
        self.assertEqual(parse_load("8,288"), 8288.0)
        self.assertIsNone(parse_load("  "))


class TestCleaningRules(unittest.TestCase):
    def clean(self, rows, hours=8):
        start = datetime(2015, 1, 1, 0)
        from datetime import timedelta

        return clean_rows(rows, start=start, end=start + timedelta(hours=hours - 1))

    def test_corrupted_and_out_of_window_rows_dropped(self):
        rows = [row("01/01/2015", h, 10000) for h in range(1, 9)]
        rows.append(row("31/12/1904", 1, ""))
        rows.append(row("02/01/2015", 1, ""))
        records, summary = self.clean(rows)
        self.assertEqual(summary["placeholder_rows_dropped"], 2)
        self.assertEqual(len(records), 8)
        self.assertTrue(
            all(
                datetime(2015, 1, 1) <= r["timestamp"] <= datetime(2015, 1, 1, 7)
                for r in records
            )
        )

    def test_duplicate_averaged_with_spread(self):
        rows = [row("01/01/2015", h, 10000) for h in range(1, 9)]
        rows.append(row("01/01/2015", 3, 12000))
        records, summary = self.clean(rows)
        duplicate = records[2]
        self.assertEqual(duplicate["load_mw"], 11000.0)
        self.assertEqual(duplicate["was_duplicate"], 1)
        self.assertEqual(duplicate["duplicate_spread_mw"], 2000.0)
        self.assertEqual(summary["duplicates_resolved"], 1)

    def test_short_gap_interpolated_and_flagged(self):
        rows = [
            row("01/01/2015", 1, 10000),
            row("01/01/2015", 4, 13000),
        ]
        records, summary = self.clean(rows, hours=4)
        self.assertEqual(
            [r["load_mw"] for r in records], [10000.0, 11000.0, 12000.0, 13000.0]
        )
        self.assertEqual(summary["hours_interpolated"], 2)
        self.assertEqual(summary["hours_left_missing"], 0)

    def test_empty_load_treated_as_short_gap(self):
        rows = [
            row("01/01/2015", 1, 10000),
            row("01/01/2015", 2, ""),
            row("01/01/2015", 3, 12000),
        ]
        records, _ = self.clean(rows, hours=3)
        self.assertEqual(records[1]["load_mw"], 11000.0)
        self.assertEqual(records[1]["is_interpolated"], 1)

    def test_gap_longer_than_three_hours_stays_missing(self):
        rows = [
            row("01/01/2015", 1, 10000),
            row("01/01/2015", 6, 15000),
        ]
        records, summary = self.clean(rows, hours=6)
        self.assertEqual(summary["hours_interpolated"], 0)
        self.assertEqual(summary["hours_left_missing"], 4)
        self.assertTrue(all(r["load_mw"] is None for r in records[1:5]))

    def test_low_collapse_hour_flagged_not_deleted(self):
        rows = [
            row("01/01/2015", 1, 9000),
            row("01/01/2015", 2, 473),
            row("01/01/2015", 3, 8000),
        ]
        records, summary = self.clean(rows, hours=3)
        self.assertEqual(records[1]["load_mw"], 473.0)
        self.assertEqual(records[1]["is_outlier_flagged"], 1)
        self.assertEqual(records[1]["is_spike_suspect"], 0)
        self.assertEqual(summary["outliers_flagged"], 1)

    def test_single_hour_spike_flagged_as_suspect(self):
        rows = [
            row("01/01/2015", 1, 15852),
            row("01/01/2015", 2, 24786),
            row("01/01/2015", 3, 14688),
        ]
        records, summary = self.clean(rows, hours=3)
        self.assertEqual(records[1]["is_outlier_flagged"], 1)
        self.assertEqual(records[1]["is_spike_suspect"], 1)
        self.assertEqual(summary["spike_suspects"], 1)

    def test_normal_peak_is_not_a_spike(self):
        rows = [
            row("01/01/2015", 1, 15000),
            row("01/01/2015", 2, 18000),
            row("01/01/2015", 3, 16000),
        ]
        records, _ = self.clean(rows, hours=3)
        self.assertEqual(records[1]["is_spike_suspect"], 0)


class TestRealFileCounts(unittest.TestCase):
    """The real NTDC file, cleaned end to end (executed 1 Jan 2027)."""

    @classmethod
    def setUpClass(cls):
        import csv

        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(base, "data", "raw", "NTDC_2015_2020.csv")) as fh:
            cls.records, cls.summary = clean_rows(list(csv.DictReader(fh)))

    def test_grid_is_continuous_and_inside_window(self):
        self.assertEqual(len(self.records), 46728)
        self.assertEqual(self.records[0]["timestamp"], datetime(2015, 1, 1))
        self.assertEqual(
            self.records[-1]["timestamp"], datetime(2020, 4, 30, 23)
        )

    def test_counts(self):
        s = self.summary
        self.assertEqual(s["rows_in"], 46632)
        self.assertEqual(s["placeholder_rows_dropped"], 24)
        self.assertEqual(s["duplicates_resolved"], 51)
        self.assertEqual(s["hours_interpolated"], 53)
        self.assertEqual(s["hours_left_missing"], 120)
        self.assertEqual(s["outliers_flagged"], 18)
        self.assertEqual(s["spike_suspects"], 1)
        self.assertEqual(
            s["observed_hours"] + s["hours_interpolated"] + s["hours_left_missing"],
            s["grid_hours"],
        )

    def test_known_spike_and_missing_leap_day(self):
        by_stamp = {r["timestamp"]: r for r in self.records}
        spike = by_stamp[datetime(2016, 7, 30, 0)]
        self.assertEqual(spike["load_mw"], 24786.0)
        self.assertEqual(spike["is_spike_suspect"], 1)
        leap = by_stamp[datetime(2016, 2, 29, 12)]
        self.assertIsNone(leap["load_mw"])
        self.assertEqual(leap["is_missing"], 1)


if __name__ == "__main__":
    unittest.main()

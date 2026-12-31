"""Raw-data contract tests for the NTDC load file.

Author: Muhammad Umair Naveed
Created: 31 December 2026

These tests pin down the facts the cleaning design
(reports/2026-12-31-cleaning-design.md) is built on, so that if the raw
file ever changes, the change is caught loudly instead of silently
invalidating the documented cleaning rules. Standard library only.

Run from the repository root:
    python -m unittest discover -s tests -v
"""
import csv
import pathlib
import unittest
from collections import Counter
from datetime import datetime, timedelta

RAW = (
    pathlib.Path(__file__).resolve().parent.parent
    / "data" / "raw" / "NTDC_2015_2020.csv"
)


def load_rows():
    with RAW.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def parse_timestamp(row):
    day = datetime.strptime(row["DATE"].strip(), "%d/%m/%Y")
    return day + timedelta(hours=int(row["HOUR"]) - 1)


class TestRawDataContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.columns, cls.rows = load_rows()

    def test_columns(self):
        self.assertEqual(self.columns, ["DATE", "HOUR", "SYSLOAD"])

    def test_row_count(self):
        self.assertEqual(len(self.rows), 46632)

    def test_hour_values_are_1_to_24(self):
        hours = {int(r["HOUR"]) for r in self.rows}
        self.assertEqual(hours, set(range(1, 25)))

    def test_hour_24_means_23_oclock(self):
        row = {"DATE": "01/01/2015", "HOUR": "24", "SYSLOAD": "1"}
        self.assertEqual(parse_timestamp(row), datetime(2015, 1, 1, 23))

    def test_one_corrupted_placeholder_row(self):
        corrupted = [r for r in self.rows if r["DATE"].strip() == "31/12/1904"]
        self.assertEqual(len(corrupted), 1)
        self.assertEqual(corrupted[0]["SYSLOAD"].strip(), "")

    def test_duplicate_timestamp_count(self):
        stamps = [
            parse_timestamp(r)
            for r in self.rows
            if 2015 <= parse_timestamp(r).year <= 2020
        ]
        duplicates = sum(v - 1 for v in Counter(stamps).values() if v > 1)
        self.assertEqual(duplicates, 51)

    def test_last_real_load_is_2020_04_30_23(self):
        real = [
            parse_timestamp(r)
            for r in self.rows
            if r["SYSLOAD"].strip() and 2015 <= parse_timestamp(r).year <= 2020
        ]
        self.assertEqual(max(real), datetime(2020, 4, 30, 23))
        self.assertEqual(min(real), datetime(2015, 1, 1, 0))


if __name__ == "__main__":
    unittest.main()

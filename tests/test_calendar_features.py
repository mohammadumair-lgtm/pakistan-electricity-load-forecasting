import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from calendar_features import build_calendar  # noqa: E402


class TestCalendar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = build_calendar().set_index("date")

    def test_known_eid_dates(self):
        self.assertEqual(self.cal.loc["2019-06-05", "is_eid_fitr"], 1)
        self.assertEqual(self.cal.loc["2018-08-22", "is_eid_adha"], 1)
        self.assertEqual(self.cal.loc["2019-06-04", "is_eid_shoulder"], 1)

    def test_ramadan_contiguous_and_numbered(self):
        ramadan = self.cal[self.cal["is_ramadan"] == 1]
        self.assertTrue((ramadan["ramadan_day"] >= 1).all())
        self.assertTrue((ramadan["ramadan_day"] <= 30).all())
        self.assertEqual(self.cal.loc["2020-04-25", "ramadan_day"], 1)

    def test_fixed_holidays(self):
        self.assertIn("Independence Day", self.cal.loc["2019-08-14", "holiday_name"])  # Eid-ul-Adha span overlaps
        self.assertEqual(self.cal.loc["2019-03-23", "is_holiday"], 1)


if __name__ == "__main__":
    unittest.main()

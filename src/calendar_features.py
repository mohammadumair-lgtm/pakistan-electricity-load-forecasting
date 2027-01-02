"""Pakistan calendar features, 2015-2020.

Author: Muhammad Umair Naveed

Fixed public holidays follow the Government of Pakistan public-holiday list
(Kashmir Day, Pakistan Day, Labour Day, Independence Day, Iqbal Day, Quaid Day).
Islamic dates are the dates observed in Pakistan (moon-sighting based), cross
checked against timeanddate.com Pakistan holiday pages and Calendarific
Pakistan pages (accessed during project build). Ramadan start = first fast
observed in Pakistan; Eid-ul-Fitr / Eid-ul-Adha = first day observed in
Pakistan. Holiday *spans* for the two Eids are modelled as the Eid day plus
the following two days, with explicit +/-1 day shoulder flags so the model can
learn the travel/recovery pattern instead of assuming it.
"""
from __future__ import annotations

import pandas as pd

# First fast (Ramadan day 1) and Eid-ul-Fitr day 1, as observed in Pakistan.
RAMADAN_START = {
    2015: "2015-06-19", 2016: "2016-06-07", 2017: "2017-05-28",
    2018: "2018-05-17", 2019: "2019-05-07", 2020: "2020-04-25",
}
EID_FITR = {
    2015: "2015-07-17", 2016: "2016-07-06", 2017: "2017-06-26",
    2018: "2018-06-16", 2019: "2019-06-05", 2020: "2020-05-24",
}
EID_ADHA = {
    2015: "2015-09-25", 2016: "2016-09-13", 2017: "2017-09-02",
    2018: "2018-08-22", 2019: "2019-08-12", 2020: "2020-08-01",
}
# 10th Muharram (Ashura) and 12th Rabi-ul-Awwal (Eid Milad-un-Nabi), Pakistan.
ASHURA = {
    2015: "2015-10-24", 2016: "2016-10-12", 2017: "2017-10-01",
    2018: "2018-09-21", 2019: "2019-09-10",
}
EID_MILAD = ["2015-01-04", "2015-12-24", "2016-12-12", "2017-12-01",
             "2018-11-21", "2019-11-10", "2020-10-30"]

FIXED_HOLIDAYS = {
    (2, 5): "Kashmir Day",
    (3, 23): "Pakistan Day",
    (5, 1): "Labour Day",
    (8, 14): "Independence Day",
    (11, 9): "Iqbal Day",
    (12, 25): "Quaid Day",
}


def build_calendar(start: str = "2015-01-01", end: str = "2020-04-30") -> pd.DataFrame:
    """One row per day with Pakistan calendar flags."""
    dates = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame({"date": dates})
    cal["day_of_week"] = cal["date"].dt.dayofweek
    cal["is_weekend"] = (cal["day_of_week"] >= 5).astype(int)
    cal["is_friday"] = (cal["day_of_week"] == 4).astype(int)

    holiday_name = {}

    def add_holiday(day, name):
        # Overlapping holidays (e.g. Eid-ul-Adha span over Independence Day
        # in 2019) keep both names instead of overwriting.
        if day in holiday_name and name not in holiday_name[day]:
            holiday_name[day] = holiday_name[day] + " + " + name
        else:
            holiday_name.setdefault(day, name)

    for d in dates:
        name = FIXED_HOLIDAYS.get((d.month, d.day))
        if name:
            add_holiday(d, name)
    for d in EID_MILAD:
        add_holiday(pd.Timestamp(d), "Eid Milad-un-Nabi")
    for d in ASHURA.values():
        add_holiday(pd.Timestamp(d), "Ashura")
        add_holiday(pd.Timestamp(d) - pd.Timedelta(days=1), "9th Muharram")
    for label, table in (("Eid-ul-Fitr", EID_FITR), ("Eid-ul-Adha", EID_ADHA)):
        for d in table.values():
            for offset in range(3):
                add_holiday(pd.Timestamp(d) + pd.Timedelta(days=offset), label)

    cal["holiday_name"] = cal["date"].map(holiday_name).fillna("")
    cal["is_holiday"] = (cal["holiday_name"] != "").astype(int)

    cal["is_ramadan"] = 0
    cal["ramadan_day"] = 0
    for year, start_s in RAMADAN_START.items():
        r_start = pd.Timestamp(start_s)
        r_end = pd.Timestamp(EID_FITR[year]) - pd.Timedelta(days=1)
        mask = (cal["date"] >= r_start) & (cal["date"] <= r_end)
        cal.loc[mask, "is_ramadan"] = 1
        cal.loc[mask, "ramadan_day"] = (cal.loc[mask, "date"] - r_start).dt.days + 1

    for col, table in (("is_eid_fitr", EID_FITR), ("is_eid_adha", EID_ADHA)):
        days = set()
        for d in table.values():
            for offset in range(3):
                days.add(pd.Timestamp(d) + pd.Timedelta(days=offset))
        cal[col] = cal["date"].isin(days).astype(int)

    # Shoulder flags: day before / day after each Eid span.
    cal["is_eid_shoulder"] = 0
    for table in (EID_FITR, EID_ADHA):
        for d in table.values():
            for offset in (-1, 3):
                cal.loc[cal["date"] == pd.Timestamp(d) + pd.Timedelta(days=offset),
                        "is_eid_shoulder"] = 1
    cal["is_ashura"] = cal["date"].isin(
        [pd.Timestamp(d) for d in ASHURA.values()]).astype(int)
    return cal


CALENDAR_COLUMNS = ["day_of_week", "is_weekend", "is_friday", "is_holiday",
                    "is_ramadan", "ramadan_day", "is_eid_fitr", "is_eid_adha",
                    "is_eid_shoulder", "is_ashura"]


def add_calendar_features(df: pd.DataFrame, time_col: str = "timestamp") -> pd.DataFrame:
    """Merge daily calendar flags onto an hourly frame (by calendar date)."""
    cal = build_calendar(str(df[time_col].min().date()), str(df[time_col].max().date()))
    out = df.copy()
    out["_date"] = out[time_col].dt.normalize()
    out = out.merge(cal[["date"] + CALENDAR_COLUMNS], left_on="_date",
                    right_on="date", how="left").drop(columns=["_date", "date"])
    return out


if __name__ == "__main__":
    cal = build_calendar()
    cal.to_csv("data/processed/pakistan_calendar_2015_2020.csv", index=False)
    print(f"calendar rows={len(cal)} ramadan_days={cal['is_ramadan'].sum()} "
          f"holidays={cal['is_holiday'].sum()} eid_fitr_days={cal['is_eid_fitr'].sum()}")

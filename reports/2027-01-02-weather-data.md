# Weather data — 8 cities from Open-Meteo ERA5

**Author:** Muhammad Umair Naveed
**Date:** 2 January 2027
**Project:** Pakistan Electricity Load Forecasting

> © 2027 Muhammad Umair Naveed — Pakistan Electricity Load Forecasting.
> Weather data: Open-Meteo Historical Weather API (ERA5 reanalysis,
> Copernicus), CC BY 4.0, https://open-meteo.com/en/docs/historical-weather-api

## What was done

`src/download_weather.py` (standard library only, retry with backoff,
raw JSON cached per city in `data/raw/weather/` and never re-downloaded
while the cache exists) fetched hourly `temperature_2m`,
`relative_humidity_2m`, `apparent_temperature` and `dew_point_2m` for
2015-01-01 to 2020-04-30, timezone Asia/Karachi, for eight cities, and
built `data/processed/weather_hourly.csv`.

| City | Lat | Lon | Approx. 2017 census pop. (M, weight only) | Temp range °C |
|---|---|---|---|---|
| Lahore | 31.5497 | 74.3436 | 11.13 | 1.2 to 46.2 |
| Karachi | 24.8607 | 67.0011 | 14.91 | 9.6 to 41.4 |
| Islamabad | 33.7294 | 73.0931 | 1.01 | 0.6 to 43.8 |
| Faisalabad | 31.4504 | 73.1350 | 3.20 | 1.5 to 44.8 |
| Multan | 30.1575 | 71.5249 | 1.87 | 2.3 to 45.5 |
| Peshawar | 34.0151 | 71.5805 | 1.97 | -1.1 to 46.6 |
| Quetta | 30.1798 | 66.9750 | 1.00 | -7.0 to 37.8 |
| Rawalpindi | 33.5651 | 73.0169 | 2.10 | 0.6 to 44.4 |

Populations are approximate 2017-census city figures used only as
relative weights; small errors in them do not move the weighted series
materially, and the equal-weight series is kept to bound that
sensitivity.

## Integrity results (executed run, 2 January 2027)

- Every city returned exactly **46,728 hours**: 0 duplicates,
  0 missing temperature hours, 0 missing humidity hours,
  0 out-of-physical-range temperatures.
- Weather timestamps align **exactly 1:1** with
  `data/processed/load_hourly_clean.csv` (46,728 hours,
  2015-01-01 00:00 to 2020-04-30 23:00) — verified in the script.
- All 25 unit tests pass (`python -m unittest discover -s tests`),
  including 4 new weather tests (grid, weighting, missing handling,
  Karachi-exclusion).

## Three national aggregates, and why

The NTDC load series **excludes K-Electric (Karachi)**, yet Karachi is
the largest city, so a straight population weighting lets Karachi's
mild coastal weather dominate a series whose load Karachi never
contributed to. The processed file therefore carries three versions of
temperature, humidity, apparent temperature and dew point:

1. `weighted_*` — population-weighted, all 8 cities (original plan).
2. `equal_weight_*` — simple mean of the 8 cities.
3. `weighted_no_karachi_*` — population-weighted over the other 7.

The ablation stage (12 January) will decide by forecast error which
weighting earns its place; nothing is assumed now.

## First descriptive check (not a forecast result)

Pearson correlation with hourly load over the full period:

| Series | Mean °C | Correlation with load |
|---|---|---|
| Population-weighted temperature | 24.06 | 0.746 |
| Equal-weight temperature | 22.34 | 0.778 |
| Weighted, excluding Karachi | 22.78 | 0.773 |
| Lahore temperature alone | 23.32 | 0.755 |
| Population-weighted humidity | 63.52% | -0.08 |

The Karachi-inclusive weighting already looks weakest descriptively,
which supports keeping the alternatives. Sanity check: June 15:00
averages 16,923 MW at 35.8 °C weighted temperature — the expected
summer-afternoon peak pattern. Correlation is not forecast value;
the weather ablation will measure the real contribution.

## Limitations

- ERA5 is reanalysis (model-assimilated), not station observation.
- At forecast time the model will use observed ERA5 weather for the
  forecast day as a proxy for a weather forecast; this assumption is
  stated in the README and will be repeated in the paper.
- City-point weather cannot capture load-weighted microclimates;
  weighting choice is therefore tested, not asserted.

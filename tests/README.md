# Tests

Author: Muhammad Umair Naveed

Run from the repository root:

```bash
python -m unittest discover -s tests -v
```

- `test_raw_data_contract.py` — pins the verified facts about the raw NTDC
  file that the cleaning design (`reports/2026-12-31-cleaning-design.md`)
  depends on: columns, row count, HOUR 1–24 convention, the one corrupted
  placeholder row, 51 duplicate timestamps, and the real data span
  2015-01-01 00:00 → 2020-04-30 23:00.
- Cleaning, feature and metric unit tests are added alongside the modules
  they cover, per `PROJECT_PLAN.md`. Tests must pass before every commit.

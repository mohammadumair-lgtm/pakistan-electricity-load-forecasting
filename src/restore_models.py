"""Reassemble quantile model files split for upload size limits.

Author: Muhammad Umair Naveed. Run once after cloning if
models/lightgbm_quantile_*.txt are missing but .part1/.part2 exist.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for q in (10, 50, 90):
    target = ROOT / "models" / f"lightgbm_quantile_{q}.txt"
    if not target.exists():
        parts = [ROOT / "models" / f"lightgbm_quantile_{q}.txt.part{i}" for i in (1, 2)]
        target.write_bytes(b"".join(p.read_bytes() for p in parts))
        print("restored", target.name)

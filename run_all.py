"""Full pipeline, in order. Author: Muhammad Umair Naveed.

Usage (repository root):  python run_all.py [--skip-download]
Stages: clean load -> weather -> calendar -> EDA -> train/evaluate ->
result figures -> paper. Download stages use caches and never re-download
while raw files exist.
"""
import subprocess
import sys

STAGES = [
    ("Clean NTDC load", ["src/clean_load.py"]),
    ("Weather download/build", ["src/download_weather.py"]),
    ("Pakistan calendar", ["src/calendar_features.py"]),
    ("EDA figures and tables", ["src/eda.py"]),
    ("Train and evaluate model ladder", ["src/train_all.py"]),
    ("Result figures", ["src/make_figures.py"]),
    ("Research paper (Markdown + PDF)", ["paper/build_paper.py"]),
]


def main():
    for name, script in STAGES:
        print(f"\n=== {name}: {script[0]} ===", flush=True)
        subprocess.run([sys.executable, *script], check=True)
    print("\nAll stages complete. Results in results/, figures in figures/, "
          "paper in paper/.")


if __name__ == "__main__":
    main()

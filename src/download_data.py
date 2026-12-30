"""Download NTDC hourly load data (CC0, Zenodo record 24023127).

Author: Muhammad Umair Naveed
Created: 30 December 2026
"""
import pathlib, sys, urllib.request

URL = "https://zenodo.org/records/24023127/files/NTDC_2015_2020.csv?download=1"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" / "NTDC_2015_2020.csv"

def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
    except Exception as e:
        print(f"Download failed: {e}")
        print(f"Source: {URL}")
        return 1
    if data[:15].lower().startswith(b"<!doctype") or b"<html" in data[:500].lower():
        print("Download returned HTML, not CSV (host may be restricting this network).")
        return 1
    OUT.write_bytes(data)
    print(f"Saved {len(data)} bytes to {OUT}")
    return 0

if __name__ == "__main__":
    sys.exit(main())

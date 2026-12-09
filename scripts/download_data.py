"""Download the raw ATP match files (2015–2025) from the TennisMyLife database and combine them.

Run from the repository root:  python scripts/download_data.py
Output: data/raw/atp_matches_2015_2025_combined.csv  (30,717 matches when downloaded on 2026-12-08)

Source: https://github.com/Tennismylife/TML-Database (one CSV per season).
The database is maintained by its authors and may be revised; if the row count differs
from 30,717, the files have changed since this project was run.
"""
from pathlib import Path

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/Tennismylife/TML-Database/master/{year}.csv"
YEARS = range(2015, 2026)
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "atp_matches_2015_2025_combined.csv"


def main():
    frames = []
    for year in YEARS:
        df = pd.read_csv(BASE_URL.format(year=year), dtype=str, keep_default_na=False)  # keep the text exactly as published
        df.insert(0, "source_year", str(year))
        frames.append(df)
        print(f"{year}: {len(df):,} matches")
    combined = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT, index=False)
    print(f"Saved {len(combined):,} matches to {OUT}")


if __name__ == "__main__":
    main()

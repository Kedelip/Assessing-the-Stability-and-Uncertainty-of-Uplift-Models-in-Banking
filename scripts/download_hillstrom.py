# Downloads the open Hillstrom dataset to data/hillstrom.csv.
# Run:  python scripts/download_hillstrom.py
# If the file is already there, it is not downloaded again; only its size is shown.

from pathlib import Path

import pandas as pd

# the same address that scikit-uplift uses (sklift.datasets.fetch_hillstrom)
URL = "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz"

ROOT = Path(__file__).resolve().parent.parent      # repository root
OUT = ROOT / "data" / "hillstrom.csv"

if OUT.exists():
    print("File already exists:", OUT)
else:
    print("Downloading", URL)
    OUT.parent.mkdir(exist_ok=True)
    pd.read_csv(URL).to_csv(OUT, index=False)
    print("Saved to", OUT)

df = pd.read_csv(OUT)
print("Rows:", len(df), "| columns:", df.shape[1])
print("Columns:", list(df.columns))
print("Groups (segment):")
print(df["segment"].value_counts().to_string())

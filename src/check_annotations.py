
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

for filename in ["WRKY.tsv", "NAC.tsv", "HSP70.tsv"]:
    path = RAW / filename
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")

    print(f"\n{'=' * 15} {filename} {'=' * 15}")
    print("Total rows:", len(df))

    for col in ["Reviewed", "Protein families", "Protein names"]:
        if col not in df.columns:
            print(f"\nColumn missing: {col}")
            continue

        print(f"\n--- {col} ---")
        if col == "Reviewed":
            print(df[col].value_counts().to_string())
        else:
            for value in df[col].head(10):
                print(value[:200] if value else "(empty)")

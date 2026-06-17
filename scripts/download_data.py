"""Download the UCI Appliances Energy Prediction dataset.

Preferred usage:
    python scripts/download_data.py

The script tries ucimlrepo first. If this fails, download the CSV manually from:
https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
and place energydata_complete.csv in data/raw/.
"""
from pathlib import Path
import sys

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT = RAW_DIR / "energydata_complete.csv"

try:
    from ucimlrepo import fetch_ucirepo
    import pandas as pd
    ds = fetch_ucirepo(id=374)
    X = ds.data.features.copy()
    y = ds.data.targets.copy()
    # ucimlrepo may keep date in features or original; preserve known structure if available.
    df = pd.concat([X, y], axis=1)
    if "date" in df.columns:
        df["date"] = (
            df["date"]
            .astype(str)
            .str.replace(r"^(\d{4}-\d{2}-\d{2})(\d{2}:\d{2}:\d{2})$", r"\1 \2", regex=True)
        )
    # If target is appended at the end, move Appliances/lights near front only when present.
    df.to_csv(OUT, index=False)
    print(f"Saved: {OUT}")
except Exception as exc:
    print("Automatic download failed.")
    print(f"Reason: {exc}")
    print("Manual step: download energydata_complete.csv from the UCI page and put it in data/raw/.")
    sys.exit(1)

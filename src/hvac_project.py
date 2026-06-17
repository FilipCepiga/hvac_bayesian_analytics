from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd

ROOM_T_COLS = [f"T{i}" for i in range(1, 10)]
ROOM_RH_COLS = [f"RH_{i}" for i in range(1, 10)]

@dataclass
class PreparedData:
    df: pd.DataFrame
    X1_cols: list[str]
    X2_cols: list[str]


def load_data(project_root: Path, allow_sample: bool = False) -> pd.DataFrame:
    raw = project_root / "data" / "raw" / "energydata_complete.csv"
    sample = project_root / "data" / "sample" / "energydata_sample.csv"
    if raw.exists():
        path = raw
    elif allow_sample and sample.exists():
        path = sample
    else:
        raise FileNotFoundError(
            "Full UCI data not found at data/raw/energydata_complete.csv. "
            "Run scripts/download_data.py or download it manually from UCI. "
            "For a smoke test only, call load_data(..., allow_sample=True)."
        )
    df = pd.read_csv(path)
    df.attrs["source_path"] = str(path)
    return df


def preprocess(df: pd.DataFrame, freq: str = "1h") -> PreparedData:
    df = df.copy()
    df["date"] = (
        df["date"]
        .astype(str)
        .str.replace(r"^(\d{4}-\d{2}-\d{2})(\d{2}:\d{2}:\d{2})$", r"\1 \2", regex=True)
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H:%M:%S")
    df = df.sort_values("date")
    # Aggregate from 10-minute to hourly data to make MCMC faster.
    numeric_cols = [c for c in df.columns if c != "date"]
    df = df.set_index("date")[numeric_cols].resample(freq).mean().dropna().reset_index()

    existing_t = [c for c in ROOM_T_COLS if c in df.columns]
    existing_rh = [c for c in ROOM_RH_COLS if c in df.columns]
    df["T_inside_avg"] = df[existing_t].mean(axis=1)
    df["RH_inside_avg"] = df[existing_rh].mean(axis=1)
    outside_col = "T_out" if "T_out" in df.columns else "T6"
    df["DeltaT"] = df["T_inside_avg"] - df[outside_col]
    df["hour"] = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.dayofweek
    df["weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["y_raw"] = df["Appliances"]
    df["y_log"] = np.log1p(df["Appliances"])

    x1 = [outside_col, "RH_out", "DeltaT", "Windspeed", "weekend", "hour_sin", "hour_cos"]
    optional = ["Press_mm_hg", "Visibility", "Tdewpoint", "RH_inside_avg"]
    x2 = x1 + [c for c in optional if c in df.columns]

    # Standardize target and continuous predictors. Binary/cyclic variables stay as-is or already bounded.
    y_mean = df["y_log"].mean()
    y_sd = df["y_log"].std()
    df["y"] = (df["y_log"] - y_mean) / y_sd
    df.attrs["y_mean"] = float(y_mean)
    df.attrs["y_sd"] = float(y_sd)

    for col in sorted(set(x1 + x2)):
        if col == "weekend" or col.startswith("hour_"):
            df[col + "_std"] = df[col]
        else:
            mu = df[col].mean()
            sd = df[col].std()
            df[col + "_std"] = (df[col] - mu) / sd
            df.attrs[f"{col}_mean"] = float(mu)
            df.attrs[f"{col}_sd"] = float(sd)
    x1_std = [c + "_std" for c in x1]
    x2_std = [c + "_std" for c in x2]
    df["y_lag"] = df["y"].shift(1)
    df = df.dropna().reset_index(drop=True)
    df["hour_id"] = df["hour"].astype(int) + 1
    df["day_id"] = df["day_of_week"].astype(int) + 1
    return PreparedData(df=df, X1_cols=x1_std, X2_cols=x2_std)


def build_stan_data(prep: PreparedData, model: int = 1, max_n: int | None = None, prior_only: int = 0) -> dict:
    df = prep.df.copy()
    if max_n is not None and len(df) > max_n:
        # Optional deterministic subset for smoke tests or very constrained hardware.
        idx = np.linspace(0, len(df) - 1, max_n).astype(int)
        df = df.iloc[idx].reset_index(drop=True)
    if model == 1:
        X_cols = prep.X1_cols
        return {"N": len(df), "K": len(X_cols), "X": df[X_cols].to_numpy(), "y": df["y"].to_numpy(), "prior_only": prior_only}
    X_cols = prep.X2_cols
    return {
        "N": len(df), "K": len(X_cols), "H": 24, "D": 7,
        "X": df[X_cols].to_numpy(), "y": df["y"].to_numpy(), "y_lag": df["y_lag"].to_numpy(),
        "hour_id": df["hour_id"].astype(int).to_numpy(), "day_id": df["day_id"].astype(int).to_numpy(),
        "prior_only": prior_only,
    }

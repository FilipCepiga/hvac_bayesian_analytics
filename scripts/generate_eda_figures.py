from pathlib import Path
import sys
import numpy as np
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(PROJECT_ROOT / "src"))
from hvac_project import load_data, preprocess

FIG = PROJECT_ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

raw_df = load_data(PROJECT_ROOT)
print(f"Using data source: {raw_df.attrs.get('source_path', 'unknown')}")
prep = preprocess(raw_df)
df = prep.df.copy()

plt.figure(figsize=(11, 4))
plt.plot(df["date"], df["Appliances"], linewidth=0.8)
plt.title("Appliance energy consumption over time")
plt.xlabel("Date")
plt.ylabel("Appliances energy consumption [Wh]")
plt.tight_layout()
plt.savefig(FIG / "01_energy_time_series.png", dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
plt.hist(df["Appliances"], bins=40)
plt.title("Distribution of appliance energy consumption")
plt.xlabel("Appliances energy consumption [Wh]")
plt.ylabel("Number of observations")
plt.tight_layout()
plt.savefig(FIG / "02_energy_distribution.png", dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
plt.hist(df["y_log"], bins=40)
plt.title("Distribution after log transformation")
plt.xlabel("log(Appliances + 1)")
plt.ylabel("Number of observations")
plt.tight_layout()
plt.savefig(FIG / "03_log_energy_distribution.png", dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
plt.scatter(df["DeltaT"], df["Appliances"], s=10, alpha=0.45)
plt.title("Energy consumption versus indoor-outdoor temperature difference")
plt.xlabel("Average indoor temperature - outdoor temperature [°C]")
plt.ylabel("Appliances energy consumption [Wh]")
plt.tight_layout()
plt.savefig(FIG / "04_energy_vs_delta_temperature.png", dpi=180)
plt.close()

hourly = df.groupby("hour")["Appliances"].agg(["mean", "median"]).reset_index()
plt.figure(figsize=(8, 5))
plt.plot(hourly["hour"], hourly["mean"], marker="o", label="Mean")
plt.plot(hourly["hour"], hourly["median"], marker="s", label="Median")
plt.title("Daily profile of appliance energy consumption")
plt.xlabel("Hour of day")
plt.ylabel("Appliances energy consumption [Wh]")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "05_hourly_energy_profile.png", dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
week = df.groupby("day_of_week")["Appliances"].mean().reset_index()
plt.bar(week["day_of_week"], week["Appliances"])
plt.title("Average energy consumption by day of week")
plt.xlabel("Day of week (0=Monday, 6=Sunday)")
plt.ylabel("Mean appliances energy consumption [Wh]")
plt.tight_layout()
plt.savefig(FIG / "06_day_of_week_energy.png", dpi=180)
plt.close()

cols = ["Appliances", "T_inside_avg", "RH_inside_avg", "T_out" if "T_out" in df.columns else "T6", "RH_out", "Windspeed", "DeltaT"]
cols = [c for c in cols if c in df.columns]
corr = df[cols].corr()
plt.figure(figsize=(8, 6))
im = plt.imshow(corr, aspect="auto")
plt.colorbar(im, label="Pearson correlation")
plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
plt.yticks(range(len(cols)), cols)
plt.title("Correlation matrix for selected variables")
plt.tight_layout()
plt.savefig(FIG / "07_selected_variable_correlation.png", dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
plt.scatter(df["T_inside_avg"], df["RH_inside_avg"], s=10, alpha=0.4)
plt.title("Indoor thermal conditions")
plt.xlabel("Average indoor temperature [°C]")
plt.ylabel("Average indoor relative humidity [%]")
plt.tight_layout()
plt.savefig(FIG / "08_indoor_conditions.png", dpi=180)
plt.close()

roll = df.set_index("date")["Appliances"].rolling(24, min_periods=4).mean()
plt.figure(figsize=(11, 4))
plt.plot(df["date"], df["Appliances"], linewidth=0.5, label="Observed")
plt.plot(roll.index, roll.values, linewidth=1.5, label="24-hour rolling mean")
plt.title("Observed energy consumption and 24-hour rolling mean")
plt.xlabel("Date")
plt.ylabel("Appliances energy consumption [Wh]")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "09_energy_rolling_mean.png", dpi=180)
plt.close()

# Simple robust baseline anomaly visualization for pre-model report.
median = df["Appliances"].rolling(24, min_periods=4).median()
mad = (df["Appliances"] - median).abs().rolling(24, min_periods=4).median()
score = (df["Appliances"] - median).abs() / (1.4826 * mad.replace(0, np.nan))
anom = score > 3
plt.figure(figsize=(11, 4))
plt.plot(df["date"], df["Appliances"], linewidth=0.6, label="Observed")
plt.scatter(df.loc[anom, "date"], df.loc[anom, "Appliances"], s=14, label="Robust preliminary anomaly")
plt.title("Preliminary anomaly candidates from robust rolling baseline")
plt.xlabel("Date")
plt.ylabel("Appliances energy consumption [Wh]")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "10_preliminary_anomaly_candidates.png", dpi=180)
plt.close()

print(f"Generated EDA figures in {FIG}")

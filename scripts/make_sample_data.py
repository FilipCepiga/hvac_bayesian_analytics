"""Create a small synthetic sample with the same core columns as UCI Appliances.
This is only for pipeline smoke-testing when the real dataset is not downloaded yet.
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1500
date = pd.date_range("2016-01-11", periods=N, freq="10min")
hour = (date.hour + date.minute / 60).to_numpy()
weekend = np.asarray(date.dayofweek >= 5, dtype=int)
T_out = 6 + 7*np.sin(2*np.pi*(date.dayofyear.to_numpy()-30)/365) + 2*np.sin(2*np.pi*hour/24) + rng.normal(0,1,N)
T_inside_base = 20 + 1.2*np.sin(2*np.pi*(hour-6)/24)
RH_out = 70 + 10*np.sin(2*np.pi*hour/24) + rng.normal(0,4,N)
wind = np.maximum(0, 3 + rng.normal(0,1,N))
pressure = 755 + rng.normal(0,4,N)
visibility = 35 + rng.normal(0,5,N)
Tdewpoint = T_out - rng.uniform(2,7,N)
activity = 0.6*np.exp(-((hour-7.5)/1.8)**2) + 0.9*np.exp(-((hour-19)/3)**2) + 0.25*weekend
hvac_load = 6*np.maximum(0, 19 - T_out) + 4*np.maximum(0, T_out - 24)
base_energy = 45 + 35*activity + hvac_load + rng.normal(0,8,N)
# Inject abnormal operating periods: high energy consumption under normal weather.
anomaly_idx = np.r_[np.arange(410,450), np.arange(920,960), np.arange(1260,1280)]
base_energy[anomaly_idx] += rng.normal(70, 10, len(anomaly_idx))
Appliances = np.maximum(10, base_energy)
lights = np.maximum(0, 10 + 20*activity + rng.normal(0,5,N))

df = pd.DataFrame({"date": date, "Appliances": Appliances, "lights": lights})
for i in range(1,10):
    df[f"T{i}"] = T_inside_base + rng.normal(0,0.5,N) + (i-5)*0.15
    df[f"RH_{i}"] = 45 + 0.18*RH_out + rng.normal(0,2,N) + (i-5)*0.2
# UCI has T6/RH_6 as outside north-side measurements; overwrite with realistic outdoor-side values.
df["T6"] = T_out + rng.normal(0,0.5,N)
df["RH_6"] = RH_out + rng.normal(0,2,N)
df["T_out"] = T_out
df["Press_mm_hg"] = pressure
df["RH_out"] = RH_out
df["Windspeed"] = wind
df["Visibility"] = visibility
df["Tdewpoint"] = Tdewpoint
df["rv1"] = rng.random(N)
df["rv2"] = rng.random(N)
out = Path(__file__).resolve().parents[1] / "data" / "sample" / "energydata_sample.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"Saved sample data to {out}")

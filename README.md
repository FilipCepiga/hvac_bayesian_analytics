# Bayesian Detection of Abnormal HVAC Operation in a Smart Building

This repository contains a complete Data Analytics project implemented in Python and Stan. The goal is to model normal energy consumption of a smart building and detect abnormal HVAC/building operation using posterior predictive uncertainty.

## Topic

**Polish:** Bayesowskie wykrywanie nienormalnej pracy HVAC w inteligentnym budynku  
**English:** Bayesian Detection of Abnormal HVAC Operation in a Smart Building

## Dataset

Dataset: **UCI Appliances Energy Prediction**  
Source: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

The dataset contains 10-minute measurements collected for approximately 4.5 months in a low-energy house. It includes appliance energy consumption, lighting energy consumption, indoor temperature and humidity measurements from multiple rooms, and outdoor weather variables.

## Main idea

The dataset does not contain explicit HVAC fault labels. Therefore, abnormal operation is defined probabilistically: an observation is considered abnormal when the observed energy consumption has very low posterior predictive probability under a model of normal building operation.

## Models

1. **Model 1: Bayesian normal regression** for log appliance energy consumption.
2. **Model 2: Bayesian Student-t time-series model** with lagged response and hour/day effects.

The second model is more realistic because it captures temporal inertia, daily schedules and heavy-tailed deviations.

## How to run

```bash
pip install -r requirements.txt
python scripts/download_data.py      # preferred, downloads UCI data
# or, for a smoke test without internet:
python scripts/make_sample_data.py
python scripts/generate_eda_figures.py
jupyter lab notebooks/01_bayesian_hvac_abnormal_operation.ipynb
```

If `download_data.py` fails, download `energydata_complete.csv` manually from the UCI page and place it in `data/raw/`.

## Project structure

```text
data/
  raw/                 # original UCI CSV, not committed by default
  sample/              # synthetic sample for smoke tests
models/                # Stan models
notebooks/             # main project notebook
outputs/figures/       # generated plots
outputs/tables/        # summaries and model comparison tables
report/                # written report in Markdown
presentation/          # presentation outline
scripts/               # data download and figure scripts
src/                   # preprocessing utilities
```

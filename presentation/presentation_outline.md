# Presentation outline

## Slide 1 — Title
Bayesian Detection of Abnormal HVAC Operation in a Smart Building

## Slide 2 — Engineering problem
- Smart building energy consumption should follow weather, indoor conditions and time schedule.
- Abnormal energy consumption can indicate HVAC inefficiency, wrong schedule or sensor problems.
- We model normal behaviour and detect unlikely observations.

## Slide 3 — Dataset
- UCI Appliances Energy Prediction.
- Full 10-minute dataset for approximately 4.5 months.
- Appliance energy, lighting, indoor temperature/humidity and outdoor weather.

## Slide 4 — Preprocessing
- Hourly aggregation of the full time span.
- log(Appliances + 1).
- Average indoor temperature/humidity.
- DeltaT = indoor temperature - outdoor temperature.
- Time features and standardization.

## Slide 5 — Model 1
- Bayesian normal regression.
- Simple, interpretable baseline.
- Predictors: weather, DeltaT, weekend and hour features.

## Slide 6 — Model 2
- Student-t time-series model.
- Adds lagged response and hour/day effects.
- Robust to outliers.

## Slide 7 — Priors
- Weakly informative priors on standardized scale.
- Regularizing priors for coefficients.
- Prior predictive checks verify realistic simulated measurements.

## Slide 8 — Posterior predictive checks
- Compare observations with posterior predictive intervals.
- Identify points outside 90/95/99% intervals.

## Slide 9 — Anomaly detection
- AnomalyScore = two-sided posterior predictive tail probability.
- Low score means observed consumption is unlikely under normal operation.

## Slide 10 — Model comparison
- WAIC and PSIS-LOO.
- Check Pareto-k warnings.
- Select model based on predictive performance and interpretability.

## Slide 11 — Engineering conclusions
- Bayesian model gives uncertainty-aware abnormal operation detection.
- Useful for building energy management and predictive maintenance.

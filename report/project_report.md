# Bayesian Detection of Abnormal HVAC Operation in a Smart Building

## 1. Problem formulation

The project addresses abnormal operation detection in a smart building. The goal is to model normal appliance energy consumption using IoT sensor data and outdoor weather conditions. The model is then used to identify time periods in which observed consumption is unlikely under the posterior predictive distribution.

The engineering motivation is predictive maintenance and energy management for HVAC/building systems. Unexpectedly high energy consumption may indicate inefficient HVAC regulation, operation outside schedule, a sensor problem, occupant-related anomaly, or another abnormal operating condition. Since the dataset does not include explicit fault labels, the task is formulated as unsupervised Bayesian anomaly detection based on posterior predictive probability.

## 2. Dataset

Dataset: **UCI Appliances Energy Prediction**.

The project uses the full UCI Appliances Energy Prediction CSV. The dataset contains observations collected every 10 minutes for approximately 4.5 months in a low-energy house. It includes appliance energy consumption, lighting energy consumption, temperature and humidity from multiple rooms, and outdoor weather variables.

Input data include:

- timestamp,
- appliance energy consumption in Wh,
- lighting energy consumption in Wh,
- indoor temperatures T1–T9,
- indoor relative humidity RH_1–RH_9,
- outdoor weather variables: outdoor temperature, humidity, pressure, wind speed, visibility and dew point.

The target variable is transformed as:

```text
y_t = log(Appliances_t + 1)
```

This transformation is justified because energy consumption is positive and right-skewed.

## 3. Preprocessing

Preprocessing consists of:

1. parsing the timestamp and sorting the time series,
2. aggregating the complete 10-minute series to hourly resolution to reduce MCMC cost without shortening the 4.5-month time span,
3. calculating average indoor temperature and humidity,
4. creating the indoor-outdoor temperature difference,
5. creating hour, day-of-week and weekend variables,
6. encoding hour cyclically using sine and cosine,
7. standardizing continuous predictors and the transformed target,
8. creating a lagged response for the time-series model.

The main engineered variable is:

```text
DeltaT = average indoor temperature - outdoor temperature
```

It is important because heating/cooling demand depends mainly on the difference between indoor and outdoor conditions.

## 4. Model 1: Bayesian normal regression

The first model is a baseline Bayesian regression for standardized log energy consumption:

```text
y_t ~ Normal(mu_t, sigma)
mu_t = alpha + X_t beta
```

Predictors include outdoor temperature, outdoor humidity, DeltaT, wind speed, weekend indicator and cyclic hour features.

This model is simple, interpretable and useful as a reference. Its coefficients can be interpreted as the expected change in standardized log energy consumption associated with a one-standard-deviation change in a predictor.

Priors:

```text
alpha ~ Normal(0, 1)
beta_j ~ Normal(0, 0.5)
sigma ~ HalfNormal(1)
```

These priors are weakly informative because all variables are standardized.

## 5. Model 2: Student-t time-series model with schedule effects

The second model extends Model 1 by adding temporal dependence, time schedule effects and a robust likelihood:

```text
y_t ~ StudentT(nu, mu_t, sigma)
mu_t = alpha + rho * y_{t-1} + X_t beta + gamma_hour[h(t)] + gamma_day[d(t)]
```

This model is more realistic for a smart building because energy consumption has inertia, depends on daily schedules and may include occasional outliers. The Student-t likelihood prevents isolated extreme observations from dominating parameter estimation.

Priors:

```text
rho ~ Normal(0.7, 0.2), restricted to a stable range
beta_j ~ Normal(0, 0.5)
sigma ~ HalfNormal(1)
sigma_hour ~ HalfNormal(0.5)
sigma_day ~ HalfNormal(0.5)
nu - 2 ~ Exponential(1/30)
```

The prior on rho reflects expected temporal persistence. Priors on time effects are regularizing, preventing hour/day effects from becoming unrealistically large.

## 6. Prior predictive analysis

Prior predictive checks are performed for both models. The purpose is to verify whether simulated standardized log-energy values are plausible before observing data. Because the predictors and target are standardized, realistic prior predictive values should usually remain within a few standard deviations of zero, rather than producing absurdly large energy values.

Parameter priors are also checked through prior samples. The expected behaviour is moderate regression effects, positive residual scale and stable temporal dependence.

## 7. Posterior analysis

For each model, posterior analysis includes:

- sampling diagnostics: divergences, R-hat, effective sample size and tree-depth warnings,
- marginal posterior distributions of core parameters,
- posterior predictive intervals,
- comparison of observed energy consumption with posterior predictive samples,
- anomaly scoring using posterior predictive probability.

The anomaly score is defined as:

```text
AnomalyScore_t = 2 * min(P(y_rep <= y_obs), P(y_rep >= y_obs))
```

Small values indicate that the observed energy consumption is located in the tail of the posterior predictive distribution. Observations with anomaly score below 0.05 or 0.01 are treated as abnormal operation candidates.

## 8. Model comparison

Models are compared using WAIC and PSIS-LOO. The model with better expected out-of-sample predictive performance is preferred, but the decision also considers posterior predictive calibration and diagnostic warnings.

Special attention is given to Pareto-k warnings in PSIS-LOO. In anomaly detection problems, influential observations are expected, so LOO warnings must be interpreted together with posterior predictive plots.

Expected outcome:

- Model 1 provides interpretability and a stable baseline.
- Model 2 should usually better capture time dependence and schedule effects.
- If Model 2 improves WAIC/LOO and has acceptable diagnostics, it is the preferred model for anomaly detection.

## 9. Engineering interpretation

The final result is not only a forecast of energy consumption but a probabilistic decision-support tool. A building operator can inspect time intervals with low posterior predictive probability. These intervals may indicate abnormal HVAC operation, inefficient scheduling, unusual occupant behaviour, or sensor faults.

The Bayesian approach is valuable because it gives uncertainty intervals rather than only point predictions. This directly supports engineering decisions under uncertainty.

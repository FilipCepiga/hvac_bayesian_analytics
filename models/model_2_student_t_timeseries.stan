// Bayesian Student-t time-series regression model.
// It explains standardized energy consumption y using predictors X,
// previous energy consumption y_lag, hour effects, and day-of-week effects.

data {
  // N - number of observations
  // K - number of predictors
  // H - number of hour categories, usually 24
  // D - number of day-of-week categories, usually 7
  // X - predictor matrix
  // y - observed response, standardized log(Appliances + 1)
  // y_lag - previous-hour value of y
  // hour_id/day_id - categorical indices for hour and day effects
  // prior_only - if 1, the likelihood is skipped for prior predictive checks
  int<lower=1> N;
  int<lower=1> K;
  int<lower=1> H;
  int<lower=1> D;
  matrix[N, K] X;
  vector[N] y;
  vector[N] y_lag;
  array[N] int<lower=1,upper=H> hour_id;
  array[N] int<lower=1,upper=D> day_id;
  int<lower=0,upper=1> prior_only;
}

parameters {
  // alpha - intercept, baseline level of y
  // rho - autoregressive effect of previous energy consumption
  // beta - regression coefficients for predictors
  // gamma_hour_raw / gamma_day_raw - raw hour and day effects
  // sigma_hour / sigma_day - scales of hour/day variability
  // sigma - residual standard deviation
  // nu - degrees of freedom of the Student-t distribution
  real alpha;
  real<lower=-0.99,upper=0.99> rho;
  vector[K] beta;
  vector[H] gamma_hour_raw;
  vector[D] gamma_day_raw;
  real<lower=0> sigma_hour;
  real<lower=0> sigma_day;
  real<lower=0> sigma;
  real<lower=2> nu;
}

transformed parameters {
  vector[H] gamma_hour;
  vector[D] gamma_day;

  // Centered hour/day effects:
  // their mean is forced to be around zero, so alpha remains the global baseline.
  // sigma_hour and sigma_day control how strongly hours/days can differ.
  gamma_hour = sigma_hour * (gamma_hour_raw - mean(gamma_hour_raw));
  gamma_day = sigma_day * (gamma_day_raw - mean(gamma_day_raw));
}

model {
  // Priors:
  // alpha ~ Normal(0, 1): y is standardized, so baseline should be near 0.
  // rho ~ Normal(0.7, 0.2): energy use is expected to have positive temporal persistence.
  // beta ~ Normal(0, 0.5): predictor effects are expected to be moderate.
  // gamma_*_raw ~ Normal(0, 1): regularized raw categorical effects.
  // sigma_hour/day ~ Half-Normal(0, 0.5): hour/day effects should not be extremely large.
  // sigma ~ Half-Normal(0, 1): residual noise is positive and usually moderate.
  // nu > 2 with exponential prior: allows heavy tails while keeping finite variance.
  alpha ~ normal(0, 1);
  rho ~ normal(0.7, 0.2);
  beta ~ normal(0, 0.5);
  gamma_hour_raw ~ normal(0, 1);
  gamma_day_raw ~ normal(0, 1);
  sigma_hour ~ normal(0, 0.5);
  sigma_day ~ normal(0, 0.5);
  sigma ~ normal(0, 1);
  nu - 2 ~ exponential(1.0 / 30.0);

  // Likelihood:
  // mu[n] = alpha
  //       + rho * y_lag[n]
  //       + X[n] * beta
  //       + gamma_hour[hour_id[n]]
  //       + gamma_day[day_id[n]]
  //
  // y[n] ~ Student-t(nu, mu[n], sigma)
  //
  // Student-t is used instead of Normal because energy data contain spikes
  // and heavy tails. This makes the model more robust to extreme observations.
  if (prior_only == 0) {
    for (n in 1:N) {
      y[n] ~ student_t(
        nu,
        alpha
          + rho * y_lag[n]
          + X[n] * beta
          + gamma_hour[hour_id[n]]
          + gamma_day[day_id[n]],
        sigma
      );
    }
  }
}

generated quantities {
  // mu - predicted mean for each observation
  // y_rep - simulated data for prior/posterior predictive checks
  // log_lik - pointwise log-likelihood used for WAIC / PSIS-LOO
  vector[N] mu;
  vector[N] y_rep;
  vector[N] log_lik;

  for (n in 1:N) {
    // Full regression equation for the expected value.
    mu[n] = alpha
          + rho * y_lag[n]
          + X[n] * beta
          + gamma_hour[hour_id[n]]
          + gamma_day[day_id[n]];

    // Generate replicated observations from the Student-t predictive distribution.
    y_rep[n] = student_t_rng(nu, mu[n], sigma);

    // Compute how likely the observed y[n] is under this model.
    log_lik[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
  }
}
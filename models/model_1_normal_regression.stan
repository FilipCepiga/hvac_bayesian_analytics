// Bayesian normal regression model.
// It explains standardized energy consumption y using predictors X.

data {
  // N - number of observations
  // K - number of predictors
  // X - predictor matrix
  // y - observed response, here standardized log(Appliances + 1)
  // prior_only - if 1, the likelihood is skipped for prior predictive checks
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  int<lower=0,upper=1> prior_only;
}

parameters {
  // alpha - intercept, baseline level of y
  // beta - regression coefficients for predictors
  // sigma - residual standard deviation
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}

model {
  // Priors:
  // alpha ~ Normal(0, 1): y is standardized, so the baseline should be near 0.
  // beta ~ Normal(0, 0.5): predictor effects are expected to be moderate.
  // sigma ~ Half-Normal(0, 1): residual noise is positive and usually not huge.
  alpha ~ normal(0, 1);
  beta ~ normal(0, 0.5);
  sigma ~ normal(0, 1);

  // Likelihood:
  // mu = alpha + X * beta
  // y ~ Normal(mu, sigma)
  //
  // This means that observed y values are assumed to be normally distributed
  // around the regression prediction mu.
  if (prior_only == 0) {
    y ~ normal(alpha + X * beta, sigma);
  }
}

generated quantities {
  // mu - predicted mean for each observation
  // y_rep - simulated data for prior/posterior predictive checks
  // log_lik - pointwise log-likelihood used for WAIC / PSIS-LOO
  vector[N] mu;
  vector[N] y_rep;
  vector[N] log_lik;

  // Regression equation:
  // mu[n] = alpha + sum_k X[n,k] * beta[k]
  mu = alpha + X * beta;

  for (n in 1:N) {
    // Generate replicated observations from the model.
    y_rep[n] = normal_rng(mu[n], sigma);

    // Compute how likely the observed y[n] is under the fitted model.
    log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
  }
}
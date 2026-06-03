data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  int<lower=0,upper=1> prior_only;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 1);
  beta ~ normal(0, 0.5);
  sigma ~ normal(0, 1);
  if (prior_only == 0) {
    y ~ normal(alpha + X * beta, sigma);
  }
}
generated quantities {
  vector[N] mu;
  vector[N] y_rep;
  vector[N] log_lik;
  mu = alpha + X * beta;
  for (n in 1:N) {
    y_rep[n] = normal_rng(mu[n], sigma);
    log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
  }
}

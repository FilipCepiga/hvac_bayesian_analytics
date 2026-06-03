data {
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
  gamma_hour = sigma_hour * (gamma_hour_raw - mean(gamma_hour_raw));
  gamma_day = sigma_day * (gamma_day_raw - mean(gamma_day_raw));
}
model {
  alpha ~ normal(0, 1);
  rho ~ normal(0.7, 0.2);
  beta ~ normal(0, 0.5);
  gamma_hour_raw ~ normal(0, 1);
  gamma_day_raw ~ normal(0, 1);
  sigma_hour ~ normal(0, 0.5);
  sigma_day ~ normal(0, 0.5);
  sigma ~ normal(0, 1);
  nu - 2 ~ exponential(1.0 / 30.0);
  if (prior_only == 0) {
    for (n in 1:N) {
      y[n] ~ student_t(nu, alpha + rho * y_lag[n] + X[n] * beta + gamma_hour[hour_id[n]] + gamma_day[day_id[n]], sigma);
    }
  }
}
generated quantities {
  vector[N] mu;
  vector[N] y_rep;
  vector[N] log_lik;
  for (n in 1:N) {
    mu[n] = alpha + rho * y_lag[n] + X[n] * beta + gamma_hour[hour_id[n]] + gamma_day[day_id[n]];
    y_rep[n] = student_t_rng(nu, mu[n], sigma);
    log_lik[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
  }
}

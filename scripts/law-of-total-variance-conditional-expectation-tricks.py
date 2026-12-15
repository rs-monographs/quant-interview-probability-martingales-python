"""
RS Monographs — Verified Companion Python Script
Lecture: Conditional Expectation & Law of Total Variance Tricks in Desk Interviews
Canonical URL: https://rsmonographs.com/learn/law-of-total-variance-conditional-expectation-tricks
Interactive Lab: https://rsmonographs.com/labs/probability-distributions
"""

import numpy as np

# 1. Compound Poisson hourly P&L: N ~ Poisson(20), E[X]=1.5, SD(X)=4.0
lam = 20.0
mu_x, sd_x = 1.5, 4.0
within_var = lam * (sd_x ** 2)
between_var = lam * (mu_x ** 2)
total_var = within_var + between_var

rng = np.random.default_rng(101)
M = 150000
N_draws = rng.poisson(lam, size=M)
# Conditional on N, sum of N Normal(mu_x, sd_x^2) is Normal(N*mu_x, N*sd_x^2)
S_N = rng.normal(loc=N_draws * mu_x, scale=np.sqrt(N_draws) * sd_x)

# 2. Nested Uniform stick-breaking: X ~ U(0,1), Y | X ~ U(0, X)
X = rng.uniform(0.0, 1.0, size=M)
Y = rng.uniform(0.0, X)
exact_stick_var = 7.0 / 144.0

print(f'Compound Poisson | Within={within_var:.2f} | Between={between_var:.2f} | Total={total_var:.2f}')
print(f'Compound Poisson MC | Mean={S_N.mean():.4f} (Exact={lam*mu_x:.2f}) | Var={S_N.var():.2f}')
print(f'Nested Uniform Y | Exact Var={exact_stick_var:.6f} | MC Var={Y.var():.6f}')

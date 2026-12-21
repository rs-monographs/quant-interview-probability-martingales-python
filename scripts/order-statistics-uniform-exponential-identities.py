"""
RS Monographs — Verified Companion Python Script
Lecture: Order Statistics of Uniform & Exponential Draws: Fast Interview Identities
Canonical URL: https://rsmonographs.com/learn/order-statistics-uniform-exponential-identities
Interactive Lab: https://rsmonographs.com/labs/probability-distributions
"""

import numpy as np
from scipy import stats

# 1. Exact vs MC for Uniform(0,1) order statistic U_(3) out of n=9
n_u, k_u = 9, 3
exact_u_mean = k_u / (n_u + 1)
exact_u_var = k_u * (n_u + 1 - k_u) / ((n_u + 1) ** 2 * (n_u + 2))

# 2. Exact vs MC for Exponential(lambda=0.5) order statistic X_(4) out of n=5
lam, n_e, k_e = 0.5, 5, 4
rates = lam * np.arange(n_e, n_e - k_e, -1, dtype=float)
exact_e_mean = np.sum(1.0 / rates)
exact_e_var = np.sum(1.0 / (rates ** 2))

rng = np.random.default_rng(42)
M = 100000
U_draws = np.sort(rng.uniform(0.0, 1.0, size=(M, n_u)), axis=1)[:, k_u - 1]
X_draws = np.sort(rng.exponential(1.0 / lam, size=(M, n_e)), axis=1)[:, k_e - 1]

# Cross-check Uniform mean via SciPy Beta distribution
beta_mean, beta_var = stats.beta.stats(k_u, n_u + 1 - k_u, moments='mv')

print(f'U_(3) of 9 | Exact={exact_u_mean:.5f} | Beta={float(beta_mean):.5f} | MC={U_draws.mean():.5f}')
print(f'Var(U_(3)) | Exact={exact_u_var:.5f} | Beta={float(beta_var):.5f} | MC={U_draws.var():.5f}')
print(f'X_(4) of 5 | Exact={exact_e_mean:.5f} | MC={X_draws.mean():.5f}')
print(f'Var(X_(4)) | Exact={exact_e_var:.5f} | MC={X_draws.var():.5f}')

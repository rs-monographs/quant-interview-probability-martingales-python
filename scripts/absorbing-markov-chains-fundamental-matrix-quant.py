"""
RS Monographs — Verified Companion Python Script
Lecture: Absorbing Markov Chains for Quant Interviews: Fundamental Matrix & Hitting Times
Canonical URL: https://rsmonographs.com/learn/absorbing-markov-chains-fundamental-matrix-quant
Interactive Lab: https://rsmonographs.com/labs/markov-chains
"""

import numpy as np

p, q = 0.6, 0.4
Q = np.array([[0.0, p, 0.0], [q, 0.0, p], [0.0, q, 0.0]])
R = np.array([[q, 0.0], [0.0, 0.0], [0.0, p]])
I = np.eye(3)
N = np.linalg.inv(I - Q)
t = N @ np.ones(3)
B = N @ R
var_t = (2 * N - I) @ t - t ** 2

# Monte Carlo cross-check starting from state 2 (index 1)
rng = np.random.default_rng(123)
n_sim = 50000
steps_mc = np.empty(n_sim)
win_mc = np.empty(n_sim)
for i in range(n_sim):
    s, k = 2, 0
    while 0 < s < 4:
        s += 1 if rng.random() < p else -1
        k += 1
    steps_mc[i], win_mc[i] = k, float(s == 4)

print(f'Exact E[tau | X0=2] = {t[1]:.6f} | MC = {steps_mc.mean():.4f}')
print(f'Exact Var(tau | X0=2) = {var_t[1]:.6f} | MC = {steps_mc.var():.4f}')
print(f'Exact P(hit 4 | X0=2) = {B[1, 1]:.6f} | MC = {win_mc.mean():.4f}')
print(f'Expected visits from state 2 to (1,2,3): {np.round(N[1], 4)}')

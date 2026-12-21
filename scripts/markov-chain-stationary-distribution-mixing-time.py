"""
RS Monographs — Verified Companion Python Script
Lecture: Stationary Distributions & Mixing Time Bounds for Reversible Markov Chains
Canonical URL: https://rsmonographs.com/learn/markov-chain-stationary-distribution-mixing-time
Interactive Lab: https://rsmonographs.com/labs/markov-chains
"""

import math
import numpy as np

P = np.array([
    [0.92, 0.08],
    [0.12, 0.88],
])

# Stationary distribution via detailed balance / left eigenvector
eigvals, eigvecs = np.linalg.eig(P.T)
idx_one = np.argmin(np.abs(eigvals - 1.0))
pi = np.real(eigvecs[:, idx_one])
pi = pi / pi.sum()

# Spectral gap and reversible mixing-time upper bound
sorted_mod = np.sort(np.abs(eigvals))[::-1]
lambda_star = float(sorted_mod[1])
gamma = 1.0 - lambda_star
eps = 0.01
t_mix_bound = (1.0 / gamma) * math.log(1.0 / (eps * pi.min()))

# Exact step-by-step worst-case total variation distance
Pn = np.eye(2)
t_mix_exact = None
for n in range(1, 100):
    Pn = Pn @ P
    d_tv = 0.5 * np.max(np.sum(np.abs(Pn - pi[None, :]), axis=1))
    if d_tv <= eps:
        t_mix_exact = n
        break

print(f'Stationary pi = {np.round(pi, 6)} | pi_min = {pi.min():.4f}')
print(f'SLEM lambda_* = {lambda_star:.6f} | Spectral gap gamma = {gamma:.6f}')
print(f'Spectral upper bound t_mix(0.01) = {t_mix_bound:.4f} steps')
print(f'Exact matrix-power t_mix(0.01)   = {t_mix_exact} steps (d_TV={d_tv:.6f})')

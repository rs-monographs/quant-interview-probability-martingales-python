"""
RS Monographs — Verified Companion Python Script
Lecture: Optional Stopping Theorem Pitfalls: When Stopping Times Break E[M_tau] = M_0
Canonical URL: https://rsmonographs.com/learn/optional-stopping-theorem-pitfalls-counterexamples
Interactive Lab: https://rsmonographs.com/labs/markov-chains
"""

import numpy as np

def capped_doubling_ev(p: float, K: int) -> tuple[float, float]:
    q = 1.0 - p
    p_bust = q ** K
    ev = (1.0 - p_bust) * 1.0 - p_bust * (2 ** K - 1)
    return ev, p_bust

# 1. Analytical check for fair (p=0.50) vs house-edge (p=0.48) at K=8
for p in (0.50, 0.48):
    ev, pb = capped_doubling_ev(p, K=8)
    print(f'Doubling K=8, p={p:.2f} | P(bust)={pb:.6f} | Exact EV={ev:+.6f}')

# 2. Tail mass E[M_n * 1_{tau > n}] for uncapped fair doubling vs symmetric walk
for n in (5, 10, 20):
    tail_doubling = -(2 ** n - 1) * (0.5 ** n)
    print(f'Uncapped fair doubling n={n:2d} | E[M_n 1_{{tau>n}}]={tail_doubling:.6f}')

# 3. Monte Carlo verification of K=8, p=0.48 capped doubling
rng = np.random.default_rng(2026)
n_cycles = 200000
losses = rng.geometric(p=0.48, size=n_cycles) - 1
pnl = np.where(losses >= 8, -(2 ** 8 - 1), 1.0)
print(f'MC check (K=8, p=0.48, N={n_cycles}) | Mean PnL={pnl.mean():+.4f} | Bust rate={(losses>=8).mean():.5f}')

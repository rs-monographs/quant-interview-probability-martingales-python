"""
RS Monographs — Verified Companion Python Script
Lecture: Expected Waiting Time for Coin-Flip Patterns via Martingales (HTH vs. HTT)
Canonical URL: https://rsmonographs.com/learn/coin-flip-pattern-waiting-time-martingale
Interactive Lab: https://rsmonographs.com/labs/probability-distributions
"""

import numpy as np

def expected_waiting_time(pattern: str, p_head: float = 0.5) -> float:
    probs = {'H': p_head, 'T': 1.0 - p_head}
    L = len(pattern)
    total = 0.0
    for k in range(1, L + 1):
        if pattern[:k] == pattern[L - k:]:
            prod = 1.0
            for ch in pattern[:k]:
                prod /= probs[ch]
            total += prod
    return total

def mc_waiting_time(pattern: str, p_head: float, n_trials: int = 6000, seed: int = 7) -> float:
    rng = np.random.default_rng(seed)
    target = np.array([1 if c == 'H' else 0 for c in pattern], dtype=np.int8)
    L, times = len(target), np.empty(n_trials)
    for i in range(n_trials):
        buf = (rng.random(400) < p_head).astype(np.int8)
        pos = 0
        while True:
            idx = next((j for j in range(L, len(buf) + 1) if np.array_equal(buf[j - L:j], target)), None)
            if idx is not None:
                times[i] = pos + idx
                break
            pos += len(buf) - (L - 1)
            buf = np.concatenate([buf[-(L - 1):], (rng.random(400) < p_head).astype(np.int8)])
    return float(times.mean())

for pat, p in [('HTT', 0.5), ('HTH', 0.5), ('HHH', 0.5), ('HTH', 0.2)]:
    exact = expected_waiting_time(pat, p)
    sim = mc_waiting_time(pat, p)
    print(f'Pattern={pat} p={p:.2f} | Exact E[tau]={exact:.4f} | MC={sim:.4f}')

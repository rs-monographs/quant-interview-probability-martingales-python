"""
RS Monographs — Verified Companion Python Script
Lecture: Bayesian Updating in Market Making: Adverse Selection & Posterior Fair Value
Canonical URL: https://rsmonographs.com/learn/bayesian-updating-market-making-adverse-selection
Interactive Lab: https://rsmonographs.com/labs/probability-distributions
"""

import numpy as np

def glosten_milgrom_quotes(v_low: float, v_high: float, theta: float, alpha: float) -> tuple[float, float, float]:
    theta_buy = theta * (1.0 + alpha) / (1.0 + alpha * (2.0 * theta - 1.0))
    theta_sell = theta * (1.0 - alpha) / (1.0 - alpha * (2.0 * theta - 1.0))
    ask = v_low + (v_high - v_low) * theta_buy
    bid = v_low + (v_high - v_low) * theta_sell
    return bid, ask, ask - bid

v_low, v_high, theta, alpha = 90.0, 110.0, 0.60, 0.25
bid, ask, spread = glosten_milgrom_quotes(v_low, v_high, theta, alpha)

# Monte Carlo verification of zero expected dealer profit at exact (bid, ask)
rng = np.random.default_rng(77)
M = 300000
is_high = rng.random(M) < theta
V = np.where(is_high, v_high, v_low)
informed = rng.random(M) < alpha
is_buy = np.where(informed, is_high, rng.random(M) < 0.5)

# Dealer sells at ask when counterparty buys; buys at bid when counterparty sells
dealer_pnl = np.where(is_buy, ask - V, V - bid)
emp_ask = V[is_buy].mean()
emp_bid = V[~is_buy].mean()

print(f'Exact Bid={bid:.4f} | Exact Ask={ask:.4f} | Spread={spread:.4f}')
print(f'MC E[V|Sell]={emp_bid:.4f} | MC E[V|Buy]={emp_ask:.4f}')
print(f'Dealer Mean PnL per trade = {dealer_pnl.mean():+.5f} USD (Zero-Profit Check)')

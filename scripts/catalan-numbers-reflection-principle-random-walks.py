"""
RS Monographs — Verified Companion Python Script
Lecture: Catalan Numbers, Ballot Theorem & Reflection Principle in Random Walks
Canonical URL: https://rsmonographs.com/learn/catalan-numbers-reflection-principle-random-walks
Interactive Lab: https://rsmonographs.com/labs/euler-totient-combinatorics
"""

import math
from itertools import product

def catalan(n: int) -> int:
    return math.comb(2 * n, n) // (n + 1)

def prob_max_ge_m(n: int, m: int) -> float:
    p_eq = sum(math.comb(n, u) * 0.5**n for u in range(n + 1) if 2 * u - n == m)
    p_gt = sum(math.comb(n, u) * 0.5**n for u in range(n + 1) if 2 * u - n > m)
    return 2.0 * p_gt + p_eq

# Exact brute-force enumeration over all 2^10 = 1024 paths for n=10, m=4
n, m = 10, 4
hit_count = 0
for steps in product((-1, 1), repeat=n):
    pos, mx = 0, 0
    for dx in steps:
        pos += dx
        if pos > mx:
            mx = pos
    if mx >= m:
        hit_count += 1

enum_prob = hit_count / (2 ** n)
refl_prob = prob_max_ge_m(n, m)
a, b = 7, 3
ballot_exact = (a - b) / (a + b)
print(f'P(M_10 >= 4) | Reflection={refl_prob:.7f} | Exact Enum={enum_prob:.7f}')
print(f'Catalan C_5={catalan(5)} | Bridge fraction C_5/C(10,5)={catalan(5)/math.comb(10,5):.6f}')
print(f'Ballot(a={a}, b={b}) | Exact (a-b)/(a+b)={ballot_exact:.6f}')

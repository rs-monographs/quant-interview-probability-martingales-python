<p align="center">
  <img src="assets/social-preview.svg" alt="Quant Interview Mathematics: Probability, Markov Chains & Martingales — Verified Python Companion Lab" width="100%" />
</p>

# Quant Interview Mathematics: Probability, Markov Chains & Martingales — Verified Python & Colab Laboratories

[![Verify Companion Scripts](https://github.com/rs-monographs/quant-interview-probability-martingales-python/actions/workflows/verify.yml/badge.svg)](https://github.com/rs-monographs/quant-interview-probability-martingales-python/actions/workflows/verify.yml)
[![Open Demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/coin-flip-pattern-waiting-time-martingale.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Code License: MIT](https://img.shields.io/badge/code%20license-MIT-10B981.svg)](LICENSE)
[![Free 20% Preview + 6-Email Briefing](https://img.shields.io/badge/Free%2020%25%20Sample-183p%20PDF%20%2B%206--Part%20Briefing-C2410C.svg)](https://rsmonographs.com/preview/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=funnel-6-emails&utm_content=hero-sample-funnel#get-sample)

> **Martingale pattern waiting times, absorbing fundamental matrices, optional stopping traps, order statistics, Catalan reflections, mixing times, and Bayesian market making.**

Elite quantitative trading interviews test whether you can construct clean probabilistic invariants under time pressure — not memorize tricks. Each lecture in this track derives a canonical interview technique from first principles, pairs it with an interactive simulator and Monte Carlo Python check, and highlights where naive intuition breaks.

- **Domain:** Quantitative Finance & Derivatives
- **Target Audience:** Candidates interviewing for quantitative trading, quantitative research, and structuring roles at proprietary trading firms and multi-strategy hedge funds.
- **Prerequisites:** Undergraduate probability, linear algebra, conditional expectation, and combinatorics.
- **Open-Access 20% Web Preview (KaTeX + Vector SVGs):** [Read First 20% Online](https://rsmonographs.com/preview/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=preview-20pct)
- **Free 183-Page Sample PDF + 6-Part English Briefing:** [Unlock Instant Email Delivery](https://rsmonographs.com/preview/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=funnel-6-emails&utm_content=hero-sample-funnel#get-sample)
- **Full Open Curriculum (8 Free Lectures):** [Read on RS Monographs](https://rsmonographs.com/tracks/quant-interview-probability-martingales?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=hero-track) · **Interactive Simulators:** [Launch 114 Browser Labs](https://rsmonographs.com/labs?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=hero-labs)

---

## Featured Demonstrative Chapter & Script (Run in Colab)

Start in 10 seconds with our flagship demonstrative derivation — **Expected Waiting Time for Coin-Flip Patterns via Martingales (HTH vs. HTT)** — executable in Google Colab or locally with `pytest`:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/coin-flip-pattern-waiting-time-martingale.ipynb) &nbsp; **[Read Full Derivation](https://rsmonographs.com/learn/coin-flip-pattern-waiting-time-martingale?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=demo-chapter)** · **[Open 20% Book Preview](https://rsmonographs.com/preview/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=preview-20pct)** · **[Launch Browser Simulator](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=demo-lab)** · **[Source Script](scripts/coin-flip-pattern-waiting-time-martingale.py)**

> The expected waiting time for a coin-flip pattern depends on its self-overlap structure, not merely its length. Using the Abracadabra casino martingale and the Optional Stopping Theorem, a fair coin takes 10 flips on average to produce HTH but only 8 flips for HTT, because HTH overlaps its own prefix H while HTT has no non-trivial prefix-suffix match.

$$\mathbb{E}[\tau_W] = \sum_{k=1}^{L} \mathbf{1}_{\{W_{1:k} = W_{L-k+1:L}\}} \prod_{j=1}^{k} \frac{1}{p(W_j)}$$

```python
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
```

---

## Free 20% Editorial Sample & 6-Part Quantitative Briefing (English Email Funnel)

Want the full **183-page DRM-free editorial sample PDF** (dual **Swiss Paper Light** & **Carbon Obsidian OLED Dark** themes) of ***Quant Interview Mathematics: Probability, Markov Chains & Martingales*** plus our **6-part technical briefing**?

**[&rarr; Read the First 20% Online &amp; Unlock Email 1 (Instant PDF Delivery)](https://rsmonographs.com/preview/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=funnel-6-emails&utm_content=funnel-box-cta#get-sample)**

| Email | Cadence | What You Receive |
|---|---|---|
| **Email 1** | Instant (Day 0) | Direct DRM-free download link to the **183-page 20% Sample PDF** + online KaTeX preview |
| **Email 2** | Day 1 | First-principles proof methodology & how to study desk-level derivations without skipped steps |
| **Email 3** | Day 3 | Curated zero-login interactive browser simulators & companion Colab notebooks for this domain |
| **Email 4** | Day 5 | Common numerical pitfalls, limiting-case checks & desk/exam failure modes |
| **Email 5** | Day 7 | Reader discount codes (`LAUNCH15` 15% off · `ACADEMIC20` 20% off for students/faculty + VAT/L&D invoice) |
| **Email 6** | Day 9 | Final quantitative reading roadmap & multi-volume [Collector Suites](https://rsmonographs.com/suites?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=funnel-suites) (51%–79% bundle savings) |

---

## Quick Start (Run & Verify Locally)

```bash
git clone https://github.com/rs-monographs/quant-interview-probability-martingales-python.git
cd quant-interview-probability-martingales-python
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -v
```

Run any individual verification script directly:

```bash
python scripts/coin-flip-pattern-waiting-time-martingale.py
```

---

## 8 Executable Python Laboratories & Colab Notebooks

| # | Topic & Mathematical Derivation | Python Script | Google Colab | Open Lecture & Simulator |
|---:|---|---|---|---|
| 01 | **Expected Waiting Time for Coin-Flip Patterns via Martingales (HTH vs. HTT)** | [`coin-flip-pattern-waiting-time-martingale.py`](scripts/coin-flip-pattern-waiting-time-martingale.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/coin-flip-pattern-waiting-time-martingale.ipynb) | [Open Lecture](https://rsmonographs.com/learn/coin-flip-pattern-waiting-time-martingale?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab) |
| 02 | **Absorbing Markov Chains for Quant Interviews: Fundamental Matrix & Hitting Times** | [`absorbing-markov-chains-fundamental-matrix-quant.py`](scripts/absorbing-markov-chains-fundamental-matrix-quant.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/absorbing-markov-chains-fundamental-matrix-quant.ipynb) | [Open Lecture](https://rsmonographs.com/learn/absorbing-markov-chains-fundamental-matrix-quant?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/markov-chains?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab) |
| 03 | **Optional Stopping Theorem Pitfalls: When Stopping Times Break E[M_tau] = M_0** | [`optional-stopping-theorem-pitfalls-counterexamples.py`](scripts/optional-stopping-theorem-pitfalls-counterexamples.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/optional-stopping-theorem-pitfalls-counterexamples.ipynb) | [Open Lecture](https://rsmonographs.com/learn/optional-stopping-theorem-pitfalls-counterexamples?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/markov-chains?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab) |
| 04 | **Order Statistics of Uniform & Exponential Draws: Fast Interview Identities** | [`order-statistics-uniform-exponential-identities.py`](scripts/order-statistics-uniform-exponential-identities.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/order-statistics-uniform-exponential-identities.ipynb) | [Open Lecture](https://rsmonographs.com/learn/order-statistics-uniform-exponential-identities?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab) |
| 05 | **Conditional Expectation & Law of Total Variance Tricks in Desk Interviews** | [`law-of-total-variance-conditional-expectation-tricks.py`](scripts/law-of-total-variance-conditional-expectation-tricks.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/law-of-total-variance-conditional-expectation-tricks.ipynb) | [Open Lecture](https://rsmonographs.com/learn/law-of-total-variance-conditional-expectation-tricks?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab) |
| 06 | **Catalan Numbers, Ballot Theorem & Reflection Principle in Random Walks** | [`catalan-numbers-reflection-principle-random-walks.py`](scripts/catalan-numbers-reflection-principle-random-walks.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/catalan-numbers-reflection-principle-random-walks.ipynb) | [Open Lecture](https://rsmonographs.com/learn/catalan-numbers-reflection-principle-random-walks?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/euler-totient-combinatorics?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab) |
| 07 | **Stationary Distributions & Mixing Time Bounds for Reversible Markov Chains** | [`markov-chain-stationary-distribution-mixing-time.py`](scripts/markov-chain-stationary-distribution-mixing-time.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/markov-chain-stationary-distribution-mixing-time.ipynb) | [Open Lecture](https://rsmonographs.com/learn/markov-chain-stationary-distribution-mixing-time?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/markov-chains?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab) |
| 08 | **Bayesian Updating in Market Making: Adverse Selection & Posterior Fair Value** | [`bayesian-updating-market-making-adverse-selection.py`](scripts/bayesian-updating-market-making-adverse-selection.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/bayesian-updating-market-making-adverse-selection.ipynb) | [Open Lecture](https://rsmonographs.com/learn/bayesian-updating-market-making-adverse-selection?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab) |

### Featured Interactive Browser Labs (Zero Login)

- [`/labs/probability-distributions`](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=featured-lab)
- [`/labs/markov-chains`](https://rsmonographs.com/labs/markov-chains?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=featured-lab)
- [`/labs/euler-totient-combinatorics`](https://rsmonographs.com/labs/euler-totient-combinatorics?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=featured-lab)

---

## Canonical Formulas, Proofs & Desk Failure Modes

### 1. Expected Waiting Time for Coin-Flip Patterns via Martingales (HTH vs. HTT)

The expected waiting time for a coin-flip pattern depends on its self-overlap structure, not merely its length. Using the Abracadabra casino martingale and the Optional Stopping Theorem, a fair coin takes 10 flips on average to produce HTH but only 8 flips for HTT, because HTH overlaps its own prefix H while HTT has no non-trivial prefix-suffix match.

$$\mathbb{E}[\tau_W] = \sum_{k=1}^{L} \mathbf{1}_{\{W_{1:k} = W_{L-k+1:L}\}} \prod_{j=1}^{k} \frac{1}{p(W_j)}$$

- **Verified Script:** [`scripts/coin-flip-pattern-waiting-time-martingale.py`](scripts/coin-flip-pattern-waiting-time-martingale.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/coin-flip-pattern-waiting-time-martingale.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/coin-flip-pattern-waiting-time-martingale?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab)
- **Common Failure Mode:** *Flips are i.i.d. with constant probability p* → The fair-odds multipliers 1/p(W_j) no longer produce a martingale, biasing waiting-time estimates by 30-70%

### 2. Absorbing Markov Chains for Quant Interviews: Fundamental Matrix & Hitting Times

An absorbing Markov chain partitions states into transient and absorbing blocks so that the fundamental matrix N = (I - Q)^{-1} captures all path-dependent statistics in closed form. Entry N_{ij} gives the expected visits to transient state j starting from i, t = N1 yields expected time to absorption, and B = NR gives exact absorption probabilities.

$$N = (I - Q)^{-1}, \qquad \mathbf{t} = N\mathbf{1}, \qquad B = NR$$

- **Verified Script:** [`scripts/absorbing-markov-chains-fundamental-matrix-quant.py`](scripts/absorbing-markov-chains-fundamental-matrix-quant.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/absorbing-markov-chains-fundamental-matrix-quant.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/absorbing-markov-chains-fundamental-matrix-quant?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/markov-chains?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab)
- **Common Failure Mode:** *Every transient state has a positive-probability path to an absorbing state* → Matrix (I - Q) becomes singular (determinant zero) and numerical solvers explode or return garbage

### 3. Optional Stopping Theorem Pitfalls: When Stopping Times Break E[M_tau] = M_0

The Optional Stopping Theorem equality E[M_tau] = M_0 fails whenever a martingale stopped at tau lacks uniform integrability—even if tau is finite almost surely. Classic counterexamples include hitting +1 in a symmetric random walk (E[tau] = infinity) and the St. Petersburg doubling strategy (unbounded tail losses). Exact validity requires lim_{n->infinity} E[|M_n| 1_{tau > n}] = 0.

$$\mathbb{E}[M_\tau] = M_0 \iff \lim_{n \to \infty} \mathbb{E}\!\left[|M_n|\,\mathbf{1}_{\{\tau > n\}}\right] = 0$$

- **Verified Script:** [`scripts/optional-stopping-theorem-pitfalls-counterexamples.py`](scripts/optional-stopping-theorem-pitfalls-counterexamples.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/optional-stopping-theorem-pitfalls-counterexamples.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/optional-stopping-theorem-pitfalls-counterexamples?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/markov-chains?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab)
- **Common Failure Mode:** *Almost-sure finiteness P(tau < infinity) = 1 suffices for OST* → Proves false arbitrage identities such as E[S_tau] = 0 when S_tau = 1 identically

### 4. Order Statistics of Uniform & Exponential Draws: Fast Interview Identities

For n i.i.d. Uniform(0,1) variables, the k-th order statistic follows Beta(k, n+1-k) with exact mean k/(n+1) because n points partition the unit interval into n+1 exchangeable spacings. For n i.i.d. Exponential(lambda) variables, Rényi's representation expresses the k-th order statistic as a sum of independent exponential spacings with shrinking hazards lambda(n - j + 1).

$$\mathbb{E}[U_{(k)}] = \frac{k}{n+1}, \qquad X_{(k)} \overset{d}{=} \sum_{j=1}^{k} \frac{E_j}{\lambda(n - j + 1)}$$

- **Verified Script:** [`scripts/order-statistics-uniform-exponential-identities.py`](scripts/order-statistics-uniform-exponential-identities.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/order-statistics-uniform-exponential-identities.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/order-statistics-uniform-exponential-identities?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab)
- **Common Failure Mode:** *Draws are mutually independent* → Positive correlation inflates the minimum failure time but sharply reduces the maximum spread, invalidating Beta and Rényi formulas

### 5. Conditional Expectation & Law of Total Variance Tricks in Desk Interviews

The Law of Total Variance (Eve's Law) splits total risk into Var(Y) = E[Var(Y | X)] + Var(E[Y | X]), separating average conditional noise from regime-shift uncertainty. Combined with the tower property E[Y] = E[E[Y | X]], it solves compound random sums, stochastic volatility models, and hierarchical Bayesian variances in two lines.

$$\operatorname{Var}(Y) = \mathbb{E}\!\left[\operatorname{Var}(Y \mid X)\right] + \operatorname{Var}\!\left(\mathbb{E}[Y \mid X]\right)$$

- **Verified Script:** [`scripts/law-of-total-variance-conditional-expectation-tricks.py`](scripts/law-of-total-variance-conditional-expectation-tricks.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/law-of-total-variance-conditional-expectation-tricks.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/law-of-total-variance-conditional-expectation-tricks?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab)
- **Common Failure Mode:** *Summand count N is independent of trade outcomes X_i* → The formula E[N]Var(X) + Var(N)(E[X])^2 misstates variance under path-dependent stopping

### 6. Catalan Numbers, Ballot Theorem & Reflection Principle in Random Walks

The Reflection Principle creates an exact bijection between bad lattice paths that touch a barrier and unrestricted paths ending at a reflected terminal point. It yields the Catalan count C_n = (1/(n+1)) C(2n,n) for non-negative bridges, Bertrand's Ballot probability (a-b)/(a+b), and the exact running-maximum law P(M_n >= m) = 2P(S_n > m) + P(S_n = m).

$$C_n = \frac{1}{n+1}\binom{2n}{n}, \qquad \mathbb{P}\!\left(\max_{0 \le k \le n} S_k \ge m\right) = 2\mathbb{P}(S_n > m) + \mathbb{P}(S_n = m)$$

- **Verified Script:** [`scripts/catalan-numbers-reflection-principle-random-walks.py`](scripts/catalan-numbers-reflection-principle-random-walks.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/catalan-numbers-reflection-principle-random-walks.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/catalan-numbers-reflection-principle-random-walks?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/euler-totient-combinatorics?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab)
- **Common Failure Mode:** *Symmetric increments p = 1/2 for unconditional running-maximum reflection* → Using 2P(S_n > m) + P(S_n = m) directly misprices barrier touch probabilities

### 7. Stationary Distributions & Mixing Time Bounds for Reversible Markov Chains

An irreducible, aperiodic finite Markov chain converges to a unique stationary distribution satisfying pi P = pi, which detailed balance pi_i P_{ij} = pi_j P_{ji} solves by inspection for reversible chains. Convergence speed is governed by the spectral gap gamma = 1 - lambda_*, bounding total-variation mixing time by t_mix(eps) <= (1/gamma) ln(1 / (eps * pi_min)).

$$\pi_i P_{ij} = \pi_j P_{ji}, \qquad t_{\mathrm{mix}}(\varepsilon) \le \frac{1}{1 - \lambda_*}\ln\!\left(\frac{1}{\varepsilon\,\pi_{\min}}\right)$$

- **Verified Script:** [`scripts/markov-chain-stationary-distribution-mixing-time.py`](scripts/markov-chain-stationary-distribution-mixing-time.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/markov-chain-stationary-distribution-mixing-time.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/markov-chain-stationary-distribution-mixing-time?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/markov-chains?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab)
- **Common Failure Mode:** *Chain is reversible (detailed balance holds)* → Eigenvalues become complex and non-normal transient growth can violate the symmetric spectral bound

### 8. Bayesian Updating in Market Making: Adverse Selection & Posterior Fair Value

In the Glosten-Milgrom market-making model, a competitive dealer sets the ask at E[V | Buy] and the bid at E[V | Sell] to break even against informed traders. Because buys signal high fundamental value and sells signal low value, Bayesian updating forces a strictly positive bid-ask spread proportional to informed-flow fraction alpha even with zero inventory or operating costs.

$$A = \mathbb{E}[V \mid \mathrm{Buy}] = V_L + (V_H - V_L)\frac{\theta(1 + \alpha)}{1 + \alpha(2\theta - 1)}$$

- **Verified Script:** [`scripts/bayesian-updating-market-making-adverse-selection.py`](scripts/bayesian-updating-market-making-adverse-selection.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/quant-interview-probability-martingales-python/blob/main/notebooks/bayesian-updating-market-making-adverse-selection.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/bayesian-updating-market-making-adverse-selection?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/probability-distributions?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=table-lab)
- **Common Failure Mode:** *Uninformed liquidity flow is balanced (50% buy, 50% sell)* → Pure Bayesian updating misinterprets mechanical flow as informed signal and over-adjusts quotes


---

## Companion Treatise (Full Reference Monograph)

<table>
  <tr>
    <td width="190" valign="top">
      <a href="https://rsmonographs.com/monographs/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=monograph-page">
        <img src="https://rsmonographs.com/media/flow/covers/quant-interview-mathematics-probability-markov.webp" alt="Quant Interview Mathematics: Probability, Markov Chains & Martingales Cover" width="175" />
      </a>
    </td>
    <td valign="top">
      <h3><a href="https://rsmonographs.com/monographs/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=monograph-page">Quant Interview Mathematics: Probability, Markov Chains & Martingales</a></h3>
      <p><em>Brainteasers, Game Theory, Optimal Stopping, Stochastic Processes, Mathematical Statistics & Matrix Econometrics for Quant Superdays</em></p>
      <ul>
        <li><strong>Scope:</strong> 854 typeset pages · 249+ step-by-step worked problems · 97+ native vector SVG diagrams</li>
        <li><strong>Formats:</strong> Dual Swiss Paper Light &amp; Carbon Obsidian OLED Dark PDFs (KaTeX + verified SciPy/SymPy math)</li>
        <li><strong>Free Proof of Rigor:</strong> <a href="https://rsmonographs.com/preview/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=funnel-6-emails&utm_content=funnel-box-cta#get-sample">Unlock Free 20% Sample PDF (183 pages) + 6-Part Quantitative Briefing</a> (or <a href="https://rsmonographs.com/preview/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=preview-20pct">read the first 20% online in KaTeX</a>)</li>
        <li><strong>Discount &amp; L&amp;D Reimbursement:</strong> 20% off for MFE/PhD & quant interview candidates with `ACADEMIC20`. Automatic VAT/tax receipts issued at checkout for corporate L&amp;D / study-budget reimbursement.</li>
      </ul>
      <p><strong>Links:</strong> [Read First 20% Online (KaTeX)](https://rsmonographs.com/preview/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=preview-20pct) · [Get Free 183-Page PDF + 6-Part Briefing](https://rsmonographs.com/preview/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=funnel-6-emails&utm_content=funnel-box-cta#get-sample) · [Full Table of Contents](https://rsmonographs.com/monographs/quant-interview-mathematics-probability-markov?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=monograph-page) · [Digital Edition ($59) on Gumroad](https://gum.co/xiulk?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=checkout-gumroad) · [Paperback on Amazon](https://www.amazon.com/dp/B0HVPQWGPR)</p>
    </td>
  </tr>
</table>

### Related Monographs in This Curriculum

- **[Stochastic Derivatives from First Principles](https://rsmonographs.com/monographs/stochastic-derivatives-from-first-principles?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=secondary-monograph)** — 915 pp. · 259+ worked problems · [Free 20% Preview & PDF Briefing](https://rsmonographs.com/preview/stochastic-derivatives-from-first-principles?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=funnel-6-emails&utm_content=secondary-sample-funnel#get-sample)
- **[The Mathematics of Risk Management & Position Sizing](https://rsmonographs.com/monographs/mathematics-of-risk-management-and-position-sizing?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=track-05&utm_content=secondary-monograph)** — 975 pp. · 261+ worked problems · [Free 20% Preview & PDF Briefing](https://rsmonographs.com/preview/mathematics-of-risk-management-and-position-sizing?utm_source=github&utm_medium=quant-interview-probability-martingales-python&utm_campaign=funnel-6-emails&utm_content=secondary-sample-funnel#get-sample)

---

## Explore the Rest of the RS Monographs GitHub Network

- **Central Index, All 118 Volumes & Official Errata:** [`rs-monographs/quantitative-monographs-labs`](https://github.com/rs-monographs/quantitative-monographs-labs)
- [`rs-monographs/stochastic-derivatives-black-scholes-frm-python`](https://github.com/rs-monographs/stochastic-derivatives-black-scholes-frm-python) — Stochastic Derivatives, FRM Risk & CFA Quantitative Core
- [`rs-monographs/prop-firm-drawdown-kelly-python`](https://github.com/rs-monographs/prop-firm-drawdown-kelly-python) — Prop Firm Drawdown Mathematics & Optimal Position Sizing
- [`rs-monographs/imo-putnam-ioi-olympiad-math-python`](https://github.com/rs-monographs/imo-putnam-ioi-olympiad-math-python) — International Math & CS Olympiads (IMO, Putnam/IMC & IOI/ICPC)

---

## Errata, Bug Reports & Academic Citation

- **Found a typo, edge case, or numerical discrepancy?** Report it in the [Official RS Monographs Errata Tracker](https://github.com/rs-monographs/quantitative-monographs-labs/issues/new?template=errata.yml).
- **Citation:** Click **"Cite this repository"** in the GitHub sidebar (powered by [`CITATION.cff`](CITATION.cff)) or use BibTeX:

```bibtex
@software{rsmonographs_quant_interview_probability_martingales_python,
  author = {RS Monographs Editorial Desk},
  title  = {Quant Interview Mathematics: Probability, Markov Chains & Martingales — Verified Python Companion Laboratories},
  year   = {2026},
  url    = {https://github.com/rs-monographs/quant-interview-probability-martingales-python},
  note   = {Companion code for Quant Interview Mathematics: Probability, Markov Chains & Martingales (https://rsmonographs.com/tracks/quant-interview-probability-martingales)}
}
```

## License

All Python scripts and Jupyter notebooks in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)). Linked full-text monographs, sample PDFs, and editorial diagrams remain **Copyright © 2026 RS Monographs — All Rights Reserved**.

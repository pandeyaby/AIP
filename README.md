# 🤖 AI Industrial Revolution Portfolio

**145 companies across Core AI Stack, Optics & Photonics, Quantum Computing, and Utilities & Power.**

Monte Carlo-driven quarterly sector rotation engine. Identifies optimal sector tilts every quarter to maximize risk-adjusted returns.

## 🔴 Live Dashboard
👉 **[pandeyaby.github.io/AIP](https://pandeyaby.github.io/AIP)**

## Q2 2026 Recommendation
- **Best Sector Tilt:** Utilities & Power (Sharpe 7.62)
- **Trailing momentum signal:** 138.6% annualized (last-quarter momentum extrapolated — not a forecast)
- **Portfolio mean estimate range P5→P95:** 62%→91% (spread of mean estimates across weight combinations — not outcome probabilities)
- 8,000 Monte Carlo simulations across 142 valid tickers

## How to read the outputs

- **Expected Return %** — trailing momentum signal: if last quarter's price trends continued for a full year, this is the projected return. It is backward-looking, not a forecast.
- **Sharpe Ratio** — historical return-to-volatility ratio on the same trailing window. A high Sharpe here reflects a strong recent trend, not a prediction of future efficiency.
- **P5→P95 Range** — the range of *average expected returns* across 8,000 random weight combinations. This is NOT an outcome probability range. It shows how sensitive the mean return estimate is to diversification choices.
- **Sector Tilt Winner** — the sector whose historical risk/return profile produced the best optimizer score when constrained to 30–50% of the portfolio. Use as a trend signal, not a guarantee.
- **Allocation Weights** — in-sample optimized weights based on recent price history. Rebalance quarterly and treat as a starting framework, not a precise prescription.

## How It Works

1. **Data:** Pulls 2 years of weekly prices via `yfinance` for all 145 companies
2. **Returns:** Blended signal — 60% recent momentum (last quarter) + 40% long-term mean
3. **Monte Carlo:** 8,000 random portfolio simulations → efficient frontier
4. **Sector Tilt:** For each of 4 sectors, optimizes weights with that sector at 30–50% allocation
5. **Rebalance:** Run quarterly → new allocation weights for next 3 months

## Companies
| Sector | Count | Avg Moat |
|--------|-------|----------|
| Core AI Stack | 86 | 3.8 |
| Optics & Photonics | 21 | 2.9 |
| Quantum Computing | 6 | 2.0 |
| Utilities & Power | 32 | 3.3 |

Added beyond spreadsheet: ARM, TSM, ASML, SentinelOne, Rubrik, The Trade Desk, Axon, GitLab

## Run Locally
```bash
pip install fastapi uvicorn yfinance numpy pandas scipy
python app.py
# → http://localhost:8765
```

## Deploy
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

---
*Not investment advice. Quantitative research tool only.*

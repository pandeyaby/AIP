# 🤖 AI Industrial Revolution Portfolio

[![CI](https://github.com/pandeyaby/AIP/actions/workflows/ci.yml/badge.svg)](https://github.com/pandeyaby/AIP/actions/workflows/ci.yml)

**145 companies across Core AI Stack, Optics & Photonics, Quantum Computing, and Utilities & Power.**

Monte Carlo-driven quarterly sector rotation engine. Identifies optimal sector tilts every quarter to maximize risk-adjusted returns.

## Live dashboard (static snapshot)

👉 **[pandeyaby.github.io/AIP](https://pandeyaby.github.io/AIP)**

> **GitHub Pages serves a static snapshot** from `docs/` (not the live FastAPI API).  
> Snapshot as of **2026-11-29** (quarter **2026Q4**). Rebuild with `python scripts/build_pages.py`.

### Example output (2026Q4 snapshot, as of 2026-11-29)

- **Best Sector Tilt:** Core AI Stack
- Trailing momentum / mean-estimate figures are backward-looking — see honesty labels in the UI
- 8,000 Monte Carlo simulations across 126 valid tickers

Screenshots (live app after a simulation run):

| Live dashboard | Allocation | Backtest | Pages snapshot |
|----------------|------------|----------|----------------|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Allocation](docs/screenshots/allocation.png) | ![Backtest](docs/screenshots/backtest.png) | ![Pages](docs/screenshots/pages-snapshot.png) |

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

Requires **Python 3.13+**.

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
# → http://127.0.0.1:8765  (or $PORT if set)
```

Or: `./start.sh` (uses `.venv/bin/python` when present, otherwise `python3`).

### Tests

```bash
pytest -q
```

### Refresh the GitHub Pages snapshot

```bash
python scripts/build_pages.py          # live yfinance pull + simulation
python scripts/build_pages.py --offline  # only bump snapshot metadata
```

## Deploy (FastAPI — separate hosting)

The live API is intended for its own host (e.g. Render). This repo includes `Dockerfile` (Python 3.13) and `render.yaml`; **deploy is not performed by this PR**.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/pandeyaby/AIP)

## License

MIT © 2026 Abhinav Pandey — see [LICENSE](LICENSE).

---
*Not investment advice. Quantitative research tool only.*

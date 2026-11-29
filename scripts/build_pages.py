#!/usr/bin/env python3
"""
Build the GitHub Pages static snapshot under docs/.

Writes docs/data.js from a live simulation (yfinance) when network is available.
Falls back to refreshing metadata on the existing data.js if the simulation cannot run.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DOCS = ROOT / "docs"
DATA_JS = DOCS / "data.js"


def _write_data_js(payload: dict) -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, separators=(",", ":"))
    DATA_JS.write_text(f"\nwindow.PORTFOLIO_DATA = {body};\n", encoding="utf-8")
    print(f"Wrote {DATA_JS} ({DATA_JS.stat().st_size:,} bytes)")


def _load_existing() -> dict | None:
    if not DATA_JS.exists():
        return None
    text = DATA_JS.read_text(encoding="utf-8")
    marker = "window.PORTFOLIO_DATA ="
    if marker not in text:
        return None
    raw = text.split(marker, 1)[1].strip().rstrip(";")
    return json.loads(raw)


def _fetch_returns(companies: list[dict]) -> dict:
    from engine import compute_expected_returns, compute_returns, fetch_prices

    tickers = [c["ticker"] for c in companies if c["ticker"] != "—"]
    prices = fetch_prices(tickers, period="6mo", interval="1wk", cache_hours=4)
    if prices.empty:
        raise RuntimeError("Could not fetch prices for returns")

    returns = compute_returns(prices)
    mu = compute_expected_returns(returns)
    ticker_meta = {c["ticker"]: c for c in companies}
    sector_returns: dict[str, list[float]] = {}
    ticker_returns = []

    for t in returns.columns:
        meta = ticker_meta.get(t, {})
        s = meta.get("sector", "unknown")
        r_annual = float(mu.get(t, 0))
        r_q = float(returns[t].tail(13).sum()) if t in returns.columns else 0.0
        sector_returns.setdefault(s, []).append(r_q)
        ticker_returns.append({
            "ticker": t,
            "company": meta.get("company", t),
            "sector": s,
            "quarterly_return_pct": round(r_q * 100, 2),
            "annual_expected_pct": round(r_annual * 100, 1),
            "moat": meta.get("moat", 0),
            "valuation": meta.get("valuation", ""),
        })

    sector_avg = {
        s: round(sum(v) / len(v) * 100, 2)
        for s, v in sector_returns.items() if v
    }
    ticker_returns.sort(key=lambda x: -x["quarterly_return_pct"])
    return {
        "sector_avg_quarterly_pct": sector_avg,
        "top_performers": ticker_returns[:20],
        "bottom_performers": ticker_returns[-10:],
        "all": ticker_returns,
    }


def build(force_network: bool = True) -> dict:
    snapshot_as_of = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    generated_at = datetime.now(timezone.utc).isoformat()

    companies = json.loads((ROOT / "companies.json").read_text(encoding="utf-8"))
    sim = None
    returns_payload = None
    backtest_payload = None
    source = "existing"

    if force_network:
        try:
            from engine import init_db, run_full_simulation

            init_db()
            print("Running full simulation for Pages snapshot...")
            sim = run_full_simulation(companies, progress_cb=lambda m: print(f"  {m}"))
            if "error" in sim:
                raise RuntimeError(sim["error"])

            print("Fetching sector returns...")
            returns_payload = _fetch_returns(companies)

            try:
                from backtest import run_walk_forward_backtest

                print("Running walk-forward backtest (may take a while)...")
                backtest_payload = run_walk_forward_backtest(
                    companies, start_quarter="2024Q1"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"Backtest skipped: {exc}")
                backtest_payload = None

            source = "live"
        except Exception as exc:  # noqa: BLE001
            print(f"Live build failed ({exc}); refreshing existing snapshot metadata.")
            existing = _load_existing()
            if not existing:
                raise
            sim = existing["sim"]
            returns_payload = existing.get("returns")
            backtest_payload = existing.get("backtest")
            companies = existing.get("companies", companies)
            source = "existing+timestamp"

    if sim is None:
        existing = _load_existing()
        if not existing:
            raise SystemExit("No simulation data and no existing docs/data.js")
        sim = existing["sim"]
        returns_payload = existing.get("returns")
        backtest_payload = existing.get("backtest")
        companies = existing.get("companies", companies)

    payload = {
        "sim": sim,
        "companies": companies,
        "returns": returns_payload or {},
        "backtest": backtest_payload,
        "generated_at": generated_at,
        "snapshot_as_of": snapshot_as_of,
        "quarter": sim.get("quarter"),
        "source": source,
    }
    _write_data_js(payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build docs/ GitHub Pages snapshot")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Only refresh snapshot_as_of on existing data.js (no network)",
    )
    args = parser.parse_args()
    build(force_network=not args.offline)


if __name__ == "__main__":
    main()

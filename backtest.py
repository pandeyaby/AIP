"""
Walk-Forward Backtesting Module
AI Industrial Revolution — Quarterly Sector Rotation Backtest
"""
import json
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, date
from pathlib import Path
from typing import Optional, Callable

from engine import (
    DB_PATH, COMPANIES_PATH,
    fetch_prices, compute_returns, compute_expected_returns,
    sector_tilt_analysis, RISK_FREE_RATE, TRADING_WEEKS,
)

# ─── Quarter Utilities ────────────────────────────────────────────────────────

QUARTER_DATE_RANGES = {
    "Q1": ("01-01", "03-31"),
    "Q2": ("04-01", "06-30"),
    "Q3": ("07-01", "09-30"),
    "Q4": ("10-01", "12-31"),
}


def get_quarter_date_range(quarter_str: str) -> tuple[str, str]:
    """
    "2024Q1" -> ("2024-01-01", "2024-03-31")
    "2024Q2" -> ("2024-04-01", "2024-06-30")
    "2024Q3" -> ("2024-07-01", "2024-09-30")
    "2024Q4" -> ("2024-10-01", "2024-12-31")
    """
    year, q = quarter_str.split("Q")
    start_mm_dd, end_mm_dd = QUARTER_DATE_RANGES[f"Q{q}"]
    return f"{year}-{start_mm_dd}", f"{year}-{end_mm_dd}"


def get_quarter_end_date(quarter_str: str) -> str:
    """Return the last day of the given quarter as YYYY-MM-DD."""
    _, end = get_quarter_date_range(quarter_str)
    return end


def previous_quarter(quarter_str: str) -> str:
    """Return the quarter immediately before the given one."""
    year, q = int(quarter_str.split("Q")[0]), int(quarter_str.split("Q")[1])
    if q == 1:
        return f"{year - 1}Q4"
    return f"{year}Q{q - 1}"


def next_quarter(quarter_str: str) -> str:
    """Return the quarter immediately after the given one."""
    year, q = int(quarter_str.split("Q")[0]), int(quarter_str.split("Q")[1])
    if q == 4:
        return f"{year + 1}Q1"
    return f"{year}Q{q + 1}"


def get_current_quarter() -> str:
    now = datetime.now()
    q = (now.month - 1) // 3 + 1
    return f"{now.year}Q{q}"


def enumerate_quarters(start: str, end: str) -> list[str]:
    """Return list of quarters from start (inclusive) to end (inclusive)."""
    quarters = []
    cur = start
    while True:
        quarters.append(cur)
        if cur == end:
            break
        cur = next_quarter(cur)
        # Safety: avoid infinite loop if end is somehow before start
        if len(quarters) > 100:
            break
    return quarters


# ─── Realized Return ─────────────────────────────────────────────────────────

def compute_realized_return(
    weights: dict,          # {ticker: weight}
    quarter_str: str,       # the quarter to measure e.g. "2024Q1"
    prices_df: pd.DataFrame,
) -> dict:
    """
    Given portfolio weights and a quarter, compute realized returns.
    Returns:
      - realized_return_pct: weighted portfolio log return * 100
      - sector_breakdown: {sector: return_pct} contribution (raw, not weighted)
      - best_position / worst_position: {ticker, return_pct}
      - tickers_found: count of tickers with data in that quarter
    """
    q_start, q_end = get_quarter_date_range(quarter_str)
    q_start_ts = pd.Timestamp(q_start)
    q_end_ts = pd.Timestamp(q_end)

    # Slice to the quarter
    in_quarter = prices_df.loc[
        (prices_df.index >= q_start_ts) & (prices_df.index <= q_end_ts)
    ]

    if in_quarter.empty or len(in_quarter) < 2:
        return {
            "realized_return_pct": None,
            "sector_breakdown": {},
            "best_position": None,
            "worst_position": None,
            "tickers_found": 0,
            "note": "Insufficient price data for this quarter",
        }

    # Compute period return per ticker: log(last/first)
    ticker_returns = {}
    for ticker in weights:
        if ticker not in in_quarter.columns:
            continue
        series = in_quarter[ticker].dropna()
        if len(series) < 2:
            continue
        first_price = series.iloc[0]
        last_price = series.iloc[-1]
        if first_price <= 0:
            continue
        period_return = float(np.log(last_price / first_price))
        ticker_returns[ticker] = period_return

    if not ticker_returns:
        return {
            "realized_return_pct": None,
            "sector_breakdown": {},
            "best_position": None,
            "worst_position": None,
            "tickers_found": 0,
            "note": "No tickers with data in this quarter",
        }

    # Renormalize weights to only tickers we have data for
    valid_weights = {t: w for t, w in weights.items() if t in ticker_returns}
    total_w = sum(valid_weights.values())
    if total_w <= 0:
        return {
            "realized_return_pct": None,
            "sector_breakdown": {},
            "best_position": None,
            "worst_position": None,
            "tickers_found": 0,
            "note": "All tickers had zero weight after renormalization",
        }
    norm_weights = {t: w / total_w for t, w in valid_weights.items()}

    # Weighted portfolio return
    portfolio_return = sum(norm_weights[t] * ticker_returns[t] for t in norm_weights)

    # Sector breakdown: unweighted average return per sector
    # Load company metadata from companies.json for sector mapping
    companies_path = COMPANIES_PATH
    with open(companies_path) as f:
        companies = json.load(f)
    ticker_sector = {c["ticker"]: c.get("sector", "unknown") for c in companies}

    sector_returns: dict[str, list[float]] = {}
    for t, r in ticker_returns.items():
        sector = ticker_sector.get(t, "unknown")
        sector_returns.setdefault(sector, []).append(r)

    sector_breakdown = {
        s: round(float(np.mean(rs)) * 100, 2)
        for s, rs in sector_returns.items()
    }

    # Best and worst individual positions (by actual return, regardless of weight)
    sorted_by_return = sorted(ticker_returns.items(), key=lambda x: x[1], reverse=True)
    best_ticker, best_r = sorted_by_return[0]
    worst_ticker, worst_r = sorted_by_return[-1]

    return {
        "realized_return_pct": round(portfolio_return * 100, 2),
        "sector_breakdown": sector_breakdown,
        "best_position": {"ticker": best_ticker, "return_pct": round(best_r * 100, 2)},
        "worst_position": {"ticker": worst_ticker, "return_pct": round(worst_r * 100, 2)},
        "tickers_found": len(ticker_returns),
    }


# ─── Walk-Forward Backtest ────────────────────────────────────────────────────

def run_walk_forward_backtest(
    companies: list[dict],
    start_quarter: str = "2024Q1",
    progress_cb: Optional[Callable] = None,
) -> dict:
    """
    Run walk-forward quarterly backtesting.

    For each quarter from start_quarter to the quarter BEFORE the current one
    (since we need out-of-sample data to exist):
      1. Train on all price history strictly BEFORE that quarter started
      2. Run sector_tilt_analysis on historical data
      3. Record the recommended weights and sector tilt
      4. Measure realized return WITHIN that quarter
      5. Compare vs equal-weight benchmark

    Returns a dict with:
      - results: list of per-quarter result dicts
      - summary: aggregate stats
    """
    # Filter to tradeable tickers (same logic as run_full_simulation)
    tradeable = [
        c for c in companies
        if c.get("ticker") and c["ticker"] != "—"
        and c.get("moat", 0) >= 2
    ]
    tickers = [c["ticker"] for c in tradeable]

    if progress_cb:
        progress_cb({"step": "backtest_fetch_prices", "n_tickers": len(tickers)})

    # Fetch a long price history once — use 5y so we have plenty of pre-2024 data
    prices_df = fetch_prices(tickers, period="5y", interval="1wk", cache_hours=6)
    if prices_df.empty:
        return {"error": "Could not fetch price data for backtest"}

    # Determine quarters to evaluate: from start_quarter up to and including
    # the quarter that has already fully ended (i.e., we have out-of-sample data)
    current_q = get_current_quarter()
    # The most recent quarter we can measure is the one before current (it has ended)
    last_measurable = previous_quarter(current_q)

    # Build list of quarters
    quarters_to_eval = enumerate_quarters(start_quarter, last_measurable)

    if not quarters_to_eval:
        return {"error": f"No quarters to evaluate between {start_quarter} and {last_measurable}"}

    results = []

    for i, quarter in enumerate(quarters_to_eval):
        if progress_cb:
            progress_cb({
                "step": "backtest_quarter",
                "quarter": quarter,
                "idx": i,
                "total": len(quarters_to_eval),
            })

        q_start, q_end = get_quarter_date_range(quarter)
        train_end = (pd.Timestamp(q_start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        # ── Training slice: all data strictly before quarter start ──
        train_prices = prices_df.loc[prices_df.index < pd.Timestamp(q_start)]

        if train_prices.empty or len(train_prices) < 40:
            results.append({
                "quarter": quarter,
                "train_end": train_end,
                "skipped": True,
                "skip_reason": "Insufficient training data before this quarter",
            })
            continue

        # Compute returns on training data
        try:
            train_returns = compute_returns(train_prices)
        except Exception as e:
            results.append({
                "quarter": quarter,
                "train_end": train_end,
                "skipped": True,
                "skip_reason": f"compute_returns error: {e}",
            })
            continue

        if train_returns.empty or len(train_returns.columns) < 5:
            results.append({
                "quarter": quarter,
                "train_end": train_end,
                "skipped": True,
                "skip_reason": "Too few valid tickers after filtering",
            })
            continue

        valid_tickers = list(train_returns.columns)
        valid_companies = [c for c in tradeable if c["ticker"] in valid_tickers]

        # ── Sector tilt optimization on training data ──
        try:
            tilt_result = sector_tilt_analysis(train_returns, valid_companies)
        except Exception as e:
            results.append({
                "quarter": quarter,
                "train_end": train_end,
                "skipped": True,
                "skip_reason": f"sector_tilt_analysis error: {e}",
            })
            continue

        best_sector = tilt_result.get("best_sector")
        tilts = tilt_result.get("tilts", {})

        if best_sector and best_sector in tilts:
            tilt_data = tilts[best_sector]
            recommended_weights = tilt_data["weights"]
            predicted_sharpe = tilt_data["sharpe"]
            predicted_return_pct = round(tilt_data["return"] * 100, 1)
        else:
            # Fallback: equal weight if optimizer failed
            recommended_weights = {t: 1.0 / len(valid_tickers) for t in valid_tickers}
            predicted_sharpe = None
            predicted_return_pct = None

        # ── Equal-weight benchmark ──
        eq_weights = {t: 1.0 / len(valid_tickers) for t in valid_tickers}

        # ── Realized returns for this quarter ──
        realized = compute_realized_return(recommended_weights, quarter, prices_df)
        benchmark = compute_realized_return(eq_weights, quarter, prices_df)

        realized_return_pct = realized.get("realized_return_pct")
        benchmark_return_pct = benchmark.get("realized_return_pct")

        # vs_benchmark: only meaningful when both values exist
        if realized_return_pct is not None and benchmark_return_pct is not None:
            vs_benchmark_pct = round(realized_return_pct - benchmark_return_pct, 2)
            beat_benchmark = vs_benchmark_pct > 0
        else:
            vs_benchmark_pct = None
            beat_benchmark = None

        # ── Sector-tilt accuracy ──
        # Did the recommended sector actually outperform in the realized period?
        sector_breakdown = realized.get("sector_breakdown", {})
        sector_outperformed = None
        if best_sector and sector_breakdown:
            other_sector_returns = [v for s, v in sector_breakdown.items() if s != best_sector]
            recommended_sector_return = sector_breakdown.get(best_sector)
            if recommended_sector_return is not None and other_sector_returns:
                avg_other = float(np.mean(other_sector_returns))
                sector_outperformed = recommended_sector_return > avg_other

        result = {
            "quarter": quarter,
            "train_end": train_end,
            "n_valid_tickers": len(valid_tickers),
            "recommended_sector_tilt": best_sector,
            "predicted_sharpe": round(predicted_sharpe, 3) if predicted_sharpe else None,
            "predicted_return_pct": predicted_return_pct,
            "realized_return_pct": realized_return_pct,
            "benchmark_return_pct": benchmark_return_pct,
            "vs_benchmark_pct": vs_benchmark_pct,
            "beat_benchmark": beat_benchmark,
            "sector_tilt_outperformed": sector_outperformed,
            "best_position": realized.get("best_position"),
            "worst_position": realized.get("worst_position"),
            "sector_breakdown": sector_breakdown,
            "tickers_found_in_quarter": realized.get("tickers_found", 0),
            "skipped": False,
        }
        if realized.get("note"):
            result["note"] = realized["note"]

        results.append(result)

    # ── Summary ──
    summary = backtest_summary(results)

    return {
        "start_quarter": start_quarter,
        "end_quarter": last_measurable,
        "n_quarters_evaluated": len(quarters_to_eval),
        "results": results,
        "summary": summary,
    }


# ─── Summary ─────────────────────────────────────────────────────────────────

def backtest_summary(results: list[dict]) -> dict:
    """
    Aggregate across all quarters:
    - Hit rate: % of quarters where model beat equal-weight benchmark
    - Average realized return vs equal-weight benchmark
    - Best quarter, worst quarter
    - Sector tilt accuracy: % of quarters where recommended sector actually outperformed
    """
    valid = [r for r in results if not r.get("skipped") and r.get("realized_return_pct") is not None]

    if not valid:
        return {"note": "No valid quarters with realized returns to summarize"}

    realized_returns = [r["realized_return_pct"] for r in valid]
    benchmark_returns = [r["benchmark_return_pct"] for r in valid if r.get("benchmark_return_pct") is not None]
    vs_benchmarks = [r["vs_benchmark_pct"] for r in valid if r.get("vs_benchmark_pct") is not None]

    # Hit rate
    beat_count = sum(1 for r in valid if r.get("beat_benchmark") is True)
    total_with_benchmark = sum(1 for r in valid if r.get("beat_benchmark") is not None)
    hit_rate_pct = round(beat_count / total_with_benchmark * 100, 1) if total_with_benchmark > 0 else None

    # Sector tilt accuracy
    tilt_correct = sum(1 for r in valid if r.get("sector_tilt_outperformed") is True)
    tilt_total = sum(1 for r in valid if r.get("sector_tilt_outperformed") is not None)
    tilt_accuracy_pct = round(tilt_correct / tilt_total * 100, 1) if tilt_total > 0 else None

    # Best and worst quarters by realized return
    best_q = max(valid, key=lambda r: r["realized_return_pct"])
    worst_q = min(valid, key=lambda r: r["realized_return_pct"])

    # Cumulative portfolio return (sum of log returns = log of cumulative)
    cumulative_realized = float(np.exp(sum(r / 100 for r in realized_returns)) - 1) * 100
    cumulative_benchmark = (
        float(np.exp(sum(r / 100 for r in benchmark_returns)) - 1) * 100
        if benchmark_returns else None
    )

    # Sector tilt frequency
    sector_counts: dict[str, int] = {}
    for r in valid:
        s = r.get("recommended_sector_tilt")
        if s:
            sector_counts[s] = sector_counts.get(s, 0) + 1

    return {
        "n_valid_quarters": len(valid),
        "hit_rate_pct": hit_rate_pct,
        "avg_realized_return_pct": round(float(np.mean(realized_returns)), 2),
        "avg_benchmark_return_pct": round(float(np.mean(benchmark_returns)), 2) if benchmark_returns else None,
        "avg_vs_benchmark_pct": round(float(np.mean(vs_benchmarks)), 2) if vs_benchmarks else None,
        "cumulative_realized_return_pct": round(cumulative_realized, 2),
        "cumulative_benchmark_return_pct": round(cumulative_benchmark, 2) if cumulative_benchmark is not None else None,
        "sector_tilt_accuracy_pct": tilt_accuracy_pct,
        "best_quarter": {
            "quarter": best_q["quarter"],
            "realized_return_pct": best_q["realized_return_pct"],
            "vs_benchmark_pct": best_q.get("vs_benchmark_pct"),
        },
        "worst_quarter": {
            "quarter": worst_q["quarter"],
            "realized_return_pct": worst_q["realized_return_pct"],
            "vs_benchmark_pct": worst_q.get("vs_benchmark_pct"),
        },
        "sector_tilt_frequency": sector_counts,
        "n_quarters_skipped": sum(1 for r in results if r.get("skipped")),
    }


# ─── DB Persistence ───────────────────────────────────────────────────────────

def save_backtest_to_db(backtest_result: dict) -> None:
    """Persist the full backtest result as JSON in the backtests table."""
    conn = sqlite3.connect(DB_PATH)
    now = datetime.now().isoformat()
    conn.execute("""
        INSERT OR REPLACE INTO backtests (run_key, result_json, run_at)
        VALUES (?, ?, ?)
    """, ("latest", json.dumps(backtest_result), now))
    conn.commit()
    conn.close()


def load_backtest_from_db() -> Optional[dict]:
    """Load the most recent cached backtest result from DB, or None."""
    try:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute(
            "SELECT result_json, run_at FROM backtests WHERE run_key='latest'"
        ).fetchone()
        conn.close()
        if row:
            result = json.loads(row[0])
            result["cached_at"] = row[1]
            return result
    except Exception:
        pass
    return None


# ─── Standalone entry point ───────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    with open(COMPANIES_PATH) as f:
        companies = json.load(f)

    start = sys.argv[1] if len(sys.argv) > 1 else "2024Q1"
    print(f"Running walk-forward backtest from {start} ...")

    def cb(msg):
        print(f"  {msg}")

    result = run_walk_forward_backtest(companies, start_quarter=start, progress_cb=cb)
    print(f"\nSummary: {json.dumps(result.get('summary', {}), indent=2)}")
    print(f"Quarters evaluated: {result.get('n_quarters_evaluated')}")

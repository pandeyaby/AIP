"""
AI Industrial Revolution Portfolio — FastAPI Server
Quarterly Monte Carlo Sector Rotation Engine
"""
import json
import math
import asyncio
import os
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from engine import (
    init_db, get_current_quarter, run_full_simulation,
    get_allocation_history, fetch_prices, compute_returns,
    compute_expected_returns, COMPANIES_PATH
)
from backtest import (
    run_walk_forward_backtest, save_backtest_to_db, load_backtest_from_db
)

BASE_DIR = Path(__file__).parent

# Load companies
with open(COMPANIES_PATH) as f:
    COMPANIES = json.load(f)

app = FastAPI(title="AI Industrial Revolution Portfolio", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Simulation state
_sim_state = {"running": False, "progress": [], "result": None, "error": None}


def _progress_cb(msg: dict):
    _sim_state["progress"].append(msg)
    print(f"[SIM] {msg}")


# ─── Static ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = BASE_DIR / "static" / "index.html"
    return FileResponse(html_path)


# ─── Companies ────────────────────────────────────────────────────────────────

@app.get("/api/companies")
async def get_companies(sector: Optional[str] = None, min_moat: int = 0):
    cos = COMPANIES
    if sector:
        cos = [c for c in cos if c["sector"] == sector]
    if min_moat:
        cos = [c for c in cos if c["moat"] >= min_moat]
    return {
        "total": len(cos),
        "companies": cos,
        "sectors": list({c["sector"] for c in COMPANIES}),
    }


@app.get("/api/companies/summary")
async def companies_summary():
    sectors = {}
    for c in COMPANIES:
        s = c["sector"]
        sectors.setdefault(s, {"count": 0, "avg_moat": 0, "moats": []})
        sectors[s]["count"] += 1
        sectors[s]["moats"].append(c["moat"])
    for s in sectors:
        m = sectors[s]["moats"]
        sectors[s]["avg_moat"] = round(sum(m) / len(m), 1)
        del sectors[s]["moats"]
    return {"total": len(COMPANIES), "by_sector": sectors}


# ─── Prices ───────────────────────────────────────────────────────────────────

@app.get("/api/prices")
async def get_prices(tickers: Optional[str] = None):
    """Fetch latest prices. tickers = comma-separated or all."""
    t_list = tickers.split(",") if tickers else [c["ticker"] for c in COMPANIES if c["ticker"] != "—"]
    prices = fetch_prices(t_list, period="3mo", interval="1wk", cache_hours=1)
    if prices.empty:
        raise HTTPException(status_code=503, detail="Could not fetch prices")
    latest = {t: round(float(prices[t].iloc[-1]), 2) for t in prices.columns if not prices[t].isna().all()}
    prev = {t: round(float(prices[t].iloc[-2]), 2) for t in prices.columns if len(prices[t].dropna()) >= 2}
    changes = {t: round((latest[t] / prev[t] - 1) * 100, 2) for t in latest if t in prev}
    return {"prices": latest, "prev": prev, "week_pct_change": changes, "n": len(latest)}


# ─── Simulation ───────────────────────────────────────────────────────────────

@app.post("/api/simulate")
async def start_simulation(background_tasks: BackgroundTasks):
    if _sim_state["running"]:
        return {"status": "already_running", "progress": _sim_state["progress"]}

    _sim_state.update({"running": True, "progress": [], "result": None, "error": None})

    def _run():
        try:
            result = run_full_simulation(COMPANIES, progress_cb=_progress_cb)
            _sim_state["result"] = result
        except Exception as e:
            _sim_state["error"] = str(e)
            print(f"[SIM ERROR] {e}")
        finally:
            _sim_state["running"] = False

    background_tasks.add_task(_run)
    return {"status": "started", "quarter": get_current_quarter()}


@app.get("/api/simulate/status")
async def sim_status():
    return {
        "running": _sim_state["running"],
        "progress": _sim_state["progress"],
        "done": _sim_state["result"] is not None,
        "error": _sim_state["error"],
    }


@app.get("/api/simulate/result")
async def sim_result():
    if _sim_state["running"]:
        return {"status": "running"}
    if _sim_state["error"]:
        raise HTTPException(status_code=500, detail=_sim_state["error"])
    if _sim_state["result"] is None:
        raise HTTPException(status_code=404, detail="No simulation run yet. POST /api/simulate first.")
    return _sim_state["result"]


# ─── Allocation ───────────────────────────────────────────────────────────────

@app.get("/api/allocation/current")
async def current_allocation():
    """Return latest saved allocation from DB (without re-running simulation)."""
    history = get_allocation_history()
    if not history:
        raise HTTPException(status_code=404, detail="No allocations yet. Run simulation first.")
    latest = history[0]
    # Enrich with company data
    ticker_meta = {c["ticker"]: c for c in COMPANIES}
    for a in latest["allocations"]:
        meta = ticker_meta.get(a["ticker"], {})
        a["company"] = meta.get("company", a["ticker"])
        a["moat"] = meta.get("moat", 0)
        a["valuation"] = meta.get("valuation", "")
        a["layer"] = meta.get("layer", "")
    return latest


@app.get("/api/allocation/history")
async def allocation_history():
    history = get_allocation_history()
    if not history:
        raise HTTPException(status_code=404, detail="No allocation history yet.")
    return {"quarters": history}


@app.get("/api/allocation/diff")
async def allocation_diff():
    """Quarter-over-quarter allocation diff: positions and sector shifts."""
    history = get_allocation_history()
    if len(history) < 2:
        return {"status": "insufficient_history", "quarters_available": len(history)}

    current = history[0]
    previous = history[1]

    curr_q = current["quarter"]
    prev_q = previous["quarter"]

    # Build ticker → weight maps
    curr_map = {a["ticker"]: {"weight": a["weight"], "sector": a["sector"]}
                for a in current["allocations"]}
    prev_map = {a["ticker"]: {"weight": a["weight"], "sector": a["sector"]}
                for a in previous["allocations"]}

    # Enrich with company name
    ticker_meta = {c["ticker"]: c for c in COMPANIES}

    all_tickers = set(curr_map) | set(prev_map)
    positions = []
    summary = {"new_positions": 0, "removed_positions": 0,
               "increased": 0, "decreased": 0, "unchanged": 0}

    for ticker in all_tickers:
        in_curr = ticker in curr_map
        in_prev = ticker in prev_map

        curr_weight = curr_map[ticker]["weight"] if in_curr else 0.0
        prev_weight = prev_map[ticker]["weight"] if in_prev else 0.0
        sector = (curr_map[ticker]["sector"] if in_curr
                  else prev_map[ticker]["sector"])
        meta = ticker_meta.get(ticker, {})
        company = meta.get("company", ticker)
        delta = round(curr_weight - prev_weight, 2)

        if in_curr and not in_prev:
            change = "new"
            summary["new_positions"] += 1
        elif in_prev and not in_curr:
            change = "removed"
            summary["removed_positions"] += 1
        elif delta > 0.5:
            change = "increased"
            summary["increased"] += 1
        elif delta < -0.5:
            change = "decreased"
            summary["decreased"] += 1
        else:
            change = "unchanged"
            summary["unchanged"] += 1

        positions.append({
            "ticker": ticker,
            "company": company,
            "sector": sector,
            "change": change,
            "prev_weight": round(prev_weight, 2),
            "curr_weight": round(curr_weight, 2),
            "delta": delta,
        })

    # Sort: new first, then removed, then by abs delta desc
    change_order = {"new": 0, "removed": 1, "increased": 2, "decreased": 3, "unchanged": 4}
    positions.sort(key=lambda p: (change_order[p["change"]], -abs(p["delta"])))

    # Sector allocation comparison
    curr_sector: dict[str, float] = {}
    for a in current["allocations"]:
        s = a["sector"]
        curr_sector[s] = round(curr_sector.get(s, 0) + a["weight"], 2)

    prev_sector: dict[str, float] = {}
    for a in previous["allocations"]:
        s = a["sector"]
        prev_sector[s] = round(prev_sector.get(s, 0) + a["weight"], 2)

    all_sectors = set(curr_sector) | set(prev_sector)
    sector_shift = {}
    for s in all_sectors:
        prev_pct = round(prev_sector.get(s, 0.0), 2)
        curr_pct = round(curr_sector.get(s, 0.0), 2)
        sector_shift[s] = {
            "prev_pct": prev_pct,
            "curr_pct": curr_pct,
            "delta": round(curr_pct - prev_pct, 2),
        }

    # Best sector each quarter (prefer simulation metadata, fall back to highest weight)
    prev_best = (previous.get("simulation") or {}).get("best_sector_tilt")
    curr_best = (current.get("simulation") or {}).get("best_sector_tilt")
    if not prev_best:
        prev_best = max(prev_sector, key=lambda s: prev_sector[s]) if prev_sector else None
    if not curr_best:
        curr_best = max(curr_sector, key=lambda s: curr_sector[s]) if curr_sector else None

    tilt_changed = prev_best != curr_best

    return {
        "current_quarter": curr_q,
        "previous_quarter": prev_q,
        "sector_shift": sector_shift,
        "tilt_changed": tilt_changed,
        "prev_best_sector": prev_best,
        "curr_best_sector": curr_best,
        "positions": positions,
        "summary": summary,
    }


@app.get("/api/allocation/sizing")
async def allocation_sizing(portfolio_value: float = 10000, quarter: Optional[str] = None):
    """
    Compute dollar position sizing for a given portfolio value.
    Uses the latest (or specified quarter) allocation weights from DB,
    then fetches recent prices to compute whole-share positions.
    """
    history = get_allocation_history()
    if not history:
        raise HTTPException(status_code=404, detail="No allocations yet. Run simulation first.")

    # Find the target quarter entry
    if quarter:
        entry = next((h for h in history if h["quarter"] == quarter), None)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"No allocation found for quarter {quarter}")
    else:
        entry = history[0]  # most recent

    used_quarter = entry["quarter"]
    allocations = entry.get("allocations", [])
    if not allocations:
        raise HTTPException(status_code=404, detail="No allocations in the selected quarter.")

    # Enrich with company metadata
    ticker_meta = {c["ticker"]: c for c in COMPANIES}
    tickers = [a["ticker"] for a in allocations]

    # Fetch recent prices (5d daily, take most recent close)
    prices_df = fetch_prices(tickers, period="5d", interval="1d", cache_hours=1)

    # Build latest price map
    latest_prices = {}
    if not prices_df.empty:
        for t in prices_df.columns:
            series = prices_df[t].dropna()
            if not series.empty:
                latest_prices[t] = float(series.iloc[-1])

    positions = []
    for a in allocations:
        t = a["ticker"]
        weight_pct = a["weight"]
        meta = ticker_meta.get(t, {})

        price = latest_prices.get(t)
        target_dollars = round(weight_pct / 100 * portfolio_value, 2)

        if price and price > 0:
            shares = math.floor(target_dollars / price)
            actual_dollars = round(shares * price, 2)
            leftover = round(target_dollars - actual_dollars, 2)
        else:
            shares = 0
            actual_dollars = 0.0
            leftover = round(target_dollars, 2)

        positions.append({
            "ticker": t,
            "company": meta.get("company", t),
            "sector": a.get("sector", meta.get("sector", "")),
            "weight_pct": weight_pct,
            "target_dollars": target_dollars,
            "price": round(price, 2) if price else None,
            "shares": shares,
            "actual_dollars": actual_dollars,
            "leftover": leftover,
        })

    # Sort by target_dollars descending
    positions.sort(key=lambda x: -x["target_dollars"])

    total_invested = round(sum(p["actual_dollars"] for p in positions), 2)
    cash_leftover = round(portfolio_value - total_invested, 2)
    coverage_pct = round(total_invested / portfolio_value * 100, 2) if portfolio_value > 0 else 0.0

    return {
        "portfolio_value": portfolio_value,
        "quarter": used_quarter,
        "total_invested": total_invested,
        "cash_leftover": cash_leftover,
        "coverage_pct": coverage_pct,
        "positions": positions,
    }


# ─── Returns Analysis ─────────────────────────────────────────────────────────

@app.get("/api/returns")
async def sector_returns():
    """Last quarter's actual returns by sector."""
    tickers = [c["ticker"] for c in COMPANIES if c["ticker"] != "—"]
    prices = fetch_prices(tickers, period="6mo", interval="1wk", cache_hours=4)
    if prices.empty:
        raise HTTPException(status_code=503, detail="Could not fetch prices")

    returns = compute_returns(prices)
    mu = compute_expected_returns(returns)

    ticker_meta = {c["ticker"]: c for c in COMPANIES}
    sector_returns = {}
    ticker_returns = []

    for t in returns.columns:
        meta = ticker_meta.get(t, {})
        s = meta.get("sector", "unknown")
        r_annual = float(mu.get(t, 0))
        # Last 13 weeks (1 quarter)
        r_q = float(returns[t].tail(13).sum()) if t in returns.columns else 0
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


# ─── Backtest ─────────────────────────────────────────────────────────────────

@app.get("/api/backtest")
async def get_backtest(
    start_quarter: str = "2024Q1",
    force_refresh: bool = False,
):
    """
    Run walk-forward quarterly backtest and return results.

    Uses cached results from DB when available. Pass force_refresh=true to rerun.
    Note: first run takes several minutes as it fetches 5y of price data.
    """
    init_db()

    if not force_refresh:
        cached = load_backtest_from_db()
        if cached:
            cached["from_cache"] = True
            return cached

    def _progress(msg: dict):
        print(f"[BACKTEST] {msg}")

    result = run_walk_forward_backtest(
        COMPANIES,
        start_quarter=start_quarter,
        progress_cb=_progress,
    )

    if "error" not in result:
        save_backtest_to_db(result)

    result["from_cache"] = False
    return result


# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()
    port = int(os.environ.get("PORT", 8765))
    host = os.environ.get("HOST", "0.0.0.0")
    print("🚀 AI Industrial Revolution Portfolio")
    print(f"   Companies: {len(COMPANIES)}")
    print(f"   Quarter:   {get_current_quarter()}")
    print(f"   URL:       http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")

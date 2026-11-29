"""Unit tests for engine math on synthetic prices (no network)."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from engine import compute_expected_returns, compute_returns, run_monte_carlo


def _synthetic_prices(n_weeks: int = 80, n_tickers: int = 8, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 5)
    index = pd.DatetimeIndex([start + timedelta(weeks=i) for i in range(n_weeks)])
    tickers = [f"T{i}" for i in range(n_tickers)]
    # Geometric random walks with mild drift
    rets = rng.normal(0.002, 0.03, size=(n_weeks, n_tickers))
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    # Inject a couple of NaN gaps that ffill should handle (when series is long enough)
    if n_weeks > 12:
        prices[10, 0] = np.nan
        prices[11, 0] = np.nan
    if n_weeks > 21 and n_tickers > 1:
        prices[20, 1] = np.nan
    return pd.DataFrame(prices, index=index, columns=tickers)


def test_compute_returns_ffill_and_shape():
    prices = _synthetic_prices()
    returns = compute_returns(prices)
    assert not returns.empty
    assert returns.shape[1] == prices.shape[1]
    assert not returns.isna().any().any()
    # Log returns should be finite
    assert np.isfinite(returns.to_numpy()).all()


def test_compute_expected_returns_annualized():
    prices = _synthetic_prices()
    returns = compute_returns(prices)
    mu = compute_expected_returns(returns)
    assert len(mu) == returns.shape[1]
    assert np.isfinite(mu.to_numpy()).all()


def test_monte_carlo_on_synthetic_data():
    prices = _synthetic_prices(n_weeks=80, n_tickers=6)
    returns = compute_returns(prices)
    result = run_monte_carlo(returns, n_simulations=500)
    assert "error" not in result
    assert result["n_simulations"] == 500
    assert "best_sharpe" in result
    assert "weights" in result["best_sharpe"]
    assert abs(sum(result["best_sharpe"]["weights"].values()) - 1.0) < 1e-6
    assert "percentiles" in result
    assert result["percentiles"]["p5_return"] <= result["percentiles"]["p95_return"]


def test_compute_returns_insufficient_history_drops_tickers():
    prices = _synthetic_prices(n_weeks=20, n_tickers=3)
    returns = compute_returns(prices)
    # Need >=40 weeks; short history should yield empty / no columns
    assert returns.empty or returns.shape[1] == 0

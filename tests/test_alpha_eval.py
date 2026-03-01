"""Tests for alpha evaluation framework."""

import numpy as np
import pandas as pd
import pytest

from alpha_eval.backtester import (
    KellySizer,
    SignalBacktester,
    Transaction,
    TransactionCostModel,
    compute_metrics,
)


@pytest.fixture
def cost_model():
    return TransactionCostModel(spread_bps=30, slippage_bps=20, gas_usd=0.10)


@pytest.fixture
def sizer():
    return KellySizer(kelly_fraction=0.25, max_position_pct=0.10, capital_usd=100_000)


@pytest.fixture
def sample_signals():
    idx = pd.date_range("2024-01-01", periods=50, freq="4h")
    return pd.DataFrame({
        "timestamp": idx,
        "market_id": "test_market",
        "direction": ["LONG"] * 25 + ["SHORT"] * 25,
        "strength": np.random.uniform(0.55, 0.85, 50),
        "expected_edge_bps": np.random.uniform(50, 200, 50),
        "horizon_hours": [4.0] * 50,
    })


@pytest.fixture
def sample_price_data():
    idx = pd.date_range("2024-01-01", periods=500, freq="30min")
    prices = 0.5 + np.cumsum(np.random.normal(0, 0.005, 500))
    prices = np.clip(prices, 0.02, 0.98)
    return pd.DataFrame({
        "timestamp": idx,
        "market_id": "test_market",
        "price": prices,
        "liquidity_usd": 50_000,
    })


class TestTransactionCostModel:
    def test_compute_costs_returns_dict(self, cost_model):
        costs = cost_model.compute_costs(size_usd=1000, price=0.5)
        assert "total_cost_usd" in costs
        assert "spread_cost_usd" in costs
        assert costs["total_cost_usd"] > 0

    def test_larger_order_has_higher_slippage(self, cost_model):
        small = cost_model.compute_costs(1_000, 0.5, liquidity_usd=100_000)
        large = cost_model.compute_costs(10_000, 0.5, liquidity_usd=100_000)
        assert large["total_cost_usd"] > small["total_cost_usd"]

    def test_cost_bps_reasonable(self, cost_model):
        costs = cost_model.compute_costs(10_000, 0.5, liquidity_usd=500_000)
        assert 0 < costs["effective_cost_bps"] < 500


class TestKellySizer:
    def test_long_position_sizing(self, sizer):
        result = sizer.compute_kelly_size(entry_price=0.40, win_probability=0.55, direction="LONG")
        assert result["size_usd"] >= 0
        assert result["kelly_full"] > 0  # Positive edge

    def test_no_edge_returns_zero(self, sizer):
        result = sizer.compute_kelly_size(entry_price=0.50, win_probability=0.50, direction="LONG")
        assert result["kelly_full"] <= 0

    def test_size_capped_by_max_position(self, sizer):
        result = sizer.compute_kelly_size(entry_price=0.20, win_probability=0.90, direction="LONG")
        assert result["size_usd"] <= sizer.capital_usd * sizer.max_position_pct * 1.01

    def test_short_position_sizing(self, sizer):
        result = sizer.compute_kelly_size(entry_price=0.80, win_probability=0.40, direction="SHORT")
        assert result["size_usd"] >= 0


class TestSignalBacktester:
    def test_run_returns_transactions_and_equity(
        self, sample_signals, sample_price_data
    ):
        backtester = SignalBacktester()
        txns, equity = backtester.run(sample_signals, sample_price_data)
        assert isinstance(txns, list)
        assert isinstance(equity, pd.Series)

    def test_transactions_have_correct_structure(
        self, sample_signals, sample_price_data
    ):
        backtester = SignalBacktester()
        txns, _ = backtester.run(sample_signals, sample_price_data)
        if txns:
            t = txns[0]
            assert hasattr(t, "net_pnl_usd")
            assert hasattr(t, "gross_pnl_usd")
            assert hasattr(t, "spread_cost_usd")


class TestComputeMetrics:
    def test_empty_transactions_returns_zero_metrics(self):
        metrics = compute_metrics([], pd.Series(dtype=float))
        assert metrics.n_trades == 0
        assert metrics.sharpe_ratio == 0.0

    def test_metrics_with_trades(self, sample_signals, sample_price_data):
        backtester = SignalBacktester()
        txns, equity = backtester.run(sample_signals, sample_price_data)
        if txns:
            metrics = compute_metrics(txns, equity)
            assert isinstance(metrics.sharpe_ratio, float)
            assert isinstance(metrics.win_rate, float)
            assert 0.0 <= metrics.win_rate <= 1.0
            assert metrics.n_trades == len(txns)

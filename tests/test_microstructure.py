"""Tests for microstructure module."""

import numpy as np
import pandas as pd
import pytest

from modules.microstructure.order_book import (
    compute_order_book_features,
    compute_vpin,
    parse_order_book_levels,
)


@pytest.fixture
def sample_bids_asks():
    bids = [(0.48, 1000), (0.47, 800), (0.46, 600), (0.45, 400), (0.44, 200)]
    asks = [(0.52, 1200), (0.53, 900), (0.54, 700), (0.55, 500), (0.56, 300)]
    return bids, asks


@pytest.fixture
def balanced_book():
    bids = [(0.49, 500), (0.48, 400), (0.47, 300)]
    asks = [(0.51, 500), (0.52, 400), (0.53, 300)]
    return bids, asks


class TestOrderBookFeatures:
    def test_returns_named_dataclass(self, sample_bids_asks):
        bids, asks = sample_bids_asks
        features = compute_order_book_features(bids, asks)
        assert hasattr(features, "order_book_imbalance")
        assert hasattr(features, "spread_bps")
        assert hasattr(features, "microprice")

    def test_obi_range(self, sample_bids_asks):
        bids, asks = sample_bids_asks
        features = compute_order_book_features(bids, asks)
        assert -1.0 <= features.order_book_imbalance <= 1.0

    def test_balanced_book_obi_near_zero(self, balanced_book):
        bids, asks = balanced_book
        features = compute_order_book_features(bids, asks)
        assert abs(features.order_book_imbalance) < 0.05

    def test_bid_heavy_positive_obi(self):
        # 5x more bid volume than ask
        bids = [(0.49, 5000), (0.48, 4000)]
        asks = [(0.51, 1000), (0.52, 900)]
        features = compute_order_book_features(bids, asks)
        assert features.order_book_imbalance > 0.5

    def test_ask_heavy_negative_obi(self):
        bids = [(0.49, 1000), (0.48, 900)]
        asks = [(0.51, 5000), (0.52, 4000)]
        features = compute_order_book_features(bids, asks)
        assert features.order_book_imbalance < -0.5

    def test_empty_book_handled(self):
        features = compute_order_book_features([], [])
        assert features.order_book_imbalance == 0.0

    def test_spread_positive(self, sample_bids_asks):
        bids, asks = sample_bids_asks
        features = compute_order_book_features(bids, asks)
        assert features.spread_bps > 0

    def test_cliff_detection(self):
        # Sharp drop at level 2
        bids = [(0.49, 5000), (0.48, 100), (0.47, 50)]  # Cliff!
        asks = [(0.51, 3000), (0.52, 2900), (0.53, 2800)]
        features = compute_order_book_features(bids, asks, cliff_threshold=0.5)
        assert features.liquidity_cliff_bid is True


class TestParseOrderBookLevels:
    def test_parses_list_of_lists(self):
        raw_bids = [[0.48, 1000], [0.47, 900]]
        raw_asks = [[0.52, 1100], [0.53, 800]]
        bids, asks = parse_order_book_levels(raw_bids, raw_asks)
        assert len(bids) == 2
        assert bids[0][0] > bids[1][0]  # Descending

    def test_parses_json_string(self):
        import json
        raw_bids = json.dumps([[0.48, 500], [0.47, 400]])
        raw_asks = json.dumps([[0.52, 600]])
        bids, asks = parse_order_book_levels(raw_bids, raw_asks)
        assert len(bids) == 2
        assert len(asks) == 1


class TestVPIN:
    def test_returns_series(self):
        rng = np.random.default_rng(5)
        n = 500
        trades = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="30s"),
            "price": 0.5 + np.cumsum(rng.normal(0, 0.002, n)),
            "size": rng.exponential(1000, n),
            "aggressor_side": rng.choice(["BUY", "SELL"], n),
        })
        vpin = compute_vpin(trades)
        assert isinstance(vpin, pd.Series)

    def test_vpin_between_0_and_1(self):
        rng = np.random.default_rng(6)
        n = 300
        trades = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "price": rng.uniform(0.3, 0.7, n),
            "size": rng.uniform(100, 5000, n),
            "aggressor_side": rng.choice(["BUY", "SELL"], n),
        })
        vpin = compute_vpin(trades)
        if not vpin.empty:
            assert (vpin >= 0).all()
            assert (vpin <= 1).all()

    def test_empty_trades_returns_empty(self):
        vpin = compute_vpin(pd.DataFrame())
        assert vpin.empty

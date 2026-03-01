"""Tests for behavioral bias module."""

import numpy as np
import pandas as pd
import pytest

from modules.behavioral_bias.overreaction import (
    AnchoringBiasDetector,
    FavoriteLongshotBias,
    OverreactionDetector,
)


@pytest.fixture
def synthetic_price_series():
    """Price series with known overreaction spikes."""
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=500, freq="5min")
    prices = [0.5]
    for _ in range(499):
        noise = rng.normal(0, 0.005)
        prices.append(float(np.clip(prices[-1] + noise, 0.01, 0.99)))
    # Inject a spike
    prices[100] = min(prices[99] + 0.12, 0.98)  # +12% spike
    return pd.Series(prices, index=idx)


class TestOverreactionDetector:
    def test_detect_spikes_returns_dataframe(self, synthetic_price_series):
        detector = OverreactionDetector()
        spikes = detector.detect_spikes(synthetic_price_series, threshold_pct=5.0, window_min=30)
        assert isinstance(spikes, pd.DataFrame)

    def test_detects_injected_spike(self, synthetic_price_series):
        detector = OverreactionDetector()
        spikes = detector.detect_spikes(synthetic_price_series, threshold_pct=5.0, window_min=30)
        assert len(spikes) >= 1

    def test_spike_direction_classification(self, synthetic_price_series):
        detector = OverreactionDetector()
        spikes = detector.detect_spikes(synthetic_price_series, threshold_pct=5.0, window_min=30)
        if not spikes.empty:
            assert set(spikes["direction"]).issubset({"UP", "DOWN"})

    def test_backtest_returns_result(self, synthetic_price_series):
        detector = OverreactionDetector()
        result = detector.backtest_fade_strategy(
            synthetic_price_series, threshold_pct=5.0, window_min=30, horizon_min=60
        )
        assert hasattr(result, "n_signals")
        assert hasattr(result, "sharpe")
        assert isinstance(result.win_rate, float)

    def test_empty_series_handled(self):
        detector = OverreactionDetector()
        empty = pd.Series(dtype=float)
        result = detector.detect_spikes(empty)
        assert result.empty


class TestFavoriteLongshotBias:
    def test_analyze_returns_dataframe(self):
        rng = np.random.default_rng(1)
        n = 300
        prices = rng.uniform(0.05, 0.95, n)
        outcomes = (rng.random(n) < prices).astype(float)
        flb = FavoriteLongshotBias()
        result = flb.analyze(pd.Series(prices), pd.Series(outcomes))
        assert isinstance(result, pd.DataFrame)
        assert "edge_pct" in result.columns

    def test_bias_score_is_float(self):
        rng = np.random.default_rng(2)
        n = 500
        prices = rng.uniform(0.05, 0.95, n)
        outcomes = (rng.random(n) < prices * 0.8).astype(float)
        flb = FavoriteLongshotBias()
        analysis = flb.analyze(pd.Series(prices), pd.Series(outcomes))
        score = flb.compute_bias_score(analysis)
        assert isinstance(score, float)


class TestAnchoringBiasDetector:
    def test_clustering_returns_dataframe(self):
        rng = np.random.default_rng(3)
        prices = pd.concat([
            pd.Series(rng.uniform(0.01, 0.99, 400)),
            pd.Series(rng.normal(0.5, 0.005, 100)),  # Cluster at 0.5
        ])
        detector = AnchoringBiasDetector(band_width=0.01)
        result = detector.detect_clustering(prices)
        assert isinstance(result, pd.DataFrame)
        assert "excess_density" in result.columns

    def test_detects_anchor_at_0_5(self):
        rng = np.random.default_rng(4)
        prices = pd.concat([
            pd.Series(rng.uniform(0.01, 0.99, 200)),
            pd.Series(np.full(300, 0.50) + rng.normal(0, 0.003, 300)),
        ])
        prices = prices.clip(0.01, 0.99)
        detector = AnchoringBiasDetector(band_width=0.01)
        result = detector.detect_clustering(prices)
        anchor_row = result[result["round_number"] == 0.50]
        assert not anchor_row.empty
        assert float(anchor_row["excess_density"].values[0]) > 0

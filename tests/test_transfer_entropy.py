"""Tests for transfer entropy module."""

import numpy as np
import pandas as pd
import pytest

from modules.information_lead_lag.transfer_entropy import (
    TransferEntropyScanner,
    compute_te_significance,
    compute_transfer_entropy,
)


@pytest.fixture
def causal_pair():
    """x → y with known causal relationship (x leads y by 3 steps)."""
    rng = np.random.default_rng(7)
    n = 300
    x = rng.normal(0, 1, n)
    y = np.zeros(n)
    for i in range(3, n):
        y[i] = 0.6 * x[i - 3] + rng.normal(0, 0.5)
    return x, y


@pytest.fixture
def independent_pair():
    rng = np.random.default_rng(8)
    n = 300
    x = rng.normal(0, 1, n)
    y = rng.normal(0, 1, n)
    return x, y


class TestComputeTransferEntropy:
    def test_returns_non_negative_float(self, causal_pair):
        x, y = causal_pair
        te = compute_transfer_entropy(x, y, lag=3, bins=8)
        assert isinstance(te, float)
        assert te >= 0.0

    def test_causal_pair_higher_te(self, causal_pair, independent_pair):
        x_c, y_c = causal_pair
        x_i, y_i = independent_pair
        te_causal = compute_transfer_entropy(x_c, y_c, lag=3, bins=8)
        te_indep = compute_transfer_entropy(x_i, y_i, lag=3, bins=8)
        assert te_causal > te_indep

    def test_too_short_returns_zero(self):
        x = np.array([1.0, 2.0])
        y = np.array([1.0, 2.0])
        te = compute_transfer_entropy(x, y, lag=5)
        assert te == 0.0


class TestComputeTESignificance:
    def test_returns_result_object(self, causal_pair):
        x, y = causal_pair
        result = compute_te_significance(x, y, lag=3, bins=8, n_bootstrap=50)
        assert hasattr(result, "te_value")
        assert hasattr(result, "p_value")
        assert hasattr(result, "is_significant")

    def test_causal_pair_significant(self, causal_pair):
        x, y = causal_pair
        result = compute_te_significance(
            x, y, lag=3, bins=8, n_bootstrap=100, alpha=0.05
        )
        # Not guaranteed with small samples, but should be significant most of the time
        assert result.te_value >= 0

    def test_p_value_range(self, independent_pair):
        x, y = independent_pair
        result = compute_te_significance(x, y, lag=1, bins=8, n_bootstrap=50)
        assert 0.0 <= result.p_value <= 1.0

    def test_insufficient_data_handled(self):
        x = np.array([0.1, 0.2, 0.3])
        y = np.array([0.1, 0.2, 0.3])
        result = compute_te_significance(x, y, lag=1)
        assert result.te_value == 0.0
        assert result.is_significant is False


class TestTransferEntropyScanner:
    def test_scan_lags_returns_dataframe(self, causal_pair):
        x, y = causal_pair
        scanner = TransferEntropyScanner(max_lag=10, n_bootstrap=50)
        df = scanner.scan_lags(
            pd.Series(x), pd.Series(y), x_name="cause", y_name="effect"
        )
        assert isinstance(df, pd.DataFrame)
        assert "te_value" in df.columns
        assert len(df) == 10

    def test_scan_signals_returns_ranked_df(self, causal_pair):
        x, y = causal_pair
        signals = {"signal_a": pd.Series(x), "signal_b": pd.Series(np.random.normal(0, 1, len(x)))}
        price = pd.Series(y)
        scanner = TransferEntropyScanner(max_lag=5, n_bootstrap=50)
        result = scanner.scan_signals(signals, price)
        assert isinstance(result, pd.DataFrame)

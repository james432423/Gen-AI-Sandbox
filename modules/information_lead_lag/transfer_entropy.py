"""
Transfer Entropy Module.

Transfer entropy is a non-parametric, model-free measure of directed information flow.
Unlike Granger causality, it captures non-linear dependencies.

TE(X→Y) = H(Y_future | Y_past) - H(Y_future | Y_past, X_past)

High TE(X→Y) means knowing past X reduces uncertainty about future Y
beyond what past Y alone tells us.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from polyquant.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class TransferEntropyResult:
    """Result of a transfer entropy calculation."""
    x_name: str
    y_name: str
    lag: int
    te_value: float               # TE(X→Y) in nats
    te_normalized: float          # Normalized by H(Y_future)
    te_null_mean: float           # Bootstrap null mean
    te_null_std: float            # Bootstrap null std
    z_score: float                # (TE - null_mean) / null_std
    p_value: float
    is_significant: bool          # p < alpha
    n_bins: int
    n_observations: int


def _entropy(x: np.ndarray, bins: int) -> float:
    """Shannon entropy H(X) in nats."""
    counts, _ = np.histogram(x, bins=bins)
    probs = counts[counts > 0] / len(x)
    return -np.sum(probs * np.log(probs))


def _joint_entropy(x: np.ndarray, y: np.ndarray, bins: int) -> float:
    """Joint entropy H(X,Y) in nats."""
    counts, _, _ = np.histogram2d(x, y, bins=bins)
    probs = counts[counts > 0] / len(x)
    return -np.sum(probs * np.log(probs))


def _conditional_entropy(x: np.ndarray, y: np.ndarray, bins: int) -> float:
    """Conditional entropy H(X|Y) = H(X,Y) - H(Y)."""
    return _joint_entropy(x, y, bins) - _entropy(y, bins)


def compute_transfer_entropy(
    x: np.ndarray,
    y: np.ndarray,
    lag: int = 1,
    bins: int = 10,
) -> float:
    """
    Compute TE(X→Y) at specified lag.

    TE(X→Y) = H(Y_t | Y_{t-1}) - H(Y_t | Y_{t-1}, X_{t-lag})

    Parameters
    ----------
    x : array
        Source variable (potential cause)
    y : array
        Target variable (effect)
    lag : int
        Time lag (X leads Y by `lag` steps)
    bins : int
        Number of histogram bins for density estimation
    """
    # Build lagged arrays
    n = len(y)
    if n < lag + 2:
        return 0.0

    y_t = y[lag:]          # Y at time t
    y_t1 = y[:-lag]        # Y at t-lag (Y's own past)
    x_lag = x[:-lag]       # X at t-lag (X's past)

    # Align lengths
    min_len = min(len(y_t), len(y_t1), len(x_lag))
    y_t = y_t[:min_len]
    y_t1 = y_t1[:min_len]
    x_lag = x_lag[:min_len]

    # Adaptive bins based on sample size
    effective_bins = min(bins, int(np.sqrt(min_len / 5)))
    if effective_bins < 3:
        return 0.0

    # TE = H(Y_t | Y_{t-1}) - H(Y_t | Y_{t-1}, X_{t-lag})
    h_yt_given_yt1 = _conditional_entropy(y_t, y_t1, effective_bins)
    # Three-variable conditional entropy
    h_yt_given_yt1_xlag = _three_var_conditional_entropy(
        y_t, y_t1, x_lag, effective_bins
    )
    te = max(0.0, h_yt_given_yt1 - h_yt_given_yt1_xlag)
    return te


def _three_var_conditional_entropy(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, bins: int
) -> float:
    """H(A | B, C) = H(A, B, C) - H(B, C)."""
    counts_abc, _ = np.histogramdd([a, b, c], bins=bins)
    counts_bc, _ = np.histogramdd([b, c], bins=bins)
    n = len(a)

    probs_abc = counts_abc[counts_abc > 0] / n
    probs_bc = counts_bc[counts_bc > 0] / n

    h_abc = -np.sum(probs_abc * np.log(probs_abc))
    h_bc = -np.sum(probs_bc * np.log(probs_bc))
    return h_abc - h_bc


def compute_te_significance(
    x: np.ndarray,
    y: np.ndarray,
    lag: int = 1,
    bins: int = 10,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    x_name: str = "X",
    y_name: str = "Y",
) -> TransferEntropyResult:
    """
    Compute TE with bootstrap significance testing.

    Null distribution: shuffle x to destroy temporal structure
    while preserving marginal distribution.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    # Remove NaN
    valid = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]

    if len(x_arr) < 50:
        return TransferEntropyResult(
            x_name=x_name, y_name=y_name, lag=lag, te_value=0.0,
            te_normalized=0.0, te_null_mean=0.0, te_null_std=0.0,
            z_score=0.0, p_value=1.0, is_significant=False,
            n_bins=bins, n_observations=len(x_arr)
        )

    # Normalize to [0, 1]
    x_norm = _normalize(x_arr)
    y_norm = _normalize(y_arr)

    te_observed = compute_transfer_entropy(x_norm, y_norm, lag=lag, bins=bins)

    # Bootstrap null distribution (shuffle x)
    rng = np.random.default_rng(42)
    null_te = []
    for _ in range(n_bootstrap):
        x_shuffled = rng.permutation(x_norm)
        null_te.append(compute_transfer_entropy(x_shuffled, y_norm, lag=lag, bins=bins))

    null_mean = np.mean(null_te)
    null_std = np.std(null_te) + 1e-10
    z_score = (te_observed - null_mean) / null_std
    p_value = 1 - stats.norm.cdf(z_score)  # One-tailed: TE > null

    # Normalize TE by H(Y_future) for interpretability
    h_y = _entropy(y_norm[lag:], bins) if len(y_norm) > lag else 1.0
    te_normalized = te_observed / h_y if h_y > 0 else 0.0

    return TransferEntropyResult(
        x_name=x_name,
        y_name=y_name,
        lag=lag,
        te_value=te_observed,
        te_normalized=te_normalized,
        te_null_mean=null_mean,
        te_null_std=null_std,
        z_score=z_score,
        p_value=p_value,
        is_significant=p_value < alpha,
        n_bins=bins,
        n_observations=len(x_arr),
    )


def _normalize(x: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]."""
    xmin, xmax = x.min(), x.max()
    if xmax - xmin < 1e-10:
        return np.zeros_like(x)
    return (x - xmin) / (xmax - xmin)


class TransferEntropyScanner:
    """
    Scans multiple external signals for information flow into a target price series.

    Finds:
      - Which signals have highest TE into price
      - At what lags the information flow is strongest
      - Non-linear dependencies missed by Granger
    """

    def __init__(
        self,
        max_lag: int = 24,
        bins: int = 10,
        alpha: float = 0.05,
        n_bootstrap: int = 200,
    ):
        self.max_lag = max_lag
        self.bins = bins
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap

    def scan_lags(
        self,
        x: pd.Series,
        y: pd.Series,
        x_name: str = "signal",
        y_name: str = "price",
    ) -> pd.DataFrame:
        """Compute TE at each lag and return a decay curve."""
        x_arr = x.dropna().values
        y_arr = y.dropna().values

        # Align
        n = min(len(x_arr), len(y_arr))
        x_arr = x_arr[-n:]
        y_arr = y_arr[-n:]

        records = []
        for lag in range(1, self.max_lag + 1):
            result = compute_te_significance(
                x_arr, y_arr,
                lag=lag, bins=self.bins,
                n_bootstrap=min(self.n_bootstrap, 100),  # Faster per lag
                alpha=self.alpha,
                x_name=x_name, y_name=y_name,
            )
            records.append({
                "lag": lag,
                "te_value": result.te_value,
                "te_normalized": result.te_normalized,
                "z_score": result.z_score,
                "p_value": result.p_value,
                "is_significant": result.is_significant,
            })

        df = pd.DataFrame(records).set_index("lag")
        return df

    def scan_signals(
        self,
        signals: dict[str, pd.Series],
        price: pd.Series,
        optimal_lag_per_signal: Optional[dict[str, int]] = None,
    ) -> pd.DataFrame:
        """
        Compute TE for each signal at its optimal lag.

        Returns a ranked summary DataFrame.
        """
        results = []
        for name, signal in signals.items():
            lag = (optimal_lag_per_signal or {}).get(name, 1)
            aligned = pd.DataFrame({"x": signal, "y": price}).dropna()
            if len(aligned) < 50:
                continue
            result = compute_te_significance(
                aligned["x"].values, aligned["y"].values,
                lag=lag, bins=self.bins,
                n_bootstrap=self.n_bootstrap,
                alpha=self.alpha,
                x_name=name, y_name="price",
            )
            results.append({
                "signal": name,
                "lag": lag,
                "te_value": result.te_value,
                "te_normalized": result.te_normalized,
                "z_score": result.z_score,
                "p_value": result.p_value,
                "is_significant": result.is_significant,
                "n_obs": result.n_observations,
            })
            logger.info(
                f"TE [{name} → price] lag={lag}: "
                f"TE={result.te_value:.4f} z={result.z_score:.2f} "
                f"p={result.p_value:.3f} {'✓' if result.is_significant else '✗'}"
            )

        df = pd.DataFrame(results)
        if not df.empty:
            df = df.sort_values("te_normalized", ascending=False)
        return df

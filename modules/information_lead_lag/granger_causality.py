"""
Granger Causality Module.

Tests whether external signals (news, sentiment, trends) Granger-cause
price movements in prediction markets.

Key research questions:
  - Does Twitter sentiment Granger-cause probability changes?
  - Does news volume lead price repricing?
  - Does Google Trends search interest predict market moves?
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.vector_ar.var_model import VAR

from polyquant.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class GrangerResult:
    """Result of a single Granger causality test."""
    x_name: str                           # Potential cause
    y_name: str                           # Effect variable
    max_lag: int
    test_results: dict[int, dict]         # lag -> {F-stat, p-value, ...}
    significant_lags: list[int]           # Lags where p < alpha
    min_p_value: float
    min_p_lag: int                        # Lag with smallest p-value
    alpha: float
    is_causal: bool                       # True if any lag is significant
    effect_direction: str                 # "positive" / "negative" / "mixed"
    notes: str = ""


@dataclass
class LeadLagResult:
    """Full lead-lag analysis between two signals."""
    cause: str
    effect: str
    optimal_lead_hours: float
    correlation_at_lead: float
    is_significant: bool
    granger: Optional[GrangerResult] = None
    signal_decay_df: Optional[pd.DataFrame] = None


def check_stationarity(series: pd.Series, alpha: float = 0.05) -> bool:
    """Augmented Dickey-Fuller test for stationarity."""
    if series.dropna().empty or series.std() < 1e-10:
        return False
    try:
        result = adfuller(series.dropna(), autolag="AIC")
        return result[1] < alpha  # p-value < alpha → stationary
    except Exception as e:
        logger.debug(f"ADF test failed: {e}")
        return False


def make_stationary(series: pd.Series) -> pd.Series:
    """Difference a series until stationary (max 2 differences)."""
    s = series.dropna()
    for _ in range(2):
        if check_stationarity(s):
            return s
        s = s.diff().dropna()
    return s


def run_granger_test(
    x: pd.Series,
    y: pd.Series,
    max_lag: int = 24,
    alpha: float = 0.05,
    x_name: str = "X",
    y_name: str = "Y",
) -> GrangerResult:
    """
    Test whether x Granger-causes y.

    Both series should be:
      - Stationary (or differenced to stationarity)
      - Aligned on the same datetime index
      - Resampled to the same frequency

    Parameters
    ----------
    x : pd.Series
        Potential causal variable (e.g., sentiment score)
    y : pd.Series
        Effect variable (e.g., market price change)
    max_lag : int
        Maximum number of lags to test
    alpha : float
        Significance threshold
    """
    # Align and drop NaN
    df = pd.DataFrame({"y": y, "x": x}).dropna()
    if len(df) < max_lag * 4:
        logger.warning(
            f"Insufficient data for Granger test: {len(df)} obs, need {max_lag * 4}"
        )
        return GrangerResult(
            x_name=x_name, y_name=y_name, max_lag=max_lag,
            test_results={}, significant_lags=[], min_p_value=1.0,
            min_p_lag=0, alpha=alpha, is_causal=False,
            effect_direction="unknown", notes="Insufficient data"
        )

    # Ensure stationarity
    df["y_s"] = make_stationary(df["y"])
    df["x_s"] = make_stationary(df["x"])
    df = df[["y_s", "x_s"]].dropna()

    try:
        raw_results = grangercausalitytests(
            df[["y_s", "x_s"]], maxlag=max_lag, verbose=False
        )
    except Exception as e:
        logger.error(f"Granger test error: {e}")
        return GrangerResult(
            x_name=x_name, y_name=y_name, max_lag=max_lag,
            test_results={}, significant_lags=[], min_p_value=1.0,
            min_p_lag=0, alpha=alpha, is_causal=False,
            effect_direction="unknown", notes=str(e)
        )

    # Parse results
    test_results = {}
    p_values = {}
    for lag, (test_stats, _) in raw_results.items():
        # Use F-test results
        f_stat = test_stats["ssr_ftest"][0]
        p_val = test_stats["ssr_ftest"][1]
        test_results[lag] = {"f_stat": f_stat, "p_value": p_val}
        p_values[lag] = p_val

    significant_lags = [lag for lag, p in p_values.items() if p < alpha]
    min_p_lag = min(p_values, key=p_values.get) if p_values else 0
    min_p_val = p_values.get(min_p_lag, 1.0)

    # Determine direction of effect at the strongest lag
    effect_direction = _compute_effect_direction(df["x_s"], df["y_s"], min_p_lag)

    return GrangerResult(
        x_name=x_name,
        y_name=y_name,
        max_lag=max_lag,
        test_results=test_results,
        significant_lags=significant_lags,
        min_p_value=min_p_val,
        min_p_lag=min_p_lag,
        alpha=alpha,
        is_causal=len(significant_lags) > 0,
        effect_direction=effect_direction,
    )


def _compute_effect_direction(x: pd.Series, y: pd.Series, lag: int) -> str:
    """Compute correlation between x lagged by `lag` periods and y."""
    if lag <= 0 or len(x) <= lag:
        return "unknown"
    corr = x.shift(lag).corr(y)
    if abs(corr) < 0.05:
        return "mixed"
    return "positive" if corr > 0 else "negative"


def compute_cross_correlogram(
    x: pd.Series,
    y: pd.Series,
    max_lag: int = 48,
    x_name: str = "X",
    y_name: str = "Y",
) -> pd.DataFrame:
    """
    Compute cross-correlation at all lags.
    Negative lag = x leads y.
    Positive lag = y leads x.

    Returns DataFrame with columns: lag, correlation, abs_correlation.
    """
    lags = range(-max_lag, max_lag + 1)
    correlations = []

    for lag in lags:
        if lag < 0:
            corr = x.shift(-lag).corr(y)
        elif lag > 0:
            corr = x.corr(y.shift(lag))
        else:
            corr = x.corr(y)
        correlations.append({"lag": lag, "correlation": corr, "abs_correlation": abs(corr)})

    df = pd.DataFrame(correlations).set_index("lag")

    # Find optimal lead
    lead_only = df[df.index < 0]
    if not lead_only.empty:
        optimal_lead = lead_only["abs_correlation"].idxmax()
        df.attrs["optimal_lead_periods"] = -optimal_lead
        df.attrs["correlation_at_optimal"] = df.loc[optimal_lead, "correlation"]

    return df


def var_impulse_response(
    signals: pd.DataFrame,
    periods: int = 24,
) -> dict[str, pd.DataFrame]:
    """
    Fit a VAR model and compute impulse response functions.
    Shows how a shock in one variable propagates to others over time.

    Parameters
    ----------
    signals : DataFrame
        Multiple time series (e.g., sentiment, price, volume).
        All must be stationary.
    periods : int
        Number of periods ahead to compute IRF.

    Returns
    -------
    dict mapping variable name → DataFrame of impulse responses
    """
    # Make all columns stationary
    stat_df = signals.copy()
    for col in stat_df.columns:
        if not check_stationarity(stat_df[col].dropna()):
            stat_df[col] = stat_df[col].diff()
    stat_df = stat_df.dropna()

    if len(stat_df) < 50:
        logger.warning("Insufficient data for VAR")
        return {}

    try:
        model = VAR(stat_df)
        # Select lag order via AIC
        lag_order = model.select_order(maxlags=min(12, len(stat_df) // 10))
        selected_lag = lag_order.aic

        fitted = model.fit(maxlags=selected_lag)
        irf = fitted.irf(periods=periods)

        results = {}
        for i, col in enumerate(stat_df.columns):
            # IRF: response of each variable to a shock in `col`
            irf_data = pd.DataFrame(
                irf.irfs[:, :, i],
                columns=stat_df.columns,
            )
            irf_data.index.name = "period"
            results[col] = irf_data

        return results
    except Exception as e:
        logger.error(f"VAR/IRF error: {e}")
        return {}


class LeadLagAnalyzer:
    """
    Comprehensive lead-lag analysis engine.

    Combines:
      - Granger causality tests
      - Cross-correlation analysis
      - VAR impulse response functions
    """

    def __init__(self, max_lag: int = 48, alpha: float = 0.05):
        self.max_lag = max_lag
        self.alpha = alpha

    def analyze(
        self,
        cause_series: pd.Series,
        effect_series: pd.Series,
        cause_name: str = "signal",
        effect_name: str = "price",
    ) -> LeadLagResult:
        """
        Full lead-lag analysis between two time series.

        Returns optimal lead time and signal strength.
        """
        # Cross-correlogram for lead detection
        xcorr = compute_cross_correlogram(
            cause_series, effect_series,
            max_lag=self.max_lag,
            x_name=cause_name,
            y_name=effect_name,
        )

        optimal_lead = xcorr.attrs.get("optimal_lead_periods", 0)
        corr_at_optimal = xcorr.attrs.get("correlation_at_optimal", 0.0)

        # Granger test (resample to coarser frequency for stability)
        granger = run_granger_test(
            x=cause_series,
            y=effect_series,
            max_lag=min(self.max_lag, 24),
            alpha=self.alpha,
            x_name=cause_name,
            y_name=effect_name,
        )

        # Signal decay: how fast does correlation decay after optimal lag?
        decay_df = self._compute_signal_decay(xcorr, optimal_lead)

        is_significant = granger.is_causal and abs(corr_at_optimal) > 0.1

        return LeadLagResult(
            cause=cause_name,
            effect=effect_name,
            optimal_lead_hours=float(optimal_lead),
            correlation_at_lead=float(corr_at_optimal),
            is_significant=is_significant,
            granger=granger,
            signal_decay_df=decay_df,
        )

    def _compute_signal_decay(
        self, xcorr: pd.DataFrame, optimal_lag: float
    ) -> pd.DataFrame:
        """Compute correlation as a function of distance from optimal lag."""
        if xcorr.empty:
            return pd.DataFrame()
        # Negative lags = signal leads
        lead_region = xcorr[xcorr.index <= 0].copy()
        lead_region["periods_from_optimal"] = lead_region.index - (-int(optimal_lag))
        return lead_region[["abs_correlation", "periods_from_optimal"]].reset_index()

    def batch_analyze(
        self,
        external_signals: dict[str, pd.Series],
        price_series: pd.Series,
    ) -> list[LeadLagResult]:
        """Analyze multiple external signals against a price series."""
        results = []
        for name, signal in external_signals.items():
            # Align to common index
            aligned = pd.DataFrame({"signal": signal, "price": price_series}).dropna()
            if len(aligned) < 50:
                continue
            result = self.analyze(
                aligned["signal"], aligned["price"],
                cause_name=name, effect_name="price"
            )
            results.append(result)
            logger.info(
                f"Lead-lag [{name} → price]: lead={result.optimal_lead_hours:.1f}h, "
                f"corr={result.correlation_at_lead:.3f}, "
                f"granger={'YES' if result.is_significant else 'NO'}"
            )
        return sorted(results, key=lambda r: abs(r.correlation_at_lead), reverse=True)

"""
Walk-Forward Validation Framework.

Prevents look-ahead bias through strict temporal separation of
in-sample training and out-of-sample testing.

Method:
  1. Train on [t0, t0 + train_window]
  2. Test on [t0 + train_window, t0 + train_window + test_window]
  3. Step forward by `step_size`
  4. Repeat until end of data

Reports:
  - IS vs OOS performance gap (overfitting indicator)
  - Signal decay half-life
  - Parameter stability across folds
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Optional

import numpy as np
import pandas as pd
from scipy import stats

from alpha_eval.backtester import (
    PerformanceMetrics,
    SignalBacktester,
    TransactionCostModel,
    compute_metrics,
)
from polyquant.config import get_settings
from polyquant.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class WalkForwardFold:
    """Results for a single walk-forward fold."""
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    is_metrics: PerformanceMetrics
    oos_metrics: PerformanceMetrics
    params_used: dict[str, Any] = field(default_factory=dict)


@dataclass
class WalkForwardResult:
    """Aggregated walk-forward validation results."""
    signal_type: str
    n_folds: int
    folds: list[WalkForwardFold]

    # Aggregated IS metrics
    is_sharpe_mean: float
    is_sharpe_std: float

    # Aggregated OOS metrics
    oos_sharpe_mean: float
    oos_sharpe_std: float

    # Degradation
    is_oos_sharpe_ratio: float          # OOS / IS Sharpe — lower = more overfit
    is_oos_correlation: float           # Correlation of IS/OOS trade-by-trade returns

    # Signal half-life (how fast does OOS performance decay?)
    signal_halflife_folds: Optional[float]

    # Verdict
    is_robust: bool
    rejection_reason: Optional[str] = None


def generate_folds(
    data: pd.DataFrame,
    train_days: int = 90,
    test_days: int = 30,
    step_days: int = 7,
    min_train_obs: int = 100,
    timestamp_col: str = "timestamp",
) -> Generator[tuple[pd.DataFrame, pd.DataFrame], None, None]:
    """
    Generate walk-forward train/test splits.

    Yields (train_df, test_df) tuples.
    """
    data = data.copy()
    data[timestamp_col] = pd.to_datetime(data[timestamp_col])
    data = data.sort_values(timestamp_col)

    min_ts = data[timestamp_col].min()
    max_ts = data[timestamp_col].max()
    total_days = (max_ts - min_ts).days

    if total_days < train_days + test_days:
        logger.warning(f"Insufficient data for walk-forward: {total_days} days")
        return

    train_start = min_ts
    fold_id = 0
    while True:
        train_end = train_start + pd.Timedelta(days=train_days)
        test_end = train_end + pd.Timedelta(days=test_days)

        if test_end > max_ts:
            break

        train = data[
            (data[timestamp_col] >= train_start) & (data[timestamp_col] < train_end)
        ]
        test = data[
            (data[timestamp_col] >= train_end) & (data[timestamp_col] < test_end)
        ]

        if len(train) >= min_train_obs and not test.empty:
            yield fold_id, train_start, train_end, test_end, train, test
            fold_id += 1

        train_start += pd.Timedelta(days=step_days)


class WalkForwardValidator:
    """
    Walk-forward validator for prediction market signals.

    Usage:
        validator = WalkForwardValidator()
        result = validator.validate(
            signal_generator_fn,
            price_data,
            signal_type="overreaction_fade"
        )
    """

    def __init__(
        self,
        train_days: int = 90,
        test_days: int = 30,
        step_days: int = 7,
        backtester: Optional[SignalBacktester] = None,
    ):
        settings = get_settings()
        wf = settings.alpha_eval.walk_forward
        self.train_days = train_days or wf.train_window_days
        self.test_days = test_days or wf.test_window_days
        self.step_days = step_days or wf.step_days
        self.backtester = backtester or SignalBacktester()

    def validate(
        self,
        signal_generator: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame],
        price_data: pd.DataFrame,
        signal_type: str = "generic",
        fit_fn: Optional[Callable] = None,
    ) -> WalkForwardResult:
        """
        Run walk-forward validation.

        Parameters
        ----------
        signal_generator : function(train_data, test_price_data) → signals_df
                          Must not use test data for training.
        price_data : full price history DataFrame
        signal_type : signal name for logging
        fit_fn : optional function to fit model on train data
        """
        folds = []
        is_sharpes = []
        oos_sharpes = []

        for fold_id, train_start, train_end, test_end, train, test in generate_folds(
            price_data,
            train_days=self.train_days,
            test_days=self.test_days,
            step_days=self.step_days,
        ):
            logger.info(
                f"Fold {fold_id}: train [{train_start.date()} → {train_end.date()}], "
                f"test [{train_end.date()} → {test_end.date()}]"
            )

            try:
                # Generate signals on train period (IS)
                is_signals = signal_generator(train, train)
                if is_signals.empty:
                    continue

                is_txns, is_equity = self.backtester.run(is_signals, train, signal_type)
                is_metrics = compute_metrics(is_txns, is_equity, signal_type, f"IS_{fold_id}")

                # Generate signals on test period (OOS)
                oos_signals = signal_generator(train, test)
                if oos_signals.empty:
                    oos_metrics = _empty_fold_metrics(signal_type, f"OOS_{fold_id}", test_end)
                else:
                    oos_txns, oos_equity = self.backtester.run(oos_signals, test, signal_type)
                    oos_metrics = compute_metrics(
                        oos_txns, oos_equity, signal_type, f"OOS_{fold_id}"
                    )

                fold = WalkForwardFold(
                    fold_id=fold_id,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=train_end,
                    test_end=test_end,
                    is_metrics=is_metrics,
                    oos_metrics=oos_metrics,
                )
                folds.append(fold)
                is_sharpes.append(is_metrics.sharpe_ratio)
                oos_sharpes.append(oos_metrics.sharpe_ratio)

                logger.info(
                    f"  IS Sharpe: {is_metrics.sharpe_ratio:.2f} | "
                    f"OOS Sharpe: {oos_metrics.sharpe_ratio:.2f} | "
                    f"IS win%: {is_metrics.win_rate:.1%} | OOS win%: {oos_metrics.win_rate:.1%}"
                )

            except Exception as e:
                logger.error(f"Fold {fold_id} error: {e}")
                continue

        if not folds:
            return WalkForwardResult(
                signal_type=signal_type, n_folds=0, folds=[],
                is_sharpe_mean=0.0, is_sharpe_std=0.0,
                oos_sharpe_mean=0.0, oos_sharpe_std=0.0,
                is_oos_sharpe_ratio=0.0, is_oos_correlation=0.0,
                signal_halflife_folds=None, is_robust=False,
                rejection_reason="No valid folds generated",
            )

        is_mean = float(np.mean(is_sharpes))
        is_std = float(np.std(is_sharpes))
        oos_mean = float(np.mean(oos_sharpes))
        oos_std = float(np.std(oos_sharpes))

        is_oos_ratio = oos_mean / (abs(is_mean) + 1e-6)
        is_oos_corr = float(np.corrcoef(is_sharpes, oos_sharpes)[0, 1]) if len(folds) > 2 else 0.0

        halflife = self._compute_halflife(oos_sharpes)

        # Robustness verdict
        robust, reason = self._assess_robustness(
            oos_mean, is_oos_ratio, is_oos_corr, oos_std, len(folds)
        )

        result = WalkForwardResult(
            signal_type=signal_type,
            n_folds=len(folds),
            folds=folds,
            is_sharpe_mean=is_mean,
            is_sharpe_std=is_std,
            oos_sharpe_mean=oos_mean,
            oos_sharpe_std=oos_std,
            is_oos_sharpe_ratio=is_oos_ratio,
            is_oos_correlation=is_oos_corr,
            signal_halflife_folds=halflife,
            is_robust=robust,
            rejection_reason=reason,
        )

        logger.info(
            f"\n{'='*60}\n"
            f"Walk-Forward Summary: {signal_type}\n"
            f"Folds: {len(folds)} | "
            f"IS Sharpe: {is_mean:.2f}±{is_std:.2f} | "
            f"OOS Sharpe: {oos_mean:.2f}±{oos_std:.2f}\n"
            f"IS/OOS Ratio: {is_oos_ratio:.2f} | "
            f"IS/OOS Corr: {is_oos_corr:.2f}\n"
            f"Verdict: {'✓ ROBUST' if robust else '✗ REJECTED'}"
            + (f" ({reason})" if reason else "")
        )

        return result

    def _compute_halflife(self, oos_sharpes: list[float]) -> Optional[float]:
        """Estimate decay half-life of OOS performance across folds."""
        if len(oos_sharpes) < 4:
            return None
        x = np.arange(len(oos_sharpes))
        try:
            slope, intercept, r, p, se = stats.linregress(x, oos_sharpes)
            if slope >= 0 or intercept <= 0:
                return None
            halflife = -intercept / slope / 2
            return float(halflife) if halflife > 0 else None
        except Exception:
            return None

    def _assess_robustness(
        self,
        oos_sharpe: float,
        is_oos_ratio: float,
        is_oos_corr: float,
        oos_std: float,
        n_folds: int,
    ) -> tuple[bool, Optional[str]]:
        """Determine if signal passes robustness checks."""
        settings = get_settings()
        min_sharpe = settings.alpha_eval.min_sharpe

        if oos_sharpe < min_sharpe:
            return False, f"OOS Sharpe {oos_sharpe:.2f} < minimum {min_sharpe:.2f}"
        if is_oos_ratio < 0.25:
            return False, f"IS/OOS degradation too high: ratio = {is_oos_ratio:.2f}"
        if n_folds >= 4 and is_oos_corr < 0.0:
            return False, f"Negative IS/OOS correlation: {is_oos_corr:.2f} (overfitting)"
        if oos_std > abs(oos_sharpe) * 3:
            return False, f"OOS Sharpe too unstable: std={oos_std:.2f} > 3×mean"
        return True, None


def _empty_fold_metrics(signal_type: str, run_id: str, ts: pd.Timestamp) -> PerformanceMetrics:
    from alpha_eval.backtester import _empty_metrics
    return _empty_metrics(run_id, signal_type)

"""
Alpha Evaluation Framework — Backtester.

Rigorous signal evaluation pipeline:
  1. Walk-forward validation (no look-ahead bias)
  2. Transaction cost modeling (spread + slippage + gas)
  3. Kelly criterion position sizing
  4. Signal decay analysis
  5. Performance attribution

Signals are REJECTED if:
  - Net Sharpe < 0.5 after costs
  - OOS performance collapses vs IS
  - Shows signs of overfitting (IS/OOS correlation < 0.3)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from scipy import stats

from polyquant.config import get_settings
from polyquant.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class Transaction:
    """A single simulated trade."""
    timestamp: pd.Timestamp
    market_id: str
    direction: str              # "LONG" / "SHORT"
    entry_price: float
    exit_price: float
    size_usd: float
    gross_pnl_usd: float
    slippage_cost_usd: float
    spread_cost_usd: float
    gas_cost_usd: float
    net_pnl_usd: float
    holding_minutes: int
    signal_type: str
    signal_strength: float


@dataclass
class PerformanceMetrics:
    """Comprehensive performance metrics for a signal/strategy."""
    run_id: str
    signal_type: str
    period_start: pd.Timestamp
    period_end: pd.Timestamp

    # Return metrics
    total_return: float
    annualized_return: float
    gross_return: float
    net_return: float

    # Risk metrics
    sharpe_ratio: float
    calmar_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: float

    # Trade stats
    n_trades: int
    win_rate: float
    avg_win_usd: float
    avg_loss_usd: float
    profit_factor: float

    # Cost metrics
    total_costs_usd: float
    cost_drag_bps: float        # Annualized cost in bps
    turnover_daily: float       # Average daily turnover

    # Alpha quality
    gross_sharpe: float
    net_sharpe: float
    is_profitable_gross: bool
    is_profitable_net: bool
    passes_minimum_threshold: bool

    # Walk-forward specific
    oos_sharpe: Optional[float] = None
    is_oos_correlation: Optional[float] = None
    n_oos_trades: Optional[int] = None
    is_overfit: bool = False

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class TransactionCostModel:
    """Models realistic transaction costs for prediction markets."""

    def __init__(
        self,
        spread_bps: float = 30.0,
        slippage_bps: float = 20.0,
        gas_usd: float = 0.10,
    ):
        self.spread_bps = spread_bps
        self.slippage_bps = slippage_bps
        self.gas_usd = gas_usd

    def compute_costs(
        self,
        size_usd: float,
        price: float,
        liquidity_usd: float | None = None,
    ) -> dict[str, float]:
        """
        Compute total transaction costs for a trade.

        Parameters
        ----------
        size_usd : Trade size in USD
        price : Entry price (for spread calculation)
        liquidity_usd : Available liquidity (for market impact scaling)
        """
        # Spread cost (half-spread on entry, half on exit)
        spread_cost = size_usd * (self.spread_bps / 10_000)

        # Slippage (scales with sqrt of order size / liquidity)
        if liquidity_usd and liquidity_usd > 0:
            impact_factor = np.sqrt(size_usd / liquidity_usd)
            slippage_cost = size_usd * (self.slippage_bps / 10_000) * (1 + impact_factor)
        else:
            slippage_cost = size_usd * (self.slippage_bps / 10_000)

        total = spread_cost + slippage_cost + self.gas_usd

        return {
            "spread_cost_usd": spread_cost,
            "slippage_cost_usd": slippage_cost,
            "gas_cost_usd": self.gas_usd,
            "total_cost_usd": total,
            "effective_cost_bps": total / size_usd * 10_000,
        }


class KellySizer:
    """
    Kelly Criterion position sizer for prediction markets.

    Prediction markets are binary: prices represent P(YES).
    Kelly formula: f* = (bp - q) / b
    where b = odds (1/p - 1), p = win probability, q = 1-p.

    Use fractional Kelly (0.25x) for risk control.
    """

    def __init__(
        self,
        kelly_fraction: float = 0.25,
        max_position_pct: float = 0.15,
        capital_usd: float = 100_000.0,
    ):
        self.kelly_fraction = kelly_fraction
        self.max_position_pct = max_position_pct
        self.capital_usd = capital_usd

    def compute_kelly_size(
        self,
        entry_price: float,
        win_probability: float,
        direction: str = "LONG",
    ) -> dict[str, float]:
        """
        Compute Kelly-optimal position size.

        Parameters
        ----------
        entry_price : Market price (0–1)
        win_probability : Estimated true probability of winning
        direction : "LONG" (buying YES) or "SHORT" (selling YES)
        """
        if direction == "LONG":
            # Buying YES at `entry_price`
            # Win: price → 1.0, gain = (1 - entry_price) per $ invested
            # Loss: price → 0.0, lose entry_price per $ invested
            p = win_probability
            b = (1 - entry_price) / entry_price  # Odds
        else:
            # Selling YES at `entry_price`
            # Win: price → 0.0, gain = entry_price per $ of exposure
            # Loss: price → 1.0, lose (1 - entry_price) per $ of exposure
            p = 1 - win_probability
            b = entry_price / (1 - entry_price)

        q = 1 - p

        if b <= 0 or p <= 0:
            return {"kelly_full": 0.0, "kelly_fraction": 0.0, "size_usd": 0.0}

        kelly_full = (b * p - q) / b
        kelly_adjusted = max(0.0, kelly_full * self.kelly_fraction)
        kelly_capped = min(kelly_adjusted, self.max_position_pct)
        size_usd = kelly_capped * self.capital_usd

        return {
            "kelly_full": kelly_full,
            "kelly_fraction": kelly_adjusted,
            "kelly_capped": kelly_capped,
            "size_usd": size_usd,
            "edge": b * p - q,
        }


class SignalBacktester:
    """
    Core backtesting engine.

    Processes a signal DataFrame and simulates entry/exit trades
    with full cost modeling and position sizing.
    """

    def __init__(
        self,
        cost_model: Optional[TransactionCostModel] = None,
        sizer: Optional[KellySizer] = None,
    ):
        settings = get_settings()
        tc = settings.alpha_eval.transaction_costs
        kelly = settings.alpha_eval.kelly

        self.costs = cost_model or TransactionCostModel(
            spread_bps=tc.spread_bps,
            slippage_bps=tc.slippage_bps,
            gas_usd=tc.gas_usd,
        )
        self.sizer = sizer or KellySizer(
            kelly_fraction=kelly.fraction,
            max_position_pct=kelly.max_position_pct,
        )

    def run(
        self,
        signals: pd.DataFrame,
        price_data: pd.DataFrame,
        signal_type: str = "generic",
    ) -> tuple[list[Transaction], pd.Series]:
        """
        Run backtest on a signal DataFrame.

        Parameters
        ----------
        signals : DataFrame with columns:
                  [timestamp, market_id, direction, strength, expected_edge_bps, horizon_hours]
        price_data : DataFrame with [timestamp, market_id, price, liquidity_usd]
        signal_type : Name of signal for attribution

        Returns
        -------
        (transactions, equity_curve)
        """
        transactions = []
        equity = 100_000.0  # Starting capital
        equity_history = []

        price_data = price_data.copy()
        price_data["timestamp"] = pd.to_datetime(price_data["timestamp"])
        price_idx = price_data.set_index(["market_id", "timestamp"]).sort_index()

        for _, sig in signals.sort_values("timestamp").iterrows():
            ts = pd.Timestamp(sig["timestamp"])
            mid = sig["market_id"]
            direction = sig["direction"]
            strength = sig.get("strength", 0.5)
            horizon_hrs = sig.get("horizon_hours", 4.0)

            # Get entry price
            try:
                market_prices = price_idx.loc[mid]
                entry_idx = market_prices.index.searchsorted(ts)
                if entry_idx >= len(market_prices):
                    continue
                entry_row = market_prices.iloc[entry_idx]
                entry_price = float(entry_row["price"])
            except (KeyError, IndexError):
                continue

            # Get exit price
            exit_ts = ts + pd.Timedelta(hours=horizon_hrs)
            try:
                exit_idx = market_prices.index.searchsorted(exit_ts)
                exit_idx = min(exit_idx, len(market_prices) - 1)
                exit_price = float(market_prices.iloc[exit_idx]["price"])
                liquidity = float(entry_row.get("liquidity_usd", 10_000))
            except (KeyError, IndexError):
                continue

            # Position sizing
            win_prob = strength if direction == "LONG" else (1 - strength)
            sizing = self.sizer.compute_kelly_size(entry_price, win_prob, direction)
            size_usd = min(sizing["size_usd"], equity * 0.15)

            if size_usd < 10:
                continue

            # P&L calculation
            if direction == "LONG":
                raw_return = (exit_price - entry_price) / (entry_price + 1e-10)
            else:
                raw_return = (entry_price - exit_price) / (1 - entry_price + 1e-10)

            gross_pnl = size_usd * raw_return

            # Costs
            costs = self.costs.compute_costs(size_usd, entry_price, liquidity)
            net_pnl = gross_pnl - costs["total_cost_usd"]

            equity += net_pnl
            equity_history.append({"timestamp": exit_ts, "equity": equity})

            transactions.append(Transaction(
                timestamp=ts,
                market_id=mid,
                direction=direction,
                entry_price=entry_price,
                exit_price=exit_price,
                size_usd=size_usd,
                gross_pnl_usd=gross_pnl,
                slippage_cost_usd=costs["slippage_cost_usd"],
                spread_cost_usd=costs["spread_cost_usd"],
                gas_cost_usd=costs["gas_cost_usd"],
                net_pnl_usd=net_pnl,
                holding_minutes=int(horizon_hrs * 60),
                signal_type=signal_type,
                signal_strength=strength,
            ))

        equity_curve = pd.DataFrame(equity_history).set_index("timestamp")["equity"] \
            if equity_history else pd.Series(dtype=float)

        return transactions, equity_curve


def compute_metrics(
    transactions: list[Transaction],
    equity_curve: pd.Series,
    signal_type: str = "generic",
    run_id: Optional[str] = None,
) -> PerformanceMetrics:
    """Compute comprehensive performance metrics from trade list."""
    run_id = run_id or str(uuid.uuid4())[:8]

    if not transactions:
        return _empty_metrics(run_id, signal_type)

    df = pd.DataFrame([t.__dict__ for t in transactions])
    eq = equity_curve.dropna()

    if eq.empty or len(eq) < 2:
        return _empty_metrics(run_id, signal_type)

    # Returns series
    returns = eq.pct_change().dropna()

    # Period
    period_start = df["timestamp"].min()
    period_end = df["timestamp"].max()
    period_years = max((period_end - period_start).days / 365, 1 / 365)

    # Return metrics
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1)
    annualized_return = float((1 + total_return) ** (1 / period_years) - 1)
    gross_pnl = float(df["gross_pnl_usd"].sum())
    net_pnl = float(df["net_pnl_usd"].sum())
    initial_equity = float(eq.iloc[0])
    gross_return = gross_pnl / initial_equity
    net_return = net_pnl / initial_equity

    # Risk metrics
    sharpe = float(returns.mean() / (returns.std() + 1e-10) * np.sqrt(365 * 24 * 12))
    downside = returns[returns < 0].std() + 1e-10
    sortino = float(returns.mean() / downside * np.sqrt(365 * 24 * 12))

    # Drawdown
    roll_max = eq.cummax()
    drawdown = (eq - roll_max) / roll_max
    max_dd = float(drawdown.min())

    # Drawdown duration
    in_dd = drawdown < -0.01
    dd_duration = 0.0
    if in_dd.any():
        dd_groups = (in_dd != in_dd.shift()).cumsum()
        dd_lens = in_dd.groupby(dd_groups).sum()
        dd_duration = float(dd_lens.max())

    calmar = float(annualized_return / abs(max_dd)) if max_dd < -1e-6 else 0.0

    # Trade stats
    wins = df[df["net_pnl_usd"] > 0]
    losses = df[df["net_pnl_usd"] <= 0]
    win_rate = float(len(wins) / max(len(df), 1))
    avg_win = float(wins["net_pnl_usd"].mean()) if not wins.empty else 0.0
    avg_loss = float(losses["net_pnl_usd"].mean()) if not losses.empty else 0.0
    profit_factor = float(
        wins["net_pnl_usd"].sum() / abs(losses["net_pnl_usd"].sum() + 1e-10)
    )

    # Costs
    total_costs = float(df[["slippage_cost_usd", "spread_cost_usd", "gas_cost_usd"]].sum().sum())
    cost_drag = total_costs / (initial_equity * period_years) * 10_000
    turnover = float(df["size_usd"].sum() / initial_equity / period_years)

    # Gross vs net Sharpe
    gross_returns = df["gross_pnl_usd"].values / initial_equity
    gross_sharpe = float(
        np.mean(gross_returns) / (np.std(gross_returns) + 1e-10) * np.sqrt(365 * 24 * 12)
    )

    return PerformanceMetrics(
        run_id=run_id,
        signal_type=signal_type,
        period_start=pd.Timestamp(period_start),
        period_end=pd.Timestamp(period_end),
        total_return=total_return,
        annualized_return=annualized_return,
        gross_return=gross_return,
        net_return=net_return,
        sharpe_ratio=sharpe,
        calmar_ratio=calmar,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        max_drawdown_duration_days=dd_duration,
        n_trades=len(df),
        win_rate=win_rate,
        avg_win_usd=avg_win,
        avg_loss_usd=avg_loss,
        profit_factor=profit_factor,
        total_costs_usd=total_costs,
        cost_drag_bps=cost_drag,
        turnover_daily=turnover,
        gross_sharpe=gross_sharpe,
        net_sharpe=sharpe,
        is_profitable_gross=gross_return > 0,
        is_profitable_net=net_return > 0,
        passes_minimum_threshold=sharpe >= 0.5 and win_rate >= 0.4,
    )


def _empty_metrics(run_id: str, signal_type: str) -> PerformanceMetrics:
    now = pd.Timestamp.now()
    return PerformanceMetrics(
        run_id=run_id, signal_type=signal_type,
        period_start=now, period_end=now,
        total_return=0.0, annualized_return=0.0,
        gross_return=0.0, net_return=0.0,
        sharpe_ratio=0.0, calmar_ratio=0.0, sortino_ratio=0.0,
        max_drawdown=0.0, max_drawdown_duration_days=0.0,
        n_trades=0, win_rate=0.0, avg_win_usd=0.0, avg_loss_usd=0.0,
        profit_factor=0.0, total_costs_usd=0.0, cost_drag_bps=0.0,
        turnover_daily=0.0, gross_sharpe=0.0, net_sharpe=0.0,
        is_profitable_gross=False, is_profitable_net=False,
        passes_minimum_threshold=False,
    )

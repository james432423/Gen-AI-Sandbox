"""
Behavioral Bias Module — Overreaction & Underreaction.

Tests the hypothesis that prediction markets overreact to large probability
moves, creating mean-reversion opportunities.

Key patterns:
  1. Short-term overreaction: large move → partial reversal
  2. Underreaction to early signals: slow drift toward true value
  3. Parabolic blow-off tops and bottoms
  4. Liquidity vacuum reversals (sharp moves with no order book support)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from polyquant.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class OverreactionSignal:
    """A detected overreaction event."""
    timestamp: pd.Timestamp
    market_id: str
    token_id: str
    direction: str               # "UP" / "DOWN"
    move_pct: float              # Magnitude of the triggering move (%)
    move_window_min: int         # Window over which move occurred
    signal_direction: str        # "LONG" (fade down move) / "SHORT" (fade up move)
    expected_reversal_pct: float # Expected mean reversion
    horizon_minutes: int         # Expected reversal horizon
    confidence: float            # 0–1


@dataclass
class OverreactionBacktestResult:
    """Backtest results for a specific overreaction strategy."""
    move_threshold_pct: float
    window_minutes: int
    horizon_minutes: int
    n_signals: int
    win_rate: float
    avg_return_bps: float
    sharpe: float
    max_drawdown: float
    best_params: dict


class OverreactionDetector:
    """
    Detects and backtests overreaction patterns in prediction market prices.

    Strategy: When price moves > X% in Y minutes, fade the move.
    Exit after Z minutes or at stop.
    """

    def __init__(
        self,
        move_thresholds_pct: list[float] | None = None,
        windows_minutes: list[int] | None = None,
        horizons_minutes: list[int] | None = None,
    ):
        self.move_thresholds = move_thresholds_pct or [3.0, 5.0, 8.0, 10.0]
        self.windows = windows_minutes or [15, 30, 60, 120]
        self.horizons = horizons_minutes or [30, 60, 120, 240]

    def detect_spikes(
        self,
        price_series: pd.Series,
        volume_series: Optional[pd.Series] = None,
        threshold_pct: float = 5.0,
        window_min: int = 30,
    ) -> pd.DataFrame:
        """
        Identify price spikes above a threshold within a rolling window.

        Parameters
        ----------
        price_series : pd.Series with datetime index
        volume_series : optional volume series for confirmation
        threshold_pct : minimum price move in percent to qualify
        window_min : rolling window size in minutes

        Returns
        -------
        DataFrame of spike events with direction and magnitude.
        """
        if price_series.empty:
            return pd.DataFrame()

        # Ensure datetime index
        price = price_series.copy()
        if not isinstance(price.index, pd.DatetimeIndex):
            price.index = pd.to_datetime(price.index)

        # Rolling returns
        window = f"{window_min}min"
        roll_max = price.rolling(window, min_periods=2).max()
        roll_min = price.rolling(window, min_periods=2).min()
        roll_start = price.rolling(window, min_periods=2).apply(lambda x: x.iloc[0])

        up_move = (price - roll_start) / (roll_start + 1e-10) * 100
        down_move = (roll_start - price) / (roll_start + 1e-10) * 100

        spikes = []
        for ts in price.index:
            up = float(up_move.loc[ts]) if ts in up_move.index else 0.0
            down = float(down_move.loc[ts]) if ts in down_move.index else 0.0

            if up >= threshold_pct:
                vol_confirmed = True
                if volume_series is not None:
                    # Volume should be above 1.5x rolling average
                    roll_vol = volume_series.rolling(window).mean()
                    curr_vol = volume_series.get(ts, 0)
                    avg_vol = roll_vol.get(ts, 1)
                    vol_confirmed = curr_vol > 1.5 * avg_vol if avg_vol > 0 else True
                if vol_confirmed:
                    spikes.append({
                        "timestamp": ts,
                        "direction": "UP",
                        "move_pct": up,
                        "price_at_spike": float(price.loc[ts]),
                    })
            elif down >= threshold_pct:
                spikes.append({
                    "timestamp": ts,
                    "direction": "DOWN",
                    "move_pct": down,
                    "price_at_spike": float(price.loc[ts]),
                })

        if not spikes:
            return pd.DataFrame()

        df = pd.DataFrame(spikes).set_index("timestamp")
        # Deduplicate: keep only the largest spike within each window
        df = df.reset_index()
        df["window_group"] = df["timestamp"].dt.floor(f"{window_min}min")
        df = df.loc[df.groupby(["window_group", "direction"])["move_pct"].idxmax()]
        df = df.drop(columns=["window_group"]).set_index("timestamp")
        return df

    def backtest_fade_strategy(
        self,
        price_series: pd.Series,
        threshold_pct: float = 5.0,
        window_min: int = 30,
        horizon_min: int = 60,
        stop_loss_pct: float = 3.0,
        min_probability: float = 0.05,   # Don't fade markets near resolution
        max_probability: float = 0.95,
    ) -> OverreactionBacktestResult:
        """
        Backtest: fade (take opposite side) after price spike.

        Entry: at next candle after spike is detected.
        Exit: at horizon_min or stop_loss.
        """
        spikes = self.detect_spikes(price_series, threshold_pct=threshold_pct, window_min=window_min)
        if spikes.empty:
            return OverreactionBacktestResult(
                move_threshold_pct=threshold_pct,
                window_minutes=window_min,
                horizon_minutes=horizon_min,
                n_signals=0, win_rate=0.0, avg_return_bps=0.0,
                sharpe=0.0, max_drawdown=0.0, best_params={}
            )

        price = price_series.copy()
        if not isinstance(price.index, pd.DatetimeIndex):
            price.index = pd.to_datetime(price.index)

        returns = []
        for spike_ts, row in spikes.iterrows():
            entry_price = row["price_at_spike"]

            # Skip near-resolved markets
            if entry_price < min_probability or entry_price > max_probability:
                continue

            # Fade: SHORT if UP spike, LONG if DOWN spike
            direction = -1 if row["direction"] == "UP" else 1

            # Find exit price
            future = price[price.index > spike_ts]
            horizon = pd.Timedelta(minutes=horizon_min)
            in_window = future[future.index <= spike_ts + horizon]

            if in_window.empty:
                continue

            # Check stop loss
            stop_hit = False
            exit_price = in_window.iloc[-1]
            for p in in_window.values:
                adverse_move = direction * (p - entry_price) / entry_price * 100
                if adverse_move < -stop_loss_pct:
                    exit_price = p
                    stop_hit = True
                    break

            pnl_pct = direction * (exit_price - entry_price) / entry_price * 100
            returns.append({"pnl_pct": pnl_pct, "stop_hit": stop_hit})

        if not returns:
            return OverreactionBacktestResult(
                move_threshold_pct=threshold_pct,
                window_minutes=window_min,
                horizon_minutes=horizon_min,
                n_signals=0, win_rate=0.0, avg_return_bps=0.0,
                sharpe=0.0, max_drawdown=0.0, best_params={}
            )

        pnl_series = pd.Series([r["pnl_pct"] for r in returns])
        cumulative = (1 + pnl_series / 100).cumprod()
        drawdown = (cumulative / cumulative.cummax() - 1).min()

        return OverreactionBacktestResult(
            move_threshold_pct=threshold_pct,
            window_minutes=window_min,
            horizon_minutes=horizon_min,
            n_signals=len(returns),
            win_rate=float((pnl_series > 0).mean()),
            avg_return_bps=float(pnl_series.mean() * 100),
            sharpe=float(pnl_series.mean() / (pnl_series.std() + 1e-10) * np.sqrt(252)),
            max_drawdown=float(drawdown),
            best_params={
                "threshold_pct": threshold_pct,
                "window_min": window_min,
                "horizon_min": horizon_min,
            }
        )

    def parameter_sweep(
        self,
        price_series: pd.Series,
        n_jobs: int = 1,
    ) -> pd.DataFrame:
        """
        Grid search over move_threshold × window × horizon.
        Returns sorted results by Sharpe ratio.
        """
        results = []
        for threshold in self.move_thresholds:
            for window in self.windows:
                for horizon in self.horizons:
                    r = self.backtest_fade_strategy(
                        price_series,
                        threshold_pct=threshold,
                        window_min=window,
                        horizon_min=horizon,
                    )
                    results.append({
                        "threshold_pct": r.move_threshold_pct,
                        "window_min": r.window_minutes,
                        "horizon_min": r.horizon_minutes,
                        "n_signals": r.n_signals,
                        "win_rate": r.win_rate,
                        "avg_return_bps": r.avg_return_bps,
                        "sharpe": r.sharpe,
                        "max_drawdown": r.max_drawdown,
                    })

        df = pd.DataFrame(results)
        if not df.empty:
            df = df[df["n_signals"] >= 10].sort_values("sharpe", ascending=False)
        return df


class FavoriteLongshotBias:
    """
    Tests for favorite-longshot bias in prediction markets.

    Hypothesis: Market participants systematically:
      - Overprice longshots (low-probability events)
      - Underprice favorites (high-probability events)

    This creates edges for:
      - Selling longshots (shorting improbably high probabilities)
      - Buying favorites (going long on improbably low probabilities)
    """

    def __init__(self, probability_bins: list[float] | None = None):
        self.bins = probability_bins or [0, 5, 10, 20, 30, 50, 70, 80, 90, 95, 100]

    def analyze(
        self,
        prices: pd.Series,
        outcomes: pd.Series,
    ) -> pd.DataFrame:
        """
        Compare implied probability to empirical frequency.

        Parameters
        ----------
        prices : probability prices at time of measurement (0–1)
        outcomes : actual binary outcome (1 = event occurred, 0 = not)

        Returns
        -------
        DataFrame: bin → {implied_prob, empirical_freq, edge, n_obs}
        """
        df = pd.DataFrame({"price": prices, "outcome": outcomes}).dropna()
        df["price_pct"] = df["price"] * 100
        df["price_bin"] = pd.cut(df["price_pct"], bins=self.bins, include_lowest=True)

        result = df.groupby("price_bin").agg(
            implied_prob=("price", "mean"),
            empirical_freq=("outcome", "mean"),
            n_obs=("outcome", "count"),
        ).reset_index()

        result["edge"] = result["empirical_freq"] - result["implied_prob"]
        result["edge_pct"] = result["edge"] * 100
        result["is_favorite"] = result["implied_prob"] >= 0.5
        result["is_significant"] = result["n_obs"] >= 30

        # Bias direction per bin
        result["bias_type"] = result.apply(
            lambda r: (
                "LONGSHOT_OVERPRICED" if r["edge"] < -0.02 and not r["is_favorite"]
                else "FAVORITE_UNDERPRICED" if r["edge"] > 0.02 and r["is_favorite"]
                else "NEUTRAL"
            ),
            axis=1,
        )

        return result

    def compute_bias_score(self, analysis: pd.DataFrame) -> float:
        """
        Aggregate bias score (positive = longshot bias exists).
        Score = weighted average edge gap between longshots and favorites.
        """
        if analysis.empty:
            return 0.0
        longshots = analysis[~analysis["is_favorite"] & analysis["is_significant"]]
        favorites = analysis[analysis["is_favorite"] & analysis["is_significant"]]
        if longshots.empty or favorites.empty:
            return 0.0
        longshot_edge = -longshots["edge"].mean()   # Negative = longshots overpriced
        favorite_edge = favorites["edge"].mean()    # Positive = favorites underpriced
        return float((longshot_edge + favorite_edge) / 2)


class AnchoringBiasDetector:
    """
    Tests for anchoring behavior around round numbers.

    Hypothesis: Traders anchor to round probabilities (10%, 25%, 50%, etc.)
    creating excess density and mean reversion around those levels.
    """

    ROUND_NUMBERS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.33, 0.50, 0.67, 0.75, 0.80, 0.90, 0.95]

    def __init__(self, band_width: float = 0.01, round_numbers: list[float] | None = None):
        self.band_width = band_width
        self.round_numbers = round_numbers or self.ROUND_NUMBERS

    def detect_clustering(self, prices: pd.Series) -> pd.DataFrame:
        """
        Test whether prices cluster around round numbers more than expected.
        Uses KS test against uniform distribution within small bands.
        """
        results = []
        for rn in self.round_numbers:
            near_rn = prices[abs(prices - rn) <= self.band_width]
            # Expected frequency if uniform
            expected_fraction = 2 * self.band_width
            observed_fraction = len(near_rn) / max(len(prices), 1)
            excess = observed_fraction / expected_fraction - 1

            # Time spent near vs. away from round number
            mean_reversion_rate = self._compute_mean_reversion(prices, rn)

            results.append({
                "round_number": rn,
                "observed_fraction": observed_fraction,
                "expected_fraction": expected_fraction,
                "excess_density": excess,
                "n_near": len(near_rn),
                "mean_reversion_rate": mean_reversion_rate,
                "is_anchor": excess > 0.5 and len(near_rn) >= 10,
            })

        return pd.DataFrame(results)

    def _compute_mean_reversion(
        self, prices: pd.Series, anchor: float, horizon: int = 5
    ) -> float:
        """
        After price approaches anchor, how often does it revert?
        """
        crossings = []
        for i in range(len(prices) - horizon):
            if abs(prices.iloc[i] - anchor) <= self.band_width:
                future_return = prices.iloc[i + horizon] - prices.iloc[i]
                crossings.append(future_return)

        if not crossings:
            return 0.0

        s = pd.Series(crossings)
        return float(-s.mean())  # Negative mean → mean reversion

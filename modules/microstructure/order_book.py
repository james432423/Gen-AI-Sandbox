"""
Market Microstructure Module.

Extracts predictive signals from:
  - Order book imbalance (OBI)
  - Volume imbalance
  - Trade clustering (Hawkes process intensity)
  - VPIN (Volume-Synchronized Probability of Informed Trading)
  - Spread dynamics
  - Liquidity cliff detection

Research: In thin prediction markets, order book state is highly predictive
of short-term price direction due to low market depth and episodic liquidity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from polyquant.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class OrderBookFeatures:
    """Microstructure features derived from a single order book snapshot."""
    timestamp: pd.Timestamp
    token_id: str

    # Core OBI
    order_book_imbalance: float     # (bid_vol - ask_vol) / total_vol
    weighted_mid: float             # Volume-weighted mid price
    microprice: float               # Weighted by top-of-book sizes
    spread_bps: float               # Spread in basis points

    # Depth
    bid_depth_l1: float             # Level 1 bid depth
    ask_depth_l1: float             # Level 1 ask depth
    bid_depth_l5: float             # Top 5 levels
    ask_depth_l5: float             # Top 5 levels
    depth_ratio: float              # bid_depth / ask_depth

    # Shape
    bid_slope: float                # Slope of bid side liquidity
    ask_slope: float                # Slope of ask side liquidity
    liquidity_cliff_bid: bool       # Sudden depth dropoff on bid side
    liquidity_cliff_ask: bool       # Sudden depth dropoff on ask side

    # Queue imbalance
    level1_imbalance: float         # OBI at level 1 only
    level5_imbalance: float         # OBI at top 5 levels


def parse_order_book_levels(
    bids_json: str | list,
    asks_json: str | list,
    levels: int = 10,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Parse bids/asks from JSON string or list into sorted [(price, size)] lists."""
    import json
    if isinstance(bids_json, str):
        bids_json = json.loads(bids_json)
    if isinstance(asks_json, str):
        asks_json = json.loads(asks_json)

    def _to_price_size(entry) -> tuple[float, float] | None:
        if isinstance(entry, dict):
            p = entry.get("price", entry.get("p"))
            s = entry.get("size", entry.get("s"))
            if p is None or s is None:
                return None
            return float(p), float(s)
        elif hasattr(entry, "__len__") and len(entry) >= 2:
            return float(entry[0]), float(entry[1])
        return None

    bids = sorted(
        [ps for b in bids_json if (ps := _to_price_size(b)) is not None],
        reverse=True,
    )[:levels]
    asks = sorted(
        [ps for a in asks_json if (ps := _to_price_size(a)) is not None],
    )[:levels]

    return bids, asks


def compute_order_book_features(
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
    token_id: str = "",
    timestamp: Optional[pd.Timestamp] = None,
    cliff_threshold: float = 0.5,
) -> OrderBookFeatures:
    """
    Compute full set of order book features from bids/asks.

    Parameters
    ----------
    bids : [(price, size), ...] sorted descending
    asks : [(price, size), ...] sorted ascending
    cliff_threshold : drop in depth > X*current to flag a liquidity cliff
    """
    if not bids and not asks:
        return _empty_features(token_id, timestamp)

    best_bid = bids[0][0] if bids else 0.0
    best_ask = asks[0][0] if asks else 1.0
    mid = (best_bid + best_ask) / 2
    spread = best_ask - best_bid
    spread_bps = (spread / mid * 10_000) if mid > 0 else 0.0

    # Depth calculations
    def _depth(levels, n):
        return sum(s for _, s in levels[:n])

    bid_d1 = bids[0][1] if bids else 0.0
    ask_d1 = asks[0][1] if asks else 0.0
    bid_d5 = _depth(bids, 5)
    ask_d5 = _depth(asks, 5)
    total = bid_d5 + ask_d5

    obi = (bid_d5 - ask_d5) / total if total > 0 else 0.0
    depth_ratio = bid_d5 / ask_d5 if ask_d5 > 0 else 10.0

    # Level 1 imbalance
    l1_total = bid_d1 + ask_d1
    l1_obi = (bid_d1 - ask_d1) / l1_total if l1_total > 0 else 0.0

    # Level 5 imbalance
    l5_obi = obi

    # Volume-weighted mid (microprice)
    if bid_d1 > 0 and ask_d1 > 0:
        microprice = (best_ask * bid_d1 + best_bid * ask_d1) / (bid_d1 + ask_d1)
        weighted_mid = (best_ask * bid_d5 + best_bid * ask_d5) / (bid_d5 + ask_d5 + 1e-10)
    else:
        microprice = mid
        weighted_mid = mid

    # Liquidity slopes (using log depth vs level)
    def _liquidity_slope(levels):
        if len(levels) < 3:
            return 0.0
        sizes = np.array([s for _, s in levels[:5]])
        x = np.arange(len(sizes))
        if sizes.std() < 1e-10:
            return 0.0
        slope, _, _, _, _ = stats.linregress(x, sizes)
        return float(slope)

    bid_slope = _liquidity_slope(bids)
    ask_slope = _liquidity_slope(asks)

    # Liquidity cliff detection
    def _has_cliff(levels, threshold=cliff_threshold):
        if len(levels) < 3:
            return False
        for i in range(len(levels) - 1):
            if levels[i][1] > 0:
                drop_ratio = levels[i + 1][1] / levels[i][1]
                if drop_ratio < threshold:
                    return True
        return False

    cliff_bid = _has_cliff(bids)
    cliff_ask = _has_cliff(asks)

    return OrderBookFeatures(
        timestamp=timestamp or pd.Timestamp.now(),
        token_id=token_id,
        order_book_imbalance=obi,
        weighted_mid=weighted_mid,
        microprice=microprice,
        spread_bps=spread_bps,
        bid_depth_l1=bid_d1,
        ask_depth_l1=ask_d1,
        bid_depth_l5=bid_d5,
        ask_depth_l5=ask_d5,
        depth_ratio=depth_ratio,
        bid_slope=bid_slope,
        ask_slope=ask_slope,
        liquidity_cliff_bid=cliff_bid,
        liquidity_cliff_ask=cliff_ask,
        level1_imbalance=l1_obi,
        level5_imbalance=l5_obi,
    )


def _empty_features(token_id: str, timestamp) -> OrderBookFeatures:
    return OrderBookFeatures(
        timestamp=timestamp or pd.Timestamp.now(),
        token_id=token_id,
        order_book_imbalance=0.0, weighted_mid=0.5, microprice=0.5,
        spread_bps=0.0, bid_depth_l1=0.0, ask_depth_l1=0.0,
        bid_depth_l5=0.0, ask_depth_l5=0.0, depth_ratio=1.0,
        bid_slope=0.0, ask_slope=0.0,
        liquidity_cliff_bid=False, liquidity_cliff_ask=False,
        level1_imbalance=0.0, level5_imbalance=0.0,
    )


def compute_vpin(
    trades: pd.DataFrame,
    bucket_size: float | None = None,
    window_buckets: int = 50,
) -> pd.Series:
    """
    VPIN — Volume-Synchronized Probability of Informed Trading.

    VPIN ≈ |V_buy - V_sell| / V_total per volume bucket.
    High VPIN → high adverse selection risk → expect wider spreads, faster moves.

    Parameters
    ----------
    trades : DataFrame with columns [timestamp, price, size, side]
    bucket_size : volume per bucket (defaults to total_volume / 50)
    window_buckets : rolling window in buckets
    """
    if trades.empty or "size" not in trades.columns:
        return pd.Series(dtype=float)

    # Classify trades by aggressor side (use Lee-Ready if not provided)
    if "aggressor_side" in trades.columns:
        trades = trades.copy()
        trades["buy_vol"] = trades["size"].where(trades["aggressor_side"] == "BUY", 0)
        trades["sell_vol"] = trades["size"].where(trades["aggressor_side"] == "SELL", 0)
    else:
        # Lee-Ready: compare price to midpoint lag
        trades = trades.copy().sort_values("timestamp")
        trades["mid_lag"] = trades["price"].shift(1)
        trades["buy_vol"] = trades["size"].where(trades["price"] >= trades["mid_lag"], 0)
        trades["sell_vol"] = trades["size"].where(trades["price"] < trades["mid_lag"], 0)

    trades["buy_vol"] = trades["buy_vol"].fillna(0)
    trades["sell_vol"] = trades["sell_vol"].fillna(0)

    total_vol = trades["size"].sum()
    if bucket_size is None:
        bucket_size = total_vol / 50

    if bucket_size <= 0:
        return pd.Series(dtype=float)

    # Create volume buckets
    trades["cumvol"] = trades["size"].cumsum()
    trades["bucket"] = (trades["cumvol"] / bucket_size).astype(int)

    bucket_df = trades.groupby("bucket").agg(
        buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"),
        total_vol=("size", "sum"),
        timestamp=("timestamp", "last"),
    ).reset_index()

    bucket_df["imbalance"] = (bucket_df["buy_vol"] - bucket_df["sell_vol"]).abs()
    bucket_df["vpin"] = (
        bucket_df["imbalance"].rolling(window_buckets).sum()
        / bucket_df["total_vol"].rolling(window_buckets).sum()
    )

    return bucket_df.set_index("timestamp")["vpin"].dropna()


class MicrostructurePredictor:
    """
    Short-horizon return predictor using microstructure features.

    Trains a logistic regression on OBI + VPIN + volume features
    to predict the direction of the next price move.

    Evaluation via ROC-AUC on out-of-sample data.
    """

    def __init__(self, horizon_periods: int = 5):
        self.horizon = horizon_periods
        self.model = LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced")
        self.scaler = StandardScaler()
        self.features = [
            "order_book_imbalance", "level1_imbalance", "level5_imbalance",
            "spread_bps", "depth_ratio", "bid_slope", "ask_slope",
            "liquidity_cliff_bid", "liquidity_cliff_ask",
        ]
        self.is_fitted = False

    def build_features(self, ob_df: pd.DataFrame, price_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build feature matrix from order book snapshots and price series.

        Parameters
        ----------
        ob_df : DataFrame of OrderBookFeatures (from compute_order_book_features)
        price_df : DataFrame with [timestamp, price] columns
        """
        ob = ob_df.copy()
        ob.index = pd.to_datetime(ob.get("timestamp", ob.index))

        price = price_df.set_index(pd.to_datetime(price_df.get("timestamp", price_df.index)))
        price_series = price["price"] if "price" in price.columns else price.iloc[:, 0]

        # Forward returns as target
        ob["future_return"] = price_series.reindex(ob.index, method="nearest").pct_change(
            self.horizon
        ).shift(-self.horizon)
        ob["target"] = (ob["future_return"] > 0).astype(int)

        return ob.dropna(subset=self.features + ["target"])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MicrostructurePredictor":
        X_scaled = self.scaler.fit_transform(X[self.features].fillna(0))
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        logger.info(f"Microstructure predictor fitted on {len(X)} samples")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")
        X_scaled = self.scaler.transform(X[self.features].fillna(0))
        return self.model.predict_proba(X_scaled)[:, 1]

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        proba = self.predict_proba(X)
        auc = roc_auc_score(y, proba)
        predictions = (proba > 0.5).astype(int)
        accuracy = (predictions == y).mean()
        return {
            "roc_auc": auc,
            "accuracy": accuracy,
            "n_samples": len(y),
            "signal_strength": abs(proba.mean() - 0.5) * 2,
        }

    def get_current_signal(self, latest_features: dict) -> dict:
        """Generate a live signal from latest order book state."""
        if not self.is_fitted:
            return {"direction": "NEUTRAL", "strength": 0.5}
        X = pd.DataFrame([latest_features])
        proba = self.predict_proba(X)[0]
        return {
            "direction": "LONG" if proba > 0.55 else ("SHORT" if proba < 0.45 else "NEUTRAL"),
            "strength": float(proba),
            "raw_obi": latest_features.get("order_book_imbalance", 0.0),
        }


class SpreadAnalyzer:
    """
    Analyzes spread dynamics around events.

    Key patterns:
      - Spread widening before volatility events (market makers hedging)
      - Spread compression after resolution
      - Adverse selection cost estimation
    """

    def analyze_spread_dynamics(
        self,
        ob_snapshots: pd.DataFrame,
        events: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Analyze spread over time, optionally aligned to events.

        Parameters
        ----------
        ob_snapshots : DataFrame with [timestamp, spread, mid_price]
        events : DataFrame with [timestamp, event_type]
        """
        ob = ob_snapshots.copy()
        ob.index = pd.to_datetime(ob.get("timestamp", ob.index))
        ob["spread_bps"] = ob["spread"] / ob["mid_price"] * 10_000

        # Rolling statistics
        ob["spread_roll_mean"] = ob["spread_bps"].rolling("1h").mean()
        ob["spread_roll_std"] = ob["spread_bps"].rolling("1h").std()
        ob["spread_z"] = (ob["spread_bps"] - ob["spread_roll_mean"]) / (
            ob["spread_roll_std"] + 1e-10
        )
        ob["is_wide"] = ob["spread_z"] > 2.0

        if events is not None and not events.empty:
            # Tag snapshots near events
            events["timestamp"] = pd.to_datetime(events["timestamp"])
            for _, evt in events.iterrows():
                window = pd.Timedelta("30min")
                near = (ob.index >= evt["timestamp"] - window) & (
                    ob.index <= evt["timestamp"] + window
                )
                ob.loc[near, "near_event"] = True
                ob.loc[near, "event_type"] = evt.get("event_type", "unknown")

        return ob

    def detect_pre_event_widening(
        self, ob_snapshots: pd.DataFrame, lookahead_hours: int = 2
    ) -> pd.DataFrame:
        """
        Detect spread widening that precedes price moves.
        Spread > 2σ followed by |price_change| > threshold.
        """
        ob = ob_snapshots.copy()
        ob.index = pd.to_datetime(ob.get("timestamp", ob.index))
        ob["spread_z"] = (ob["spread"] - ob["spread"].rolling("4h").mean()) / (
            ob["spread"].rolling("4h").std() + 1e-10
        )

        horizon = pd.Timedelta(hours=lookahead_hours)
        ob["future_move"] = ob["mid_price"].pct_change().shift(-lookahead_hours * 12)

        ob["pre_event_signal"] = (ob["spread_z"] > 2.0) & (ob["future_move"].abs() > 0.03)
        return ob[ob["pre_event_signal"]][["spread_z", "mid_price", "future_move"]]

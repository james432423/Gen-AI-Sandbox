"""
Flow Analysis Module — Wallet Clustering & Sharp Detection.

Uses public on-chain data (Polygon) to:
  1. Cluster wallets by behavioral patterns
  2. Identify "sharp" wallets with superior predictive accuracy
  3. Track early movers before major repricings
  4. Compute flow concentration metrics

Key insight: In on-chain prediction markets, all trades are public.
Some wallets consistently trade before large probability moves.
Detecting these wallets and following their flow is pure public data analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from polyquant.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class WalletFeatures:
    """Behavioral features for a single wallet."""
    address: str
    total_trades: int
    total_volume_usd: float
    markets_traded: int
    avg_position_size_usd: float
    win_rate: float                    # % positions resolved in trader's favor
    pnl_usd: float
    pnl_per_trade: float
    avg_days_to_resolution: float      # How early before resolution do they trade?
    avg_probability_change_after: float  # Avg |price change| in X hours after trade
    early_mover_rate: float            # % trades that precede >5% moves
    market_concentration: float        # HHI across markets (1 = single market)
    avg_trade_size_rank: float         # Rank in market (1 = largest)
    night_trade_rate: float            # Trades during off-hours (unusual behavior)
    reversal_rate: float               # % positions that reversed within 1h (noise trading)


@dataclass
class SharpWallet:
    """A wallet identified as statistically sharp."""
    address: str
    sharpness_score: float             # Composite 0–1
    predictive_accuracy: float         # Accuracy before repricing (>0.5 is above random)
    early_mover_score: float           # Normalized early mover rate
    pnl_percentile: float              # PnL percentile among all wallets
    cluster_id: int
    cluster_label: str                 # "retail", "sharp_retail", "systematic", "whale"
    confidence: float                  # Based on trade count


def compute_wallet_features(
    wallet_trades: pd.DataFrame,
    price_history: pd.DataFrame,
    wallet_address: str,
) -> Optional[WalletFeatures]:
    """
    Compute behavioral feature vector for a single wallet.

    Parameters
    ----------
    wallet_trades : DataFrame [timestamp, market_id, price, size, side, usd_value,
                               price_1h_later, price_24h_later, resolution_price]
    price_history : DataFrame [market_id, timestamp, price]
    wallet_address : str
    """
    if wallet_trades.empty or len(wallet_trades) < 5:
        return None

    trades = wallet_trades.copy()
    trades["timestamp"] = pd.to_datetime(trades["timestamp"])

    # Win rate: fraction of positions where resolution went in direction of trade
    has_resolution = trades["resolution_price"].notna()
    if has_resolution.sum() >= 3:
        resolved = trades[has_resolution]
        buy_wins = (resolved["side"] == "BUY") & (resolved["resolution_price"] >= 0.5)
        sell_wins = (resolved["side"] == "SELL") & (resolved["resolution_price"] < 0.5)
        win_rate = float((buy_wins | sell_wins).mean())
    else:
        win_rate = 0.5  # Unknown

    # P&L
    if "trade_pnl_usd" in trades.columns:
        pnl = float(trades["trade_pnl_usd"].sum())
    else:
        pnl = 0.0

    # Early mover: trade followed by >5% move in same direction within 1h
    has_future = trades["price_1h_later"].notna()
    if has_future.sum() > 0:
        future_trades = trades[has_future]
        buy_moves = (future_trades["side"] == "BUY") & (
            (future_trades["price_1h_later"] - future_trades["price"]) / (
                future_trades["price"] + 1e-10
            ) > 0.05
        )
        sell_moves = (future_trades["side"] == "SELL") & (
            (future_trades["price"] - future_trades["price_1h_later"]) / (
                future_trades["price"] + 1e-10
            ) > 0.05
        )
        early_mover_rate = float((buy_moves | sell_moves).mean())
    else:
        early_mover_rate = 0.0

    # Market concentration (HHI)
    market_counts = trades["market_id"].value_counts(normalize=True)
    hhi = float((market_counts ** 2).sum())

    # Night trade rate (UTC 0-8h as "off-hours")
    trades["hour"] = trades["timestamp"].dt.hour
    night_rate = float((trades["hour"].between(0, 7)).mean())

    # Reversal rate: did position reverse within 1h?
    if "price_1h_later" in trades.columns:
        reversals = trades[trades["price_1h_later"].notna()].copy()
        buy_reversed = (reversals["side"] == "BUY") & (
            reversals["price_1h_later"] < reversals["price"]
        )
        sell_reversed = (reversals["side"] == "SELL") & (
            reversals["price_1h_later"] > reversals["price"]
        )
        reversal_rate = float((buy_reversed | sell_reversed).mean()) if len(reversals) > 0 else 0.5
    else:
        reversal_rate = 0.5

    # Average probability change after trade
    if "price_24h_later" in trades.columns:
        has_24h = trades["price_24h_later"].notna()
        if has_24h.sum() > 0:
            avg_prob_change = float(
                (trades.loc[has_24h, "price_24h_later"] - trades.loc[has_24h, "price"]).abs().mean()
            )
        else:
            avg_prob_change = 0.0
    else:
        avg_prob_change = 0.0

    return WalletFeatures(
        address=wallet_address,
        total_trades=len(trades),
        total_volume_usd=float(trades["usd_value"].sum()),
        markets_traded=int(trades["market_id"].nunique()),
        avg_position_size_usd=float(trades["usd_value"].mean()),
        win_rate=win_rate,
        pnl_usd=pnl,
        pnl_per_trade=pnl / max(len(trades), 1),
        avg_days_to_resolution=0.0,  # Requires resolution timestamps
        avg_probability_change_after=avg_prob_change,
        early_mover_rate=early_mover_rate,
        market_concentration=hhi,
        avg_trade_size_rank=0.5,     # Requires cross-wallet comparison
        night_trade_rate=night_rate,
        reversal_rate=reversal_rate,
    )


class WalletClusterer:
    """
    Cluster wallets by behavioral patterns using KMeans.

    Cluster meanings (typical):
      0: Retail noise traders (high reversal, low win rate)
      1: Informed retail (high win rate, moderate volume)
      2: Systematic / arbitrageurs (low concentration, stable)
      3: Whales (high volume, low trade count)
    """

    FEATURE_COLS = [
        "total_trades", "total_volume_usd", "markets_traded",
        "avg_position_size_usd", "win_rate", "pnl_per_trade",
        "early_mover_rate", "market_concentration",
        "night_trade_rate", "reversal_rate", "avg_probability_change_after",
    ]

    CLUSTER_LABELS = {
        0: "retail_noise",
        1: "informed_retail",
        2: "systematic",
        3: "whale",
        4: "inactive",
        5: "arb_bot",
        6: "sharp_retail",
        7: "unknown",
    }

    def __init__(self, n_clusters: int = 6, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init="auto",
            max_iter=300,
        )
        self.is_fitted = False
        self.cluster_profiles: Optional[pd.DataFrame] = None

    def fit(self, features_df: pd.DataFrame) -> "WalletClusterer":
        """Fit clusterer on wallet feature matrix."""
        cols = [c for c in self.FEATURE_COLS if c in features_df.columns]
        X = features_df[cols].fillna(0)

        # Log-scale volume features to reduce skewness
        for col in ["total_volume_usd", "avg_position_size_usd", "pnl_usd"]:
            if col in X.columns:
                X[col] = np.log1p(X[col].abs()) * np.sign(X[col])

        X_scaled = self.scaler.fit_transform(X)
        self.kmeans.fit(X_scaled)
        self.is_fitted = True

        features_df = features_df.copy()
        features_df["cluster_id"] = self.kmeans.labels_
        self.cluster_profiles = self._compute_cluster_profiles(features_df, cols)
        logger.info(f"Clustered {len(features_df)} wallets into {self.n_clusters} clusters")
        return self

    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.FEATURE_COLS if c in features_df.columns]
        X = features_df[cols].fillna(0)
        X_scaled = self.scaler.transform(X)
        return self.kmeans.predict(X_scaled)

    def _compute_cluster_profiles(
        self, df: pd.DataFrame, cols: list[str]
    ) -> pd.DataFrame:
        """Summarize cluster characteristics."""
        profiles = df.groupby("cluster_id")[cols].median()
        profiles["wallet_count"] = df.groupby("cluster_id").size()
        return profiles


class SharpWalletDetector:
    """
    Identifies statistically sharp wallets.

    A wallet is "sharp" if it consistently:
      1. Trades before large probability moves (early mover)
      2. Has above-random win rate (statistically tested)
      3. Has positive PnL (PnL-adjusted accuracy)
    """

    def __init__(
        self,
        min_trades: int = 10,
        win_rate_threshold: float = 0.55,
        early_mover_threshold: float = 0.30,
        sharp_percentile: float = 90.0,
    ):
        self.min_trades = min_trades
        self.win_rate_threshold = win_rate_threshold
        self.early_mover_threshold = early_mover_threshold
        self.sharp_percentile = sharp_percentile

    def score_wallets(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute composite sharpness score for each wallet.

        Score components:
          - Win rate z-score (relative to all wallets)
          - Early mover rate z-score
          - PnL percentile
          - Statistical significance (binomial test on win rate)
        """
        df = features_df.copy()
        df = df[df["total_trades"] >= self.min_trades]

        if df.empty:
            return df

        # Standardize each component
        for col in ["win_rate", "early_mover_rate", "pnl_per_trade"]:
            if col in df.columns:
                mu, sigma = df[col].mean(), df[col].std() + 1e-10
                df[f"{col}_z"] = (df[col] - mu) / sigma

        # Binomial test for win rate significance
        def binom_p_value(row):
            n = int(row.get("total_trades", 0))
            k = int(row.get("win_rate", 0.5) * n)
            if n < 10:
                return 1.0
            result = stats.binomtest(k, n, p=0.5, alternative="greater")
            return float(result.pvalue)

        df["win_rate_pvalue"] = df.apply(binom_p_value, axis=1)
        df["is_significant"] = df["win_rate_pvalue"] < 0.05

        # Composite score
        weights = {"win_rate_z": 0.4, "early_mover_rate_z": 0.4, "pnl_per_trade_z": 0.2}
        df["sharpness_score"] = 0.0
        for col, w in weights.items():
            if col in df.columns:
                df["sharpness_score"] += df[col].clip(-3, 3) * w

        # Normalize to 0–1
        s_min = df["sharpness_score"].min()
        s_max = df["sharpness_score"].max()
        if s_max > s_min:
            df["sharpness_score"] = (df["sharpness_score"] - s_min) / (s_max - s_min)

        df = df.sort_values("sharpness_score", ascending=False)
        threshold = np.percentile(df["sharpness_score"], self.sharp_percentile)
        df["is_sharp"] = df["sharpness_score"] >= threshold

        logger.info(
            f"Sharp wallet detection: {df['is_sharp'].sum()} sharp wallets "
            f"out of {len(df)} total"
        )
        return df

    def get_sharp_wallets(self, scored_df: pd.DataFrame) -> list[str]:
        """Return addresses of sharp wallets."""
        return list(scored_df[scored_df["is_sharp"]]["address"].values)


class FlowConcentrationMonitor:
    """
    Monitors flow concentration from sharp wallets.

    High concentration = sharp wallets piling into one market = signal.
    """

    def __init__(self, lookback_hours: int = 4):
        self.lookback_hours = lookback_hours

    def compute_flow_concentration(
        self,
        trades: pd.DataFrame,
        sharp_wallets: list[str],
    ) -> pd.DataFrame:
        """
        Compute how concentrated sharp wallet flow is per market.

        Returns: market_id → {
          sharp_volume_usd, total_volume_usd,
          sharp_fraction, flow_direction (BUY/SELL/MIXED),
          concentration_score
        }
        """
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=self.lookback_hours)
        trades = trades.copy()
        trades["timestamp"] = pd.to_datetime(trades["timestamp"], utc=True)
        recent = trades[trades["timestamp"] >= cutoff]

        if recent.empty:
            return pd.DataFrame()

        sharp_trades = recent[recent["wallet_address"].isin(sharp_wallets)]

        total_vol = recent.groupby("market_id")["usd_value"].sum()
        sharp_vol = sharp_trades.groupby("market_id")["usd_value"].sum()
        sharp_dir = sharp_trades.groupby("market_id")["side"].apply(
            lambda x: "BUY" if (x == "BUY").mean() > 0.6 else (
                "SELL" if (x == "SELL").mean() > 0.6 else "MIXED"
            )
        )

        result = pd.DataFrame({
            "total_volume_usd": total_vol,
            "sharp_volume_usd": sharp_vol.fillna(0),
        })
        result["sharp_fraction"] = result["sharp_volume_usd"] / (
            result["total_volume_usd"] + 1e-10
        )
        result["flow_direction"] = sharp_dir
        result["concentration_score"] = result["sharp_fraction"] * np.log1p(
            result["sharp_volume_usd"]
        )

        return result.sort_values("concentration_score", ascending=False)

    def detect_early_movers(
        self,
        trades: pd.DataFrame,
        price_moves: pd.DataFrame,
        move_threshold_pct: float = 5.0,
        lead_hours: int = 4,
    ) -> pd.DataFrame:
        """
        Identify wallets that systematically trade before large price moves.

        Parameters
        ----------
        trades : wallet-level trade data
        price_moves : DataFrame of significant price moves with [market_id, timestamp, move_pct]
        move_threshold_pct : minimum price move to qualify
        lead_hours : window before the move to check for early trades
        """
        results = []
        significant_moves = price_moves[price_moves["move_pct"].abs() >= move_threshold_pct]

        for _, move in significant_moves.iterrows():
            window_start = move["timestamp"] - pd.Timedelta(hours=lead_hours)
            window_end = move["timestamp"]

            pre_trades = trades[
                (trades["market_id"] == move["market_id"])
                & (trades["timestamp"] >= window_start)
                & (trades["timestamp"] <= window_end)
            ]

            if pre_trades.empty:
                continue

            # Was the trade in the direction of the eventual move?
            move_direction = "BUY" if move["move_pct"] > 0 else "SELL"
            aligned = pre_trades[pre_trades["side"] == move_direction]

            for wallet in aligned["wallet_address"].unique():
                results.append({
                    "wallet_address": wallet,
                    "market_id": move["market_id"],
                    "move_timestamp": move["timestamp"],
                    "move_pct": move["move_pct"],
                    "lead_hours": lead_hours,
                    "was_early_mover": True,
                })

        return pd.DataFrame(results)

"""
Signal Engine — Unified Signal Generator.

Aggregates signals from all 6 edge discovery modules and:
  1. Normalizes signal strengths to [0, 1]
  2. Applies regime-dependent weights (from HMM)
  3. Blends via ensemble (linear or gradient boosting)
  4. Generates final actionable signals

Signal lifecycle:
  raw module signal → normalization → regime weighting → ensemble → output signal
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from modules.volatility_regime.hmm_regime import Regime, RegimeState
from polyquant.config import get_settings
from polyquant.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RawSignal:
    """Signal from a single module."""
    module: str
    signal_type: str
    market_id: str
    token_id: str
    timestamp: pd.Timestamp
    direction: str              # "LONG" / "SHORT"
    raw_strength: float         # Module-specific score (unnormalized)
    normalized_strength: float  # 0–1 after normalization
    expected_edge_bps: float
    horizon_hours: float
    features: dict[str, Any] = field(default_factory=dict)
    regime: Optional[Regime] = None


@dataclass
class BlendedSignal:
    """Final blended signal from ensemble."""
    market_id: str
    token_id: str
    timestamp: pd.Timestamp
    direction: str
    strength: float             # Final ensemble score (0–1)
    expected_edge_bps: float
    horizon_hours: float
    contributing_modules: list[str]
    module_weights: dict[str, float]
    regime: Optional[Regime] = None
    is_actionable: bool = False
    notes: str = ""


class SignalNormalizer:
    """Normalizes raw module signals to [0, 1] using rolling statistics."""

    def __init__(self, window: int = 200):
        self.window = window
        self._history: dict[str, list[float]] = {}

    def normalize(self, module: str, raw_value: float) -> float:
        """Rolling percentile normalization."""
        if module not in self._history:
            self._history[module] = []
        hist = self._history[module]
        hist.append(raw_value)
        if len(hist) > self.window:
            hist.pop(0)
        if len(hist) < 5:
            return 0.5
        pct = float(np.searchsorted(sorted(hist), raw_value) / len(hist))
        return pct


class RegimeWeighter:
    """
    Applies regime-conditional weights to each module's signals.

    Different modules perform better in different regimes:
      - LOW_VOL: microstructure, cross-market arb (thin markets)
      - MEDIUM_VOL: behavioral bias, information lead-lag
      - HIGH_VOL: regime signals themselves, flow analysis
    """

    # [module] → {regime → weight}
    DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
        "information_lead_lag": {
            Regime.LOW_VOL.value: 0.8,
            Regime.MEDIUM_VOL.value: 1.2,
            Regime.HIGH_VOL.value: 1.5,
        },
        "behavioral_bias": {
            Regime.LOW_VOL.value: 0.5,
            Regime.MEDIUM_VOL.value: 1.0,
            Regime.HIGH_VOL.value: 1.3,
        },
        "microstructure": {
            Regime.LOW_VOL.value: 1.5,
            Regime.MEDIUM_VOL.value: 1.0,
            Regime.HIGH_VOL.value: 0.7,
        },
        "cross_market_arb": {
            Regime.LOW_VOL.value: 1.2,
            Regime.MEDIUM_VOL.value: 1.0,
            Regime.HIGH_VOL.value: 0.8,
        },
        "flow_analysis": {
            Regime.LOW_VOL.value: 1.0,
            Regime.MEDIUM_VOL.value: 1.2,
            Regime.HIGH_VOL.value: 1.5,
        },
        "volatility_regime": {
            Regime.LOW_VOL.value: 0.5,
            Regime.MEDIUM_VOL.value: 1.0,
            Regime.HIGH_VOL.value: 1.8,
        },
    }

    def get_weight(self, module: str, regime: Regime) -> float:
        weights = self.DEFAULT_WEIGHTS.get(module, {})
        return weights.get(regime.value, 1.0)

    def apply_weights(
        self, signals: list[RawSignal], regime: RegimeState
    ) -> list[RawSignal]:
        """Apply regime-dependent weights to normalized signal strengths."""
        for sig in signals:
            w = self.get_weight(sig.module, regime.regime)
            # Adjust strength toward/away from 0.5 based on weight
            sig.normalized_strength = 0.5 + (sig.normalized_strength - 0.5) * w
            sig.normalized_strength = float(np.clip(sig.normalized_strength, 0.0, 1.0))
            sig.regime = regime.regime
        return signals


class LinearEnsemble:
    """
    Simple weighted average ensemble.
    Weights derived from historical Sharpe ratios of each module.
    """

    def __init__(self, module_weights: dict[str, float] | None = None):
        self.module_weights = module_weights or {
            "information_lead_lag": 1.0,
            "behavioral_bias": 1.2,
            "microstructure": 1.5,
            "cross_market_arb": 2.0,  # Highest weight — most mechanical
            "flow_analysis": 1.3,
            "volatility_regime": 0.8,
        }

    def blend(self, signals: list[RawSignal]) -> Optional[BlendedSignal]:
        """Blend signals from the same market into a single output."""
        if not signals:
            return None

        # Group by direction
        long_signals = [s for s in signals if s.direction == "LONG"]
        short_signals = [s for s in signals if s.direction == "SHORT"]

        # Weighted strengths
        def _weighted_strength(sigs: list[RawSignal]) -> float:
            if not sigs:
                return 0.0
            total_w = sum(self.module_weights.get(s.module, 1.0) for s in sigs)
            if total_w <= 0:
                return 0.0
            return sum(
                s.normalized_strength * self.module_weights.get(s.module, 1.0)
                for s in sigs
            ) / total_w

        long_score = _weighted_strength(long_signals)
        short_score = _weighted_strength(short_signals)

        direction = "LONG" if long_score >= short_score else "SHORT"
        final_score = long_score if direction == "LONG" else short_score

        # Aggregate horizon (weighted average)
        all_signals = long_signals + short_signals
        weights = [self.module_weights.get(s.module, 1.0) for s in all_signals]
        total_w = sum(weights)
        avg_horizon = sum(s.horizon_hours * w for s, w in zip(all_signals, weights)) / max(total_w, 1)
        avg_edge = sum(s.expected_edge_bps * w for s, w in zip(all_signals, weights)) / max(total_w, 1)

        market_id = signals[0].market_id
        token_id = signals[0].token_id
        ts = max(s.timestamp for s in signals)
        regime = signals[0].regime

        settings = get_settings()
        min_strength = settings.signal_engine.min_signal_strength

        return BlendedSignal(
            market_id=market_id,
            token_id=token_id,
            timestamp=ts,
            direction=direction,
            strength=final_score,
            expected_edge_bps=avg_edge,
            horizon_hours=avg_horizon,
            contributing_modules=list({s.module for s in all_signals}),
            module_weights={m: self.module_weights.get(m, 1.0) for m in self.module_weights},
            regime=regime,
            is_actionable=final_score >= min_strength and avg_edge >= 30,
        )


class GradientBoostingEnsemble:
    """
    LightGBM-based meta-model that learns optimal signal blending
    from historical signal performance.

    Features: normalized_strength × module, regime, horizon
    Target: was_correct (did signal lead to profit?)
    """

    def __init__(self):
        self.model = None
        self.is_fitted = False
        self.feature_cols: list[str] = []

    def build_training_features(
        self,
        signals_df: pd.DataFrame,
        outcomes_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build feature matrix for meta-model training.

        signals_df: historical signals with module, direction, strength columns
        outcomes_df: actual trade P&L for each signal
        """
        merged = signals_df.merge(
            outcomes_df[["signal_id", "net_pnl_bps", "was_correct"]],
            on="signal_id", how="inner",
        )

        # Pivot module strengths
        pivot = merged.pivot_table(
            index="signal_id",
            columns="module",
            values="normalized_strength",
            aggfunc="mean",
        ).fillna(0.5)

        # Add meta features
        pivot["regime_encoded"] = merged.groupby("signal_id")["regime"].first().map({
            r.value: i for i, r in enumerate(Regime)
        }).fillna(0)
        pivot["horizon_hours"] = merged.groupby("signal_id")["horizon_hours"].mean()
        pivot["n_agreeing_modules"] = (merged.groupby("signal_id")["module"].nunique())

        self.feature_cols = list(pivot.columns)
        return pivot

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GradientBoostingEnsemble":
        try:
            import lightgbm as lgb
            self.model = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                num_leaves=16,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
            )
            self.model.fit(X, y)
            self.is_fitted = True
            logger.info("LightGBM meta-model fitted")
        except ImportError:
            logger.warning("LightGBM not available, falling back to linear ensemble")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            return np.full(len(X), 0.5)
        return self.model.predict_proba(X[self.feature_cols].fillna(0.5))[:, 1]


class SignalEngine:
    """
    Main signal engine that coordinates all modules and produces
    final actionable signals.

    Usage:
        engine = SignalEngine()
        engine.register_module("behavioral_bias", behavioral_signal_fn)
        engine.register_module("microstructure", microstructure_signal_fn)

        signals = engine.generate(market_data)
    """

    def __init__(self):
        settings = get_settings()
        self.ensemble_method = settings.signal_engine.ensemble_method
        self.decay_halflife = settings.signal_engine.signal_decay_halflife_hours
        self.normalizer = SignalNormalizer()
        self.regime_weighter = RegimeWeighter()
        self.linear_ensemble = LinearEnsemble()
        self.gb_ensemble = GradientBoostingEnsemble()
        self._modules: dict[str, Any] = {}
        self._current_regime: Optional[RegimeState] = None

    def register_module(self, name: str, signal_fn: Any) -> None:
        """Register a signal-generating function."""
        self._modules[name] = signal_fn
        logger.info(f"Module registered: {name}")

    def set_regime(self, regime_state: RegimeState) -> None:
        """Update current regime state (call after HMM detection)."""
        self._current_regime = regime_state
        logger.debug(f"Regime updated: {regime_state.regime.value}")

    def generate(
        self,
        market_data: dict[str, pd.DataFrame],
        markets: list[str],
    ) -> list[BlendedSignal]:
        """
        Generate signals for all markets.

        Parameters
        ----------
        market_data : dict of module_name → data_for_that_module
        markets : list of market_ids to process
        """
        all_raw: dict[str, list[RawSignal]] = {m: [] for m in markets}

        # Collect raw signals from each registered module
        for module_name, signal_fn in self._modules.items():
            try:
                raw_signals = signal_fn(market_data.get(module_name, pd.DataFrame()))
                for sig in raw_signals:
                    sig.normalized_strength = self.normalizer.normalize(
                        module_name, sig.raw_strength
                    )
                    if sig.market_id in all_raw:
                        all_raw[sig.market_id].append(sig)
            except Exception as e:
                logger.error(f"Module {module_name} error: {e}")

        # Apply regime weighting
        if self._current_regime:
            for market_id in all_raw:
                all_raw[market_id] = self.regime_weighter.apply_weights(
                    all_raw[market_id], self._current_regime
                )

        # Blend signals per market
        output_signals = []
        for market_id, raw_sigs in all_raw.items():
            if not raw_sigs:
                continue
            blended = self.linear_ensemble.blend(raw_sigs)
            if blended and blended.is_actionable:
                output_signals.append(blended)
                logger.info(
                    f"Signal: {blended.market_id[:20]} | "
                    f"{blended.direction} | "
                    f"strength={blended.strength:.3f} | "
                    f"edge={blended.expected_edge_bps:.0f}bps | "
                    f"modules={blended.contributing_modules}"
                )

        return sorted(output_signals, key=lambda s: s.strength, reverse=True)

    def to_signal_df(self, signals: list[BlendedSignal]) -> pd.DataFrame:
        """Convert signals list to DataFrame for database storage."""
        records = []
        for s in signals:
            records.append({
                "market_id": s.market_id,
                "token_id": s.token_id,
                "timestamp": s.timestamp.isoformat(),
                "direction": s.direction,
                "strength": s.strength,
                "expected_edge_bps": s.expected_edge_bps,
                "horizon_hours": s.horizon_hours,
                "module": ",".join(s.contributing_modules),
                "signal_type": "blended",
                "features": json.dumps({
                    "regime": s.regime.value if s.regime else None,
                    "module_weights": s.module_weights,
                }),
            })
        return pd.DataFrame(records)

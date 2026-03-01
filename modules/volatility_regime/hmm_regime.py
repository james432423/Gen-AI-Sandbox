"""
Volatility & Regime Module.

Identifies market regimes and volatility patterns using:
  1. Hidden Markov Models (HMM) for regime detection
  2. GARCH for volatility clustering and forecasting
  3. Event-time compression patterns
  4. Gamma exposure estimation (probability-weighted delta)

Key insight: Prediction markets have distinct volatility regimes:
  - Low: distant from resolution, low information flow
  - Medium: active debate, episodic news
  - High: approaching resolution or major event (volatility compression)

Regime-appropriate position sizing and signal weighting is critical.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy import stats

from polyquant.logging_config import get_logger

logger = get_logger(__name__)


class Regime(Enum):
    """Market volatility regime labels."""
    LOW_VOL = "low_volatility"
    MEDIUM_VOL = "medium_volatility"
    HIGH_VOL = "high_volatility"
    TRENDING = "trending"
    MEAN_REVERTING = "mean_reverting"


@dataclass
class RegimeState:
    """Current regime detection result."""
    regime: Regime
    state_id: int                      # HMM state index
    state_probability: float           # P(current state)
    state_probabilities: dict[int, float]  # All state probabilities
    duration_hours: float              # Estimated duration in current regime
    vol_estimate: float                # Current volatility estimate
    regime_entropy: float              # Uncertainty in regime classification


@dataclass
class GARCHResult:
    """GARCH volatility model results."""
    omega: float
    alpha: float
    beta: float
    current_variance: float
    current_vol: float
    forecast_1h: float
    forecast_24h: float
    persistence: float                 # alpha + beta (near 1 = high persistence)
    log_likelihood: float


class HMMRegimeDetector:
    """
    Hidden Markov Model regime detector for prediction market prices.

    States correspond to distinct volatility/drift regimes.
    Emission distribution: Gaussian on log-returns.

    Transition matrix reveals how long regimes persist and
    how likely regime switches are.
    """

    def __init__(
        self,
        n_states: int = 3,
        n_iter: int = 200,
        random_state: int = 42,
        min_obs: int = 100,
    ):
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state
        self.min_obs = min_obs
        self.model: Optional[GaussianHMM] = None
        self.regime_labels: dict[int, Regime] = {}
        self.is_fitted = False
        self.state_means: Optional[np.ndarray] = None
        self.state_vars: Optional[np.ndarray] = None

    def _prepare_features(self, price_series: pd.Series) -> np.ndarray:
        """
        Build feature matrix from price series.

        Features:
          - Log return
          - Absolute return (volatility proxy)
          - 5-period rolling std (regime-level vol)
        """
        returns = np.log(price_series / price_series.shift(1)).dropna()
        abs_returns = returns.abs()
        roll_std = returns.rolling(5, min_periods=3).std().dropna()

        # Align
        n = min(len(returns), len(roll_std))
        X = np.column_stack([
            returns.values[-n:],
            abs_returns.values[-n:],
            roll_std.values[-n:],
        ])
        return X

    def fit(self, price_series: pd.Series) -> "HMMRegimeDetector":
        """Fit HMM on price series."""
        if len(price_series) < self.min_obs:
            logger.warning(f"HMM: insufficient data ({len(price_series)} < {self.min_obs})")
            return self

        X = self._prepare_features(price_series)

        self.model = GaussianHMM(
            n_components=self.n_states,
            covariance_type="full",
            n_iter=self.n_iter,
            random_state=self.random_state,
            tol=1e-4,
        )

        try:
            self.model.fit(X)
            self.is_fitted = True
            self.state_means = self.model.means_[:, 0]  # Return component
            self.state_vars = np.array([
                np.sqrt(self.model.covars_[i][0, 0]) for i in range(self.n_states)
            ])
            self._label_states()
            logger.info(
                f"HMM fitted: {self.n_states} states, "
                f"log_likelihood={self.model.score(X):.2f}"
            )
        except Exception as e:
            logger.error(f"HMM fit error: {e}")

        return self

    def _label_states(self) -> None:
        """Assign Regime enum labels based on volatility ordering."""
        if not self.is_fitted or self.state_vars is None:
            return

        # Sort states by volatility (ascending)
        sorted_states = sorted(enumerate(self.state_vars), key=lambda x: x[1])

        if self.n_states == 2:
            self.regime_labels = {
                sorted_states[0][0]: Regime.LOW_VOL,
                sorted_states[1][0]: Regime.HIGH_VOL,
            }
        elif self.n_states == 3:
            self.regime_labels = {
                sorted_states[0][0]: Regime.LOW_VOL,
                sorted_states[1][0]: Regime.MEDIUM_VOL,
                sorted_states[2][0]: Regime.HIGH_VOL,
            }
        else:
            for i, (state_id, _) in enumerate(sorted_states):
                if i == 0:
                    self.regime_labels[state_id] = Regime.LOW_VOL
                elif i == len(sorted_states) - 1:
                    self.regime_labels[state_id] = Regime.HIGH_VOL
                else:
                    self.regime_labels[state_id] = Regime.MEDIUM_VOL

    def predict_states(self, price_series: pd.Series) -> pd.Series:
        """Predict regime state at each time step."""
        if not self.is_fitted:
            return pd.Series(dtype=int)

        X = self._prepare_features(price_series)
        states = self.model.predict(X)
        return pd.Series(states, index=price_series.index[1:], name="regime_state")

    def predict_state_probabilities(self, price_series: pd.Series) -> pd.DataFrame:
        """Return smoothed state probability matrix (T × n_states)."""
        if not self.is_fitted:
            return pd.DataFrame()

        X = self._prepare_features(price_series)
        posteriors = self.model.predict_proba(X)
        # Use tail of price_series index to match actual feature rows (rolling drops leading NaNs)
        idx = price_series.index[-len(X):]
        df = pd.DataFrame(
            posteriors,
            columns=[f"state_{i}" for i in range(self.n_states)],
            index=idx,
        )
        return df

    def get_current_regime(self, price_series: pd.Series) -> RegimeState:
        """Compute current regime state from most recent data."""
        if not self.is_fitted:
            return RegimeState(
                regime=Regime.MEDIUM_VOL,
                state_id=0,
                state_probability=0.33,
                state_probabilities={},
                duration_hours=0.0,
                vol_estimate=0.0,
                regime_entropy=np.log(self.n_states),
            )

        posteriors = self.predict_state_probabilities(price_series)
        if posteriors.empty:
            return RegimeState(
                regime=Regime.MEDIUM_VOL, state_id=0, state_probability=0.33,
                state_probabilities={}, duration_hours=0.0, vol_estimate=0.0,
                regime_entropy=np.log(self.n_states),
            )

        latest_probs = posteriors.iloc[-1].values
        current_state = int(np.argmax(latest_probs))
        current_prob = float(latest_probs[current_state])

        # Regime duration: count consecutive same-state periods
        states = self.model.predict(self._prepare_features(price_series))
        duration = 1
        for s in reversed(states[:-1]):
            if s == current_state:
                duration += 1
            else:
                break

        # Entropy
        p = latest_probs + 1e-10
        entropy = float(-np.sum(p * np.log(p)))

        return RegimeState(
            regime=self.regime_labels.get(current_state, Regime.MEDIUM_VOL),
            state_id=current_state,
            state_probability=current_prob,
            state_probabilities={i: float(latest_probs[i]) for i in range(self.n_states)},
            duration_hours=float(duration),
            vol_estimate=float(self.state_vars[current_state]) if self.state_vars is not None else 0.0,
            regime_entropy=entropy,
        )

    def get_transition_matrix(self) -> pd.DataFrame:
        """Return transition matrix as labeled DataFrame."""
        if not self.is_fitted:
            return pd.DataFrame()
        labels = [
            self.regime_labels.get(i, Regime.MEDIUM_VOL).value
            for i in range(self.n_states)
        ]
        return pd.DataFrame(
            self.model.transmat_,
            index=labels,
            columns=labels,
        )


class GARCHVolatilityModel:
    """
    GARCH(1,1) model for volatility clustering and forecasting.

    Prediction market returns show clear GARCH effects:
    - Quiet periods → sudden volatility bursts
    - Volatility clusters → persistence

    Uses arch library for maximum likelihood estimation.
    """

    def __init__(self, p: int = 1, q: int = 1):
        self.p = p
        self.q = q
        self.result = None
        self.is_fitted = False

    def fit(self, returns: pd.Series) -> "GARCHVolatilityModel":
        """Fit GARCH(p,q) on return series."""
        try:
            from arch import arch_model

            # Scale returns to percentage for numerical stability
            scaled = returns.dropna() * 100

            am = arch_model(scaled, vol="Garch", p=self.p, q=self.q, dist="Normal")
            self.result = am.fit(disp="off", show_warning=False)
            self.is_fitted = True

            params = self.result.params
            omega = float(params.get("omega", 0))
            alpha = float(params.get("alpha[1]", 0))
            beta = float(params.get("beta[1]", 0))

            logger.info(
                f"GARCH({self.p},{self.q}): omega={omega:.4f}, "
                f"alpha={alpha:.4f}, beta={beta:.4f}, "
                f"persistence={alpha+beta:.4f}"
            )
        except ImportError:
            logger.warning("arch package not installed, GARCH unavailable")
        except Exception as e:
            logger.error(f"GARCH fit error: {e}")

        return self

    def forecast(self, horizon: int = 24) -> GARCHResult:
        """Compute volatility forecast."""
        if not self.is_fitted or self.result is None:
            return GARCHResult(
                omega=0, alpha=0, beta=0, current_variance=0,
                current_vol=0, forecast_1h=0, forecast_24h=0,
                persistence=0, log_likelihood=0,
            )

        try:
            params = self.result.params
            omega = float(params.get("omega", 0))
            alpha = float(params.get("alpha[1]", 0))
            beta = float(params.get("beta[1]", 0))

            # Volatility forecast
            fc = self.result.forecast(horizon=horizon, reindex=False)
            variance_forecast = fc.variance.values[-1]

            current_var = float(variance_forecast[0]) / 10_000  # Rescale
            forecast_24h = float(variance_forecast[-1]) / 10_000

            return GARCHResult(
                omega=omega,
                alpha=alpha,
                beta=beta,
                current_variance=current_var,
                current_vol=np.sqrt(current_var),
                forecast_1h=np.sqrt(float(variance_forecast[min(1, horizon-1)]) / 10_000),
                forecast_24h=np.sqrt(forecast_24h),
                persistence=alpha + beta,
                log_likelihood=float(self.result.loglikelihood),
            )
        except Exception as e:
            logger.error(f"GARCH forecast error: {e}")
            return GARCHResult(
                omega=0, alpha=0, beta=0, current_variance=0,
                current_vol=0, forecast_1h=0, forecast_24h=0,
                persistence=0, log_likelihood=0,
            )


class EventTimeCompressor:
    """
    Analyzes how prediction markets behave as they approach event resolution.

    Key patterns:
      - Volatility compresses as probabilities converge to 0 or 1
      - Gamma (∂²P/∂²price) peaks for markets near 50%
      - Volume spikes near resolution
      - Round-trip time to mean decreases in final hours
    """

    def analyze_time_to_resolution(
        self,
        snapshots: pd.DataFrame,
        resolution_time: pd.Timestamp,
    ) -> pd.DataFrame:
        """
        Compute statistics as a function of time-to-resolution.

        Returns: DataFrame indexed by hours-to-resolution with:
          - volatility, volume, spread, gamma_proxy
        """
        snaps = snapshots.copy()
        snaps.index = pd.to_datetime(snaps.get("timestamp", snaps.index))
        snaps["hours_to_resolution"] = (
            resolution_time - snaps.index
        ).total_seconds() / 3600
        snaps = snaps[snaps["hours_to_resolution"] > 0].copy()

        # Time bins
        bins = [0, 1, 2, 4, 8, 24, 48, 96, 168, 336, float("inf")]
        labels = ["0-1h", "1-2h", "2-4h", "4-8h", "8-24h",
                  "1-2d", "2-4d", "4-7d", "7-14d", "14d+"]
        snaps["time_bin"] = pd.cut(
            snaps["hours_to_resolution"], bins=bins, labels=labels, right=True
        )

        returns = snaps["price"].pct_change()
        snaps["return"] = returns

        result = snaps.groupby("time_bin", observed=True).agg(
            volatility=("return", "std"),
            mean_price=("price", "mean"),
            volume_usd=("volume_usd", "sum"),
            spread=("spread", "mean") if "spread" in snaps.columns else ("price", "count"),
            n_obs=("price", "count"),
        )

        # Gamma proxy: d²P/dp² ≈ 1/(p*(1-p)) — peaks near p=0.5
        result["gamma_proxy"] = 1 / (result["mean_price"] * (1 - result["mean_price"]) + 1e-6)
        result["vol_annualized"] = result["volatility"] * np.sqrt(365 * 24)

        return result

    def detect_vol_compression(
        self,
        price_series: pd.Series,
        resolution_time: pd.Timestamp,
        threshold_hours: int = 24,
    ) -> dict:
        """
        Detect if volatility is compressing as resolution approaches.
        If yes, position sizing should decrease (less edge).
        """
        price_series = price_series.copy()
        price_series.index = pd.to_datetime(price_series.index)

        now = price_series.index[-1]
        hours_left = (resolution_time - now).total_seconds() / 3600

        # Compare recent vol to historical vol
        recent = price_series.last("24h")
        historical = price_series.iloc[:-24]

        recent_vol = recent.pct_change().std() * np.sqrt(365 * 24)
        hist_vol = historical.pct_change().std() * np.sqrt(365 * 24)

        is_compressing = recent_vol < hist_vol * 0.7 and hours_left < threshold_hours

        return {
            "hours_to_resolution": hours_left,
            "recent_vol": float(recent_vol),
            "historical_vol": float(hist_vol),
            "vol_ratio": float(recent_vol / (hist_vol + 1e-10)),
            "is_compressing": is_compressing,
            "recommendation": "REDUCE_SIZING" if is_compressing else "NORMAL",
        }

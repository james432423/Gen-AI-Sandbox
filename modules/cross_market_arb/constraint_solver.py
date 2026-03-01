"""
Cross-Market Arbitrage Module.

Detects logical inconsistencies between related prediction markets using:
  1. Probability arithmetic constraints
  2. Conditional probability relationships
  3. Portfolio-level no-arbitrage conditions
  4. Cross-venue price discrepancies (Polymarket vs Kalshi vs Metaculus)

Examples:
  - P(A wins primary) × P(A wins general | A wins primary) ≈ P(A wins presidency)
  - P(outcome A) + P(outcome B) + P(outcome C) ≈ 1 for exhaustive alternatives
  - P(X) > P(X and Y) always (subset constraint)
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from polyquant.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class MarketNode:
    """A single prediction market probability."""
    market_id: str
    description: str
    probability: float              # Current market price (0–1)
    liquidity_usd: float = 0.0
    volume_usd: float = 0.0
    token_id: str = ""


@dataclass
class Constraint:
    """A logical constraint between market probabilities."""
    constraint_type: str           # "SUM_TO_ONE", "SUBSET", "CONDITIONAL", "CROSS_VENUE"
    market_ids: list[str]
    relationship: str              # Mathematical relationship description
    expected_value: float          # What the constraint implies (RHS)
    tolerance: float = 0.02        # Allowable deviation (2%)

    @property
    def is_violated(self) -> bool:
        return self.violation_magnitude > self.tolerance

    violation_magnitude: float = 0.0
    implied_edge_bps: float = 0.0


@dataclass
class MispricingOpportunity:
    """A detected mispricing across related markets."""
    opportunity_id: str
    constraint: Constraint
    markets: list[MarketNode]
    direction: str                 # Which market(s) are mispriced and in which direction
    edge_bps: float                # Expected edge in basis points
    confidence: float              # 0–1
    trades: list[dict]             # List of suggested trades
    max_capacity_usd: float        # Limited by smallest market's liquidity
    notes: str = ""


class ProbabilityConstraintSolver:
    """
    Detects probability arbitrage opportunities across related prediction markets.

    Supports constraint types:
      - Exhaustive: P(A) + P(B) + ... = 1 (mutually exclusive, exhaustive)
      - Subset: P(A and B) <= P(A) and P(A and B) <= P(B)
      - Conditional: P(A) = P(A|B) * P(B) + P(A|not B) * P(not B)
      - Implication: If A implies B, P(A) <= P(B)
    """

    def __init__(self, tolerance: float = 0.02, min_edge_bps: float = 50.0):
        self.tolerance = tolerance
        self.min_edge_bps = min_edge_bps

    def check_exhaustive_constraint(
        self,
        markets: list[MarketNode],
    ) -> Optional[Constraint]:
        """
        Check if mutually exclusive outcomes sum to 1.
        Example: P(candidate A wins) + P(candidate B wins) + P(candidate C wins)

        If sum ≠ 1, there's either an arb or a missing outcome.
        """
        total = sum(m.probability for m in markets)
        violation = abs(total - 1.0)
        edge_bps = violation * 10_000

        c = Constraint(
            constraint_type="SUM_TO_ONE",
            market_ids=[m.market_id for m in markets],
            relationship=f"sum({[m.market_id for m in markets]}) = 1.0",
            expected_value=1.0,
            tolerance=self.tolerance,
            violation_magnitude=violation,
            implied_edge_bps=edge_bps,
        )
        return c if violation > self.tolerance else None

    def check_subset_constraint(
        self,
        superset: MarketNode,
        subset: MarketNode,
    ) -> Optional[Constraint]:
        """
        P(subset) <= P(superset) always.

        Example: P(Trump wins GOP primary AND wins general) <= P(Trump wins GOP primary)
        """
        violation = max(0.0, subset.probability - superset.probability)
        edge_bps = violation * 10_000

        if violation > self.tolerance:
            return Constraint(
                constraint_type="SUBSET",
                market_ids=[superset.market_id, subset.market_id],
                relationship=f"P({subset.market_id}) <= P({superset.market_id})",
                expected_value=0.0,
                tolerance=self.tolerance,
                violation_magnitude=violation,
                implied_edge_bps=edge_bps,
            )
        return None

    def check_conditional_consistency(
        self,
        p_a: MarketNode,
        p_b_given_a: MarketNode,
        p_ab: MarketNode,
    ) -> Optional[Constraint]:
        """
        Bayes theorem constraint: P(A and B) = P(B|A) * P(A)

        Example:
          p_a  = P(candidate wins primary)
          p_b_given_a = P(candidate wins general | wins primary)
          p_ab = P(candidate wins presidency)

        Implied: P(presidency) ≈ P(primary) × P(general|primary)
        """
        implied_p_ab = p_a.probability * p_b_given_a.probability
        violation = abs(p_ab.probability - implied_p_ab)
        edge_bps = violation * 10_000

        if violation > self.tolerance:
            return Constraint(
                constraint_type="CONDITIONAL",
                market_ids=[p_a.market_id, p_b_given_a.market_id, p_ab.market_id],
                relationship=(
                    f"P({p_ab.market_id}) = "
                    f"P({p_a.market_id}) × P({p_b_given_a.market_id})"
                ),
                expected_value=implied_p_ab,
                tolerance=self.tolerance,
                violation_magnitude=violation,
                implied_edge_bps=edge_bps,
            )
        return None

    def scan_all_constraints(
        self,
        markets: list[MarketNode],
        market_groups: list[list[str]] | None = None,
    ) -> list[Constraint]:
        """
        Scan a collection of markets for all detectable constraint violations.

        Parameters
        ----------
        markets : list of MarketNode
        market_groups : optional pre-defined groups for exhaustive constraints
        """
        market_map = {m.market_id: m for m in markets}
        violations = []

        # Check exhaustive groups if provided
        if market_groups:
            for group in market_groups:
                group_markets = [market_map[mid] for mid in group if mid in market_map]
                if len(group_markets) >= 2:
                    c = self.check_exhaustive_constraint(group_markets)
                    if c:
                        violations.append(c)

        # Check pairwise subset violations
        for m1, m2 in itertools.combinations(markets, 2):
            # Heuristic: if descriptions overlap, check subset
            c = self.check_subset_constraint(m1, m2)
            if c:
                violations.append(c)

        logger.info(
            f"Scanned {len(markets)} markets, found {len(violations)} constraint violations"
        )
        return sorted(violations, key=lambda c: c.implied_edge_bps, reverse=True)


class MispricingScanner:
    """
    High-level scanner that identifies actionable mispricings.

    Converts constraint violations into specific trading opportunities.
    """

    def __init__(
        self,
        solver: Optional[ProbabilityConstraintSolver] = None,
        min_edge_bps: float = 50.0,
        min_liquidity_usd: float = 5_000.0,
    ):
        self.solver = solver or ProbabilityConstraintSolver(min_edge_bps=min_edge_bps)
        self.min_edge_bps = min_edge_bps
        self.min_liquidity = min_liquidity_usd

    def scan(
        self,
        markets: list[MarketNode],
        market_groups: list[list[str]] | None = None,
    ) -> list[MispricingOpportunity]:
        """Find all actionable mispricing opportunities."""
        violations = self.solver.scan_all_constraints(markets, market_groups)
        market_map = {m.market_id: m for m in markets}
        opportunities = []

        for constraint in violations:
            if constraint.implied_edge_bps < self.min_edge_bps:
                continue

            affected_markets = [
                market_map[mid]
                for mid in constraint.market_ids
                if mid in market_map
            ]

            # Check liquidity
            min_liq = min(m.liquidity_usd for m in affected_markets) if affected_markets else 0.0
            if min_liq < self.min_liquidity:
                continue

            # Build trade recommendations
            trades = self._build_trades(constraint, affected_markets)
            if not trades:
                continue

            opp = MispricingOpportunity(
                opportunity_id=f"arb_{constraint.constraint_type}_{hash(str(constraint.market_ids)) % 10000:04d}",
                constraint=constraint,
                markets=affected_markets,
                direction=self._classify_direction(constraint, affected_markets),
                edge_bps=constraint.implied_edge_bps,
                confidence=min(1.0, constraint.implied_edge_bps / 500),
                trades=trades,
                max_capacity_usd=min_liq * 0.1,  # Risk 10% of available liquidity
                notes=constraint.relationship,
            )
            opportunities.append(opp)
            logger.info(
                f"Mispricing: {opp.opportunity_id} | edge={opp.edge_bps:.0f}bps | "
                f"capacity=${opp.max_capacity_usd:,.0f}"
            )

        return sorted(opportunities, key=lambda o: o.edge_bps, reverse=True)

    def _build_trades(
        self,
        constraint: Constraint,
        markets: list[MarketNode],
    ) -> list[dict]:
        """Generate trade suggestions to capture the arbitrage."""
        trades = []

        if constraint.constraint_type == "SUM_TO_ONE":
            total = sum(m.probability for m in markets)
            if total > 1.0 + constraint.tolerance:
                # Overpriced: short all (or short the most overpriced)
                for m in sorted(markets, key=lambda x: x.probability, reverse=True)[:2]:
                    trades.append({
                        "market_id": m.market_id,
                        "action": "SHORT",
                        "current_price": m.probability,
                        "target_price": m.probability / total,
                        "reason": "Exhaustive sum > 1, overpriced",
                    })
            elif total < 1.0 - constraint.tolerance:
                # Underpriced: long all
                for m in sorted(markets, key=lambda x: x.probability)[:2]:
                    trades.append({
                        "market_id": m.market_id,
                        "action": "LONG",
                        "current_price": m.probability,
                        "target_price": m.probability / total,
                        "reason": "Exhaustive sum < 1, underpriced",
                    })

        elif constraint.constraint_type == "SUBSET":
            # Short subset (overpriced relative to superset)
            if len(markets) >= 2:
                superset, subset = markets[0], markets[1]
                if subset.probability > superset.probability:
                    trades.append({
                        "market_id": subset.market_id,
                        "action": "SHORT",
                        "current_price": subset.probability,
                        "target_price": superset.probability - self.solver.tolerance,
                        "reason": "Subset probability > superset",
                    })

        elif constraint.constraint_type == "CONDITIONAL":
            # Buy/sell the joint market
            if len(markets) >= 3:
                p_a, _, p_ab = markets[0], markets[1], markets[2]
                if p_ab.probability > constraint.expected_value + constraint.tolerance:
                    trades.append({
                        "market_id": p_ab.market_id,
                        "action": "SHORT",
                        "current_price": p_ab.probability,
                        "target_price": constraint.expected_value,
                        "reason": "Joint probability too high vs conditionals",
                    })
                else:
                    trades.append({
                        "market_id": p_ab.market_id,
                        "action": "LONG",
                        "current_price": p_ab.probability,
                        "target_price": constraint.expected_value,
                        "reason": "Joint probability too low vs conditionals",
                    })

        return trades

    def _classify_direction(
        self, constraint: Constraint, markets: list[MarketNode]
    ) -> str:
        if not markets:
            return "UNKNOWN"
        if constraint.constraint_type == "SUM_TO_ONE":
            total = sum(m.probability for m in markets)
            return "SELL_ALL" if total > 1.0 else "BUY_ALL"
        return "MIXED"


class CrossVenueArbitrage:
    """
    Detect price discrepancies for the same event across different venues.
    e.g., Polymarket vs Kalshi vs Metaculus.
    """

    def __init__(self, min_edge_bps: float = 30.0):
        self.min_edge_bps = min_edge_bps

    def find_cross_venue_edges(
        self,
        polymarket_prices: dict[str, float],  # event_key → probability
        kalshi_prices: dict[str, float],
        metaculus_prices: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """
        Compare prices for matched events across venues.

        Returns DataFrame with detected discrepancies.
        """
        all_keys = set(polymarket_prices) & set(kalshi_prices)
        if metaculus_prices:
            all_keys &= set(metaculus_prices)

        records = []
        for key in all_keys:
            pm = polymarket_prices[key]
            ks = kalshi_prices[key]
            me = metaculus_prices.get(key) if metaculus_prices else None

            edge_pm_ks = abs(pm - ks) * 10_000

            if edge_pm_ks >= self.min_edge_bps:
                records.append({
                    "event_key": key,
                    "polymarket_price": pm,
                    "kalshi_price": ks,
                    "metaculus_price": me,
                    "pm_ks_edge_bps": edge_pm_ks,
                    "direction": "BUY_PM_SELL_KS" if pm < ks else "SELL_PM_BUY_KS",
                    "confidence": min(1.0, edge_pm_ks / 500),
                })

        df = pd.DataFrame(records)
        if not df.empty:
            df = df.sort_values("pm_ks_edge_bps", ascending=False)
        return df

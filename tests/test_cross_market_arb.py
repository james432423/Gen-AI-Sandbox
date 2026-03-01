"""Tests for cross-market arbitrage module."""

import numpy as np
import pandas as pd
import pytest

from modules.cross_market_arb.constraint_solver import (
    Constraint,
    CrossVenueArbitrage,
    MarketNode,
    MispricingScanner,
    ProbabilityConstraintSolver,
)


@pytest.fixture
def solver():
    return ProbabilityConstraintSolver(tolerance=0.02, min_edge_bps=50)


@pytest.fixture
def election_markets():
    return [
        MarketNode("cand_a", "Candidate A wins", 0.52, liquidity_usd=100_000),
        MarketNode("cand_b", "Candidate B wins", 0.43, liquidity_usd=90_000),
        MarketNode("cand_c", "Candidate C wins", 0.12, liquidity_usd=20_000),  # Sum = 1.07 → violation
    ]


class TestProbabilityConstraintSolver:
    def test_exhaustive_detects_violation(self, solver, election_markets):
        c = solver.check_exhaustive_constraint(election_markets)
        assert c is not None
        assert c.violation_magnitude > 0.02

    def test_exhaustive_no_violation_when_sum_1(self, solver):
        markets = [
            MarketNode("a", "A wins", 0.50, 50_000),
            MarketNode("b", "B wins", 0.40, 50_000),
            MarketNode("c", "C wins", 0.10, 50_000),
        ]
        c = solver.check_exhaustive_constraint(markets)
        assert c is None  # Sum = 1.0, no violation

    def test_subset_detects_violation(self, solver):
        superset = MarketNode("primary", "Wins primary", 0.65, 100_000)
        subset = MarketNode("both", "Wins primary AND general", 0.72, 80_000)  # > superset!
        c = solver.check_subset_constraint(superset, subset)
        assert c is not None
        assert c.implied_edge_bps > 50

    def test_subset_no_violation(self, solver):
        superset = MarketNode("primary", "Wins primary", 0.80, 100_000)
        subset = MarketNode("both", "Wins primary AND general", 0.60, 80_000)
        c = solver.check_subset_constraint(superset, subset)
        assert c is None

    def test_conditional_detects_violation(self, solver):
        p_a = MarketNode("primary", "Wins primary", 0.65, 100_000)
        p_b_given_a = MarketNode("gen_given_prim", "Wins general|primary", 0.72, 90_000)
        implied = 0.65 * 0.72  # = 0.468
        p_ab = MarketNode("presidency", "Wins presidency", 0.58, 200_000)  # Much higher
        c = solver.check_conditional_consistency(p_a, p_b_given_a, p_ab)
        assert c is not None

    def test_scan_all_constraints(self, solver, election_markets):
        violations = solver.scan_all_constraints(election_markets)
        assert isinstance(violations, list)


class TestMispricingScanner:
    def test_scan_returns_opportunities(self, election_markets):
        scanner = MispricingScanner(min_edge_bps=30, min_liquidity_usd=5_000)
        opps = scanner.scan(
            election_markets,
            market_groups=[["cand_a", "cand_b", "cand_c"]],
        )
        assert isinstance(opps, list)
        assert len(opps) > 0

    def test_opportunities_have_trades(self, election_markets):
        scanner = MispricingScanner(min_edge_bps=30, min_liquidity_usd=5_000)
        opps = scanner.scan(
            election_markets,
            market_groups=[["cand_a", "cand_b", "cand_c"]],
        )
        for opp in opps:
            assert isinstance(opp.trades, list)
            assert opp.edge_bps > 0

    def test_low_liquidity_filtered(self):
        markets = [
            MarketNode("a", "A", 0.55, liquidity_usd=100),   # Too illiquid
            MarketNode("b", "B", 0.55, liquidity_usd=100),
        ]
        scanner = MispricingScanner(min_edge_bps=10, min_liquidity_usd=50_000)
        opps = scanner.scan(markets)
        assert len(opps) == 0


class TestCrossVenueArbitrage:
    def test_finds_discrepancies(self):
        pm = {"event_a": 0.55, "event_b": 0.30}
        ks = {"event_a": 0.65, "event_b": 0.28}
        arb = CrossVenueArbitrage(min_edge_bps=20)
        result = arb.find_cross_venue_edges(pm, ks)
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 1
        assert "pm_ks_edge_bps" in result.columns

    def test_no_edge_when_prices_match(self):
        pm = {"event_x": 0.50}
        ks = {"event_x": 0.51}
        arb = CrossVenueArbitrage(min_edge_bps=200)  # High threshold
        result = arb.find_cross_venue_edges(pm, ks)
        assert result.empty

    def test_direction_correct(self):
        pm = {"ev": 0.40}
        ks = {"ev": 0.55}
        arb = CrossVenueArbitrage(min_edge_bps=10)
        result = arb.find_cross_venue_edges(pm, ks)
        assert not result.empty
        assert "BUY_PM_SELL_KS" in result["direction"].values

"""
Notebook 04: Cross-Market Arbitrage Research
=============================================
Tests structural constraints between related prediction markets.
Identifies logical inconsistencies that imply arbitrage opportunities.

Core cases studied:
  1. Exhaustive event probabilities summing to ≠ 1
  2. Conditional probability violations (Bayes theorem)
  3. Subset constraint violations (A AND B > A)
  4. Cross-venue discrepancies (Polymarket vs Kalshi)
"""

# %%
import sys
sys.path.insert(0, "..")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

plt.style.use("dark_background")

from modules.cross_market_arb.constraint_solver import (
    MarketNode, ProbabilityConstraintSolver, MispricingScanner, CrossVenueArbitrage
)

print("Cross-market arbitrage module loaded ✓")

# %% [markdown]
# ## 1. Exhaustive Constraint Violations
#
# For mutually exclusive, exhaustive outcomes: P(A) + P(B) + P(C) = 1
# If sum ≠ 1, the overpriced outcomes can be sold / underpriced bought.
#
# Real example: US Election markets
#   P(Trump wins) + P(Biden wins) + P(Someone else wins) should = 1
#   But market mechanics often push sum away from 1

# %%
def simulate_election_markets(seed: int = 42) -> list[MarketNode]:
    """Simulate a realistic election market with mispricing."""
    rng = np.random.default_rng(seed)

    # True probabilities (sum to 1)
    true_probs = [0.52, 0.38, 0.10]  # Candidate A, B, C

    # Market prices with noise and mispricing
    market_noise = rng.normal(0, 0.02, 3)
    # Additional systematic mispricing (liquidity-driven)
    misprice = np.array([0.02, 0.03, 0.04])  # Longshots overpriced

    market_probs = np.clip(true_probs + market_noise + misprice, 0.01, 0.98)

    return [
        MarketNode(f"candidate_{i}", f"Candidate {chr(65+i)} wins presidency",
                  float(p), liquidity_usd=rng.uniform(50000, 500000))
        for i, p in enumerate(market_probs)
    ]

markets = simulate_election_markets()
total = sum(m.probability for m in markets)
print("Election market example:")
for m in markets:
    print(f"  {m.description[:30]}: {m.probability:.3f}")
print(f"\n  SUM = {total:.3f} (deviation from 1: {(total-1)*100:.1f}%)")

# %%
solver = ProbabilityConstraintSolver(tolerance=0.01, min_edge_bps=50)

# Check exhaustive constraint
constraint = solver.check_exhaustive_constraint(markets)
if constraint:
    print(f"\n✓ Constraint violation detected!")
    print(f"  Violation: {constraint.violation_magnitude:.3f}")
    print(f"  Implied edge: {constraint.implied_edge_bps:.0f} bps")
    print(f"  Type: {constraint.constraint_type}")

# %%
# Simulate many market scenarios and scan for violations
print("\nSimulating 50 market scenarios...")
all_violations = []

for seed in range(50):
    scenario_markets = simulate_election_markets(seed)
    # Add varying degrees of mispricing
    for m in scenario_markets:
        m.probability += np.random.normal(0, 0.03)
        m.probability = float(np.clip(m.probability, 0.01, 0.98))

    constraint = solver.check_exhaustive_constraint(scenario_markets)
    if constraint:
        all_violations.append(constraint.implied_edge_bps)

print(f"Violations detected in {len(all_violations)}/50 scenarios ({len(all_violations)/50:.0%})")
if all_violations:
    print(f"Mean edge: {np.mean(all_violations):.0f} bps")
    print(f"Max edge: {np.max(all_violations):.0f} bps")

# %% [markdown]
# ## 2. Conditional Probability Violations (Bayes Theorem)
#
# If P(A wins primary) × P(A wins general | A wins primary) ≠ P(A wins presidency)
# → One of these markets is mispriced

# %%
def simulate_conditional_markets(p_primary: float = 0.65,
                                  p_gen_given_primary: float = 0.72,
                                  p_presidency_bias: float = 0.05) -> tuple:
    """
    Create conditional market scenario.

    Returns: (p_primary_market, p_gen_conditional_market, p_presidency_market)
    The presidency market has a specified bias.
    """
    rng = np.random.default_rng(123)

    implied_presidency = p_primary * p_gen_given_primary
    p_presidency_market = implied_presidency + p_presidency_bias

    primary = MarketNode("primary", "Candidate wins primary", p_primary, 100_000)
    conditional = MarketNode("conditional", "Candidate wins general (given primary)", p_gen_given_primary, 80_000)
    presidency = MarketNode("presidency", "Candidate wins presidency",
                            np.clip(p_presidency_market, 0.01, 0.98), 200_000)

    return primary, conditional, presidency

p_a, p_b_given_a, p_ab = simulate_conditional_markets(0.65, 0.72, p_presidency_bias=0.06)

implied = p_a.probability * p_b_given_a.probability
print(f"\nConditional arbitrage example:")
print(f"  P(wins primary) = {p_a.probability:.3f}")
print(f"  P(wins general | wins primary) = {p_b_given_a.probability:.3f}")
print(f"  Implied P(wins presidency) = {implied:.3f}")
print(f"  Market P(wins presidency) = {p_ab.probability:.3f}")
print(f"  Discrepancy = {(p_ab.probability - implied) * 100:.1f}%")
print(f"  Edge = {abs(p_ab.probability - implied) * 10000:.0f} bps")

constraint = solver.check_conditional_consistency(p_a, p_b_given_a, p_ab)
if constraint:
    print(f"\n✓ Conditional constraint violated!")
    print(f"  Implied edge: {constraint.implied_edge_bps:.0f} bps")

# %% [markdown]
# ## 3. Full Scanner with Trade Recommendations

# %%
scanner = MispricingScanner(min_edge_bps=30, min_liquidity_usd=10_000)

# Create a realistic market set
all_markets = [
    # Election markets (exhaustive set)
    MarketNode("trump_wins", "Trump wins 2024 election", 0.52, 500_000),
    MarketNode("harris_wins", "Harris wins 2024 election", 0.43, 480_000),
    MarketNode("other_wins", "Third party wins 2024 election", 0.12, 50_000),  # Overpriced!

    # Subset violations
    MarketNode("trump_primary", "Trump wins GOP primary", 0.85, 200_000),
    MarketNode("trump_iowa", "Trump wins Iowa AND primary", 0.90, 50_000),  # > superset!

    # Conditional
    MarketNode("dem_senate", "Democrats hold Senate", 0.40, 100_000),
    MarketNode("rep_senate", "Republicans take Senate", 0.55, 100_000),
    MarketNode("senate_split", "Senate tied 50-50", 0.15, 30_000),  # Sum > 1!
]

opportunities = scanner.scan(
    all_markets,
    market_groups=[
        ["trump_wins", "harris_wins", "other_wins"],
        ["dem_senate", "rep_senate", "senate_split"],
    ]
)

print(f"\nFound {len(opportunities)} actionable mispricings:")
for opp in opportunities:
    print(f"\n  {opp.opportunity_id}")
    print(f"  Type: {opp.constraint.constraint_type}")
    print(f"  Edge: {opp.edge_bps:.0f} bps | Confidence: {opp.confidence:.2f}")
    print(f"  Capacity: ${opp.max_capacity_usd:,.0f}")
    print(f"  Trades:")
    for trade in opp.trades:
        print(f"    {trade['action']} {trade['market_id']} @ {trade['current_price']:.3f}")
        print(f"    Target: {trade.get('target_price', 'N/A')}")
        print(f"    Reason: {trade['reason']}")

# %%
# Visualize edge distribution
if opportunities:
    edges = [o.edge_bps for o in opportunities]
    types = [o.constraint.constraint_type for o in opportunities]

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = {"SUM_TO_ONE": "#00d4aa", "SUBSET": "#ff4b6e", "CONDITIONAL": "#ffd700"}
    for e, t in zip(edges, types):
        ax.barh(t, e, color=colors.get(t, "#8892b0"), alpha=0.8)

    ax.axvline(x=50, color="white", linestyle="--", alpha=0.5, label="Min threshold (50bps)")
    ax.set_xlabel("Expected Edge (bps)")
    ax.set_title("Cross-Market Arbitrage Opportunities by Type")
    ax.legend()
    plt.tight_layout()
    plt.savefig("notebooks/figures/04_arb_opportunities.png", dpi=150, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 4. Cross-Venue Analysis (Polymarket vs Kalshi)

# %%
# Simulate cross-venue prices
rng = np.random.default_rng(42)
n_events = 50

event_keys = [f"event_{i:03d}" for i in range(n_events)]
true_probs = rng.uniform(0.1, 0.9, n_events)

# Add venue-specific biases
polymarket_prices = {k: float(np.clip(p + rng.normal(0, 0.02), 0.01, 0.99))
                     for k, p in zip(event_keys, true_probs)}
kalshi_prices = {k: float(np.clip(p + rng.normal(0, 0.03), 0.01, 0.99))
                 for k, p in zip(event_keys, true_probs)}

xv_arb = CrossVenueArbitrage(min_edge_bps=20)
edges = xv_arb.find_cross_venue_edges(polymarket_prices, kalshi_prices)

print(f"\nCross-venue analysis: {len(edges)} events with >20bps discrepancy")
if not edges.empty:
    print(f"Mean edge: {edges['pm_ks_edge_bps'].mean():.0f} bps")
    print(f"Max edge: {edges['pm_ks_edge_bps'].max():.0f} bps")
    print(f"\nTop 5 opportunities:\n{edges.head(5).to_string(index=False)}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(edges["polymarket_price"], edges["kalshi_price"],
               c=edges["pm_ks_edge_bps"], cmap="RdYlGn_r", s=80,
               alpha=0.7, edgecolors="white", linewidths=0.3)
    ax.plot([0, 1], [0, 1], "w--", alpha=0.5, label="Perfect parity")
    plt.colorbar(ax.collections[0], label="Edge (bps)")
    ax.set_xlabel("Polymarket Price")
    ax.set_ylabel("Kalshi Price")
    ax.set_title("Polymarket vs Kalshi Price Discrepancies")
    ax.legend()
    plt.tight_layout()
    plt.savefig("notebooks/figures/04_cross_venue.png", dpi=150, bbox_inches="tight")
    plt.show()

# %%
print("=" * 60)
print("CROSS-MARKET ARB MODULE — KEY FINDINGS")
print("=" * 60)
print(f"""
1. EXHAUSTIVE CONSTRAINT VIOLATIONS
   • Found in {len(all_violations)}/50 simulated scenarios
   • Mean edge: {np.mean(all_violations) if all_violations else 0:.0f} bps

2. CONDITIONAL PROBABILITY VIOLATIONS
   • Bayes theorem constraint violated → {abs(p_ab.probability - implied)*10000:.0f} bps edge
   • Most common in multi-stage event markets

3. CROSS-VENUE DISCREPANCIES
   • {len(edges)} events with >20bps discrepancy
   • Max edge: {edges['pm_ks_edge_bps'].max() if not edges.empty else 0:.0f} bps
   • Requires simultaneous execution across venues

ACTION: Cross-market arb has highest Sharpe because it's
mechanical and doesn't require price direction prediction.
Prioritize this module in signal ensemble.
""")

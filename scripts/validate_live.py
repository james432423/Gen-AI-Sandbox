"""
Live Validation Script — Tests all modules against real Polymarket data.

This is the integration test / demo that:
  1. Fetches real markets from Polymarket CLOB + Gamma APIs
  2. Pulls live order books and recent trades
  3. Runs each edge discovery module on real data
  4. Generates signals and prints a summary report

Run:
  python scripts/validate_live.py
  python scripts/validate_live.py --module behavioral_bias
  python scripts/validate_live.py --max-markets 20 --verbose
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import numpy as np
import pandas as pd

from polyquant.logging_config import get_logger, setup_logging

setup_logging()
logger = get_logger("validate_live")

# ─── Configuration ─────────────────────────────────────────────────────────────
CLOB_BASE = "https://clob.polymarket.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"
RATE_LIMIT_SLEEP = 0.25   # 250ms between requests = 4 req/s (within public limit)


# ─── Raw API Helpers ───────────────────────────────────────────────────────────

async def clob_get(client: httpx.AsyncClient, path: str, **params) -> Any:
    """Make a rate-limited GET request to the CLOB API."""
    await asyncio.sleep(RATE_LIMIT_SLEEP)
    resp = await client.get(f"{CLOB_BASE}{path}", params=params, timeout=15.0)
    resp.raise_for_status()
    return resp.json()


async def gamma_get(client: httpx.AsyncClient, path: str, **params) -> Any:
    await asyncio.sleep(RATE_LIMIT_SLEEP)
    resp = await client.get(f"{GAMMA_BASE}{path}", params=params, timeout=15.0)
    resp.raise_for_status()
    return resp.json()


# ─── Step 1: Fetch Markets ─────────────────────────────────────────────────────

async def fetch_markets(
    client: httpx.AsyncClient,
    max_markets: int = 30,
    min_volume: float = 10_000,
) -> list[dict]:
    """Fetch active markets from Gamma API."""
    logger.info("Fetching active markets from Polymarket Gamma API...")
    try:
        markets = await gamma_get(
            client, "/markets",
            active=True, closed=False,
            limit=min(max_markets * 2, 200),
        )
        if isinstance(markets, list):
            raw = markets
        elif isinstance(markets, dict):
            raw = markets.get("data", markets.get("markets", []))
        else:
            raw = []

        # Filter by volume
        filtered = [
            m for m in raw
            if float(m.get("volume", 0) or 0) >= min_volume
        ][:max_markets]

        logger.info(f"Found {len(filtered)} markets with volume >= ${min_volume:,.0f}")
        return filtered
    except Exception as e:
        logger.error(f"Failed to fetch markets: {e}")
        return []


# ─── Step 2: Fetch Order Books ─────────────────────────────────────────────────

async def fetch_order_books(
    client: httpx.AsyncClient,
    token_ids: list[str],
    max_tokens: int = 20,
) -> dict[str, dict]:
    """Fetch order books for a list of token IDs."""
    logger.info(f"Fetching order books for {min(len(token_ids), max_tokens)} tokens...")
    results = {}
    for token_id in token_ids[:max_tokens]:
        try:
            ob = await clob_get(client, "/book", token_id=token_id)
            ob["token_id"] = token_id
            ob["captured_at"] = datetime.now(timezone.utc).isoformat()
            results[token_id] = ob
        except Exception as e:
            logger.debug(f"OB error {token_id}: {e}")
    logger.info(f"Fetched {len(results)} order books")
    return results


# ─── Step 3: Fetch Recent Trades ───────────────────────────────────────────────

async def fetch_trades(
    client: httpx.AsyncClient,
    token_ids: list[str],
    max_tokens: int = 10,
) -> dict[str, list]:
    """Fetch recent trades for each token."""
    logger.info(f"Fetching recent trades for {min(len(token_ids), max_tokens)} tokens...")
    results = {}
    for token_id in token_ids[:max_tokens]:
        try:
            data = await clob_get(client, "/trades", token_id=token_id, limit=100)
            trades = data if isinstance(data, list) else data.get("data", [])
            results[token_id] = trades
        except Exception as e:
            logger.debug(f"Trades error {token_id}: {e}")
    logger.info(f"Fetched trades for {len(results)} tokens")
    return results


# ─── Step 4: Fetch Price History ───────────────────────────────────────────────

async def fetch_price_history(
    client: httpx.AsyncClient,
    token_ids: list[str],
    lookback_days: int = 7,
    fidelity: int = 60,   # 1-min candles (Polymarket public API supports ~7 days)
    max_markets: int = 10,
) -> dict[str, pd.DataFrame]:
    """Fetch historical price data using token IDs (not conditionIds)."""
    logger.info(f"Fetching {lookback_days}d price history for {min(len(token_ids), max_markets)} tokens...")
    now = int(time.time())
    start_ts = now - lookback_days * 86400
    results = {}

    for market_id in token_ids[:max_markets]:
        try:
            data = await clob_get(
                client, "/prices-history",
                market=market_id,
                startTs=start_ts,
                endTs=now,
                fidelity=fidelity,
            )
            history = data.get("history", []) if isinstance(data, dict) else []
            if not history:
                continue
            df = pd.DataFrame(history)
            df.columns = df.columns.str.lower()
            # Standard OHLCV column names
            col_map = {"t": "timestamp", "p": "close", "o": "open",
                       "h": "high", "l": "low", "v": "volume"}
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
            df["market_id"] = market_id
            results[market_id] = df
        except Exception as e:
            logger.debug(f"History error {market_id}: {e}")

    logger.info(f"Price history fetched for {len(results)} markets")
    return results


# ─── Module Validators ────────────────────────────────────────────────────────

def validate_behavioral_bias(price_histories: dict[str, pd.DataFrame]) -> dict:
    """Test overreaction detector on real price series."""
    from modules.behavioral_bias.overreaction import OverreactionDetector

    detector = OverreactionDetector(
        move_thresholds_pct=[3.0, 5.0, 8.0],
        windows_minutes=[60, 240],
        horizons_minutes=[120, 480],
    )

    all_spikes = []
    sweep_results = []

    for market_id, df in list(price_histories.items())[:5]:
        if "close" not in df.columns or len(df) < 30:
            continue
        price = df.set_index("timestamp")["close"] if "timestamp" in df.columns else df["close"]
        price = pd.Series(price.values, index=pd.to_datetime(price.index), name="price")
        price = price.dropna()

        spikes = detector.detect_spikes(price, threshold_pct=3.0, window_min=60)
        if not spikes.empty:
            all_spikes.append({"market_id": market_id, "n_spikes": len(spikes),
                                "mean_magnitude": spikes["move_pct"].mean()})

        best = detector.backtest_fade_strategy(price, threshold_pct=5.0, window_min=60, horizon_min=120)
        if best.n_signals > 0:
            sweep_results.append({
                "market_id": market_id, "n_signals": best.n_signals,
                "win_rate": best.win_rate, "sharpe": best.sharpe,
            })

    return {
        "markets_analyzed": len(price_histories),
        "markets_with_spikes": len(all_spikes),
        "spike_details": all_spikes[:5],
        "backtest_results": sweep_results[:5],
    }


def validate_microstructure(order_books: dict[str, dict]) -> dict:
    """Run microstructure analysis on real order books."""
    from modules.microstructure.order_book import (
        compute_order_book_features,
        parse_order_book_levels,
    )

    results = []
    for token_id, ob in order_books.items():
        try:
            bids, asks = parse_order_book_levels(
                ob.get("bids", []), ob.get("asks", []), levels=10
            )
            if not bids and not asks:
                continue
            features = compute_order_book_features(
                bids, asks, token_id=token_id,
                timestamp=pd.Timestamp.now(tz="UTC"),
            )
            results.append({
                "token_id": token_id[:20],
                "obi": round(features.order_book_imbalance, 3),
                "spread_bps": round(features.spread_bps, 1),
                "bid_depth": round(features.bid_depth_l5, 0),
                "ask_depth": round(features.ask_depth_l5, 0),
                "depth_ratio": round(features.depth_ratio, 2),
                "cliff_bid": features.liquidity_cliff_bid,
                "cliff_ask": features.liquidity_cliff_ask,
            })
        except Exception as e:
            logger.debug(f"OB features error {token_id}: {e}")

    summary = {}
    if results:
        df = pd.DataFrame(results)
        summary = {
            "n_books_analyzed": len(df),
            "mean_obi": round(df["obi"].mean(), 3),
            "mean_spread_bps": round(df["spread_bps"].mean(), 1),
            "mean_bid_depth_usd": round(df["bid_depth"].mean(), 0),
            "pct_with_bid_cliff": round((df["cliff_bid"]).mean() * 100, 1),
            "pct_with_ask_cliff": round((df["cliff_ask"]).mean() * 100, 1),
            "top_imbalanced": df.nlargest(3, "obi")[["token_id", "obi", "spread_bps"]].to_dict("records"),
            "sample_books": results[:5],
        }
    return summary


def validate_cross_market_arb(markets: list[dict]) -> dict:
    """Scan real markets for cross-market mispricings."""
    from modules.cross_market_arb.constraint_solver import (
        MarketNode, MispricingScanner
    )

    scanner = MispricingScanner(min_edge_bps=30, min_liquidity_usd=5_000)
    nodes = []

    for m in markets:
        # Try to find YES token price
        inner = m.get("markets", [])
        for outcome_market in inner:
            price = outcome_market.get("bestAsk") or outcome_market.get("lastTradePrice")
            if price is None:
                continue
            try:
                p = float(price)
                if 0.01 <= p <= 0.99:
                    nodes.append(MarketNode(
                        market_id=outcome_market.get("conditionId", m.get("id", ""))[:40],
                        description=m.get("question", "")[:80],
                        probability=p,
                        liquidity_usd=float(m.get("liquidity", 0) or 0),
                        volume_usd=float(m.get("volume", 0) or 0),
                    ))
            except (ValueError, TypeError):
                continue

    # Fallback: use top-level market data
    if not nodes:
        for m in markets:
            price = m.get("lastTradePrice") or m.get("bestAsk")
            if price is None:
                continue
            try:
                p = float(price)
                if 0.01 <= p <= 0.99:
                    nodes.append(MarketNode(
                        market_id=m.get("conditionId", m.get("id", ""))[:40],
                        description=m.get("question", "")[:80],
                        probability=p,
                        liquidity_usd=float(m.get("liquidity", 0) or 0),
                        volume_usd=float(m.get("volume", 0) or 0),
                    ))
            except (ValueError, TypeError):
                continue

    if not nodes:
        return {"status": "No priced markets found for arb scan"}

    opps = scanner.scan(nodes)
    return {
        "n_markets_scanned": len(nodes),
        "n_opportunities": len(opps),
        "opportunities": [
            {
                "id": o.opportunity_id,
                "type": o.constraint.constraint_type,
                "edge_bps": round(o.edge_bps, 0),
                "capacity_usd": round(o.max_capacity_usd, 0),
                "trades": o.trades,
            }
            for o in opps[:5]
        ],
    }


def validate_flow_analysis(trades_by_token: dict[str, list]) -> dict:
    """Analyze wallet flow from real trade data."""
    from modules.flow_analysis.wallet_clustering import SharpWalletDetector

    all_trades = []
    for token_id, trades in trades_by_token.items():
        for t in trades:
            wallet = t.get("maker_address") or t.get("makerAddress")
            if not wallet:
                continue
            all_trades.append({
                "wallet_address": wallet,
                "market_id": token_id,
                "timestamp": t.get("timestamp") or t.get("createdAt"),
                "price": float(t.get("price", 0.5)),
                "size": float(t.get("size", t.get("amount", 0))),
                "side": t.get("side", "BUY"),
                "usd_value": float(t.get("price", 0.5)) * float(t.get("size", t.get("amount", 0))),
                "price_1h_later": None,
                "price_24h_later": None,
                "resolution_price": None,
                "trade_pnl_usd": None,
            })

    if not all_trades:
        return {"status": "No wallet-level trade data (maker addresses not available in public API)"}

    df = pd.DataFrame(all_trades)
    wallet_stats = df.groupby("wallet_address").agg(
        total_trades=("size", "count"),
        total_volume_usd=("usd_value", "sum"),
        markets_traded=("market_id", "nunique"),
    ).reset_index()
    wallet_stats["win_rate"] = 0.5
    wallet_stats["early_mover_rate"] = 0.0
    wallet_stats["market_concentration"] = 1.0
    wallet_stats["night_trade_rate"] = 0.0
    wallet_stats["reversal_rate"] = 0.5
    wallet_stats["pnl_per_trade"] = 0.0
    wallet_stats["avg_probability_change_after"] = 0.0

    detector = SharpWalletDetector(min_trades=3)
    scored = detector.score_wallets(wallet_stats)

    return {
        "n_unique_wallets": len(wallet_stats),
        "n_sharp_wallets": int(scored["is_sharp"].sum()) if not scored.empty else 0,
        "top_wallets": scored.head(5)[["address", "total_trades", "total_volume_usd", "sharpness_score"]].to_dict("records") if not scored.empty else [],
    }


def validate_regime_detection(price_histories: dict[str, pd.DataFrame]) -> dict:
    """Run HMM regime detection on real price data."""
    from modules.volatility_regime.hmm_regime import HMMRegimeDetector

    results = []
    for market_id, df in list(price_histories.items())[:5]:
        col = "close" if "close" in df.columns else (df.columns[0] if not df.empty else None)
        if col is None or len(df) < 50:
            continue
        price = df[col].dropna()
        if len(price) < 50:
            continue
        price.index = pd.to_datetime(df.get("timestamp", pd.RangeIndex(len(df))))

        hmm = HMMRegimeDetector(n_states=3, n_iter=100, min_obs=50)
        hmm.fit(price)

        if hmm.is_fitted:
            try:
                regime = hmm.get_current_regime(price)
                results.append({
                    "market_id": market_id[:30],
                    "n_obs": len(price),
                    "current_regime": regime.regime.value,
                    "state_probability": round(regime.state_probability, 3),
                    "vol_estimate": round(regime.vol_estimate, 5),
                })
            except Exception as e:
                logger.debug(f"HMM regime prediction error for {market_id[:20]}: {e}")

    return {
        "markets_analyzed": len(results),
        "results": results,
        "regime_distribution": pd.Series(
            [r["current_regime"] for r in results]
        ).value_counts().to_dict() if results else {},
    }


# ─── Main Runner ───────────────────────────────────────────────────────────────

async def run_validation(args: argparse.Namespace) -> None:
    """Orchestrate the full live validation run."""
    sep = "=" * 70
    print(f"\n{sep}")
    print("  POLYQUANT — LIVE VALIDATION vs Polymarket API")
    print(f"  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(sep)

    results: dict[str, Any] = {}

    async with httpx.AsyncClient(
        headers={"Accept": "application/json"},
        timeout=20.0,
    ) as client:

        # ─── Fetch core data ──────────────────────────────────────────────
        print("\n[1/5] Fetching market data from Polymarket...")
        markets = await fetch_markets(client, max_markets=args.max_markets, min_volume=5_000)

        if not markets:
            print("  ERROR: No markets fetched. Check network connectivity.")
            return

        print(f"  ✓ {len(markets)} markets fetched")
        for i, m in enumerate(markets[:5]):
            q = m.get("question", m.get("title", "?"))
            vol = float(m.get("volume", 0) or 0)
            print(f"    {i+1}. {q[:60]} (vol: ${vol:,.0f})")

        # Extract token IDs
        # NOTE: clobTokenIds from Gamma API is a JSON-encoded string, e.g. '["1234...", "5678..."]'
        token_ids = []
        market_ids = []
        for m in markets:
            mid = m.get("conditionId") or m.get("id", "")
            market_ids.append(mid)

            def _extract_tids(raw) -> list[str]:
                if isinstance(raw, str):
                    try:
                        parsed = json.loads(raw)
                        return [t for t in parsed if t and isinstance(t, str)]
                    except (json.JSONDecodeError, TypeError):
                        return []
                elif isinstance(raw, list):
                    return [t for t in raw if t and isinstance(t, str)]
                return []

            token_ids.extend(_extract_tids(m.get("clobTokenIds", "[]")))
            for inner in m.get("markets", []):
                token_ids.extend(_extract_tids(inner.get("clobTokenIds", "[]")))

        token_ids = list(dict.fromkeys(token_ids))  # Deduplicate, preserve order
        print(f"  ✓ {len(token_ids)} tokens identified")

        # ─── Order books ─────────────────────────────────────────────────
        print("\n[2/5] Fetching order books...")
        order_books = await fetch_order_books(client, token_ids, max_tokens=min(20, args.max_markets))
        print(f"  ✓ {len(order_books)} order books fetched")

        # ─── Trades ───────────────────────────────────────────────────────
        print("\n[3/5] Fetching recent trades...")
        trades = await fetch_trades(client, token_ids, max_tokens=min(10, args.max_markets // 2))
        total_trades = sum(len(v) for v in trades.values())
        print(f"  ✓ {total_trades} trades fetched across {len(trades)} tokens")

        # ─── Price history ────────────────────────────────────────────────
        # Use token_ids (numeric), NOT conditionIds (hex) — CLOB API requires token IDs
        # Polymarket public API supports ~7 days of history; use fidelity=60 (1-min candles)
        print("\n[4/5] Fetching price history (last 7 days, 1-min candles)...")
        price_histories = await fetch_price_history(
            client, token_ids, lookback_days=7, fidelity=60,
            max_markets=min(10, args.max_markets // 2)
        )
        print(f"  ✓ Price history for {len(price_histories)} markets")

        # ─── Run modules ──────────────────────────────────────────────────
        print("\n[5/5] Running edge discovery modules...")
        module_filter = args.module.lower() if args.module else None

        if not module_filter or module_filter == "behavioral_bias":
            print("\n  Module A: Behavioral Bias (Overreaction)...")
            results["behavioral_bias"] = validate_behavioral_bias(price_histories)

        if not module_filter or module_filter == "microstructure":
            print("  Module B: Market Microstructure (Order Book)...")
            results["microstructure"] = validate_microstructure(order_books)

        if not module_filter or module_filter == "cross_market_arb":
            print("  Module C: Cross-Market Arbitrage...")
            results["cross_market_arb"] = validate_cross_market_arb(markets)

        if not module_filter or module_filter == "flow_analysis":
            print("  Module D: Flow Analysis (Wallet)...")
            results["flow_analysis"] = validate_flow_analysis(trades)

        if not module_filter or module_filter == "regime":
            print("  Module E: Volatility & Regime Detection...")
            results["regime"] = validate_regime_detection(price_histories)

    # ─── Print results ─────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  VALIDATION RESULTS")
    print(sep)

    for module_name, result in results.items():
        print(f"\n{'─'*40}")
        print(f"  {module_name.upper().replace('_', ' ')}")
        print(f"{'─'*40}")
        if isinstance(result, dict):
            for k, v in result.items():
                if isinstance(v, list):
                    print(f"  {k}: [{len(v)} items]")
                    if args.verbose:
                        for item in v[:3]:
                            print(f"    → {item}")
                elif isinstance(v, dict):
                    print(f"  {k}:")
                    for kk, vv in list(v.items())[:5]:
                        print(f"    {kk}: {vv}")
                else:
                    print(f"  {k}: {v}")
        else:
            print(f"  {result}")

    print(f"\n{sep}")
    print("  SUMMARY")
    print(f"{'─'*40}")
    print(f"  Markets analyzed:     {len(markets)}")
    print(f"  Order books fetched:  {len(order_books)}")
    print(f"  Trade records:        {total_trades}")
    print(f"  Price history series: {len(price_histories)}")
    print(f"  Modules run:          {len(results)}")

    # Arb opportunities summary
    if "cross_market_arb" in results:
        n_opps = results["cross_market_arb"].get("n_opportunities", 0)
        print(f"  Arb opportunities:    {n_opps}")

    # Microstructure summary
    if "microstructure" in results:
        ms = results["microstructure"]
        mean_obi = ms.get("mean_obi", "N/A")
        mean_spread = ms.get("mean_spread_bps", "N/A")
        print(f"  Mean OBI:             {mean_obi}")
        print(f"  Mean spread:          {mean_spread} bps")

    print(f"\n  ✓ Live validation complete!")
    print(f"  Data source: Polymarket public API (no private key required)")
    print(sep + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Validate PolyQuant against live Polymarket data"
    )
    parser.add_argument(
        "--module",
        type=str,
        default=None,
        choices=["behavioral_bias", "microstructure", "cross_market_arb", "flow_analysis", "regime"],
        help="Run only a specific module (default: all)",
    )
    parser.add_argument(
        "--max-markets",
        type=int,
        default=30,
        help="Maximum number of markets to fetch (default: 30)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed results for each module",
    )
    args = parser.parse_args()
    asyncio.run(run_validation(args))


if __name__ == "__main__":
    main()

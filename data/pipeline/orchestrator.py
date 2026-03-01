"""
Data Pipeline Orchestrator.

Coordinates scheduled ingestion of all data sources:
  - Market snapshots (every 5 min)
  - Order books (every 1 min)
  - Trades (every 1 min)
  - External data (news, sentiment, trends)
  - Wallet flows (every 4 hours)
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import schedule

from data.ingest.polymarket_client import (
    PolymarketCLOBClient,
    PolymarketGammaClient,
    PolymarketSubgraphClient,
    parse_clob_market,
    parse_order_book,
)
from data.ingest.external_data import (
    GDELTClient,
    GoogleTrendsClient,
    KalshiClient,
    NewsAPIClient,
    TwitterClient,
)
from data.storage.database import (
    MarketRepository,
    SignalRepository,
    SnapshotRepository,
    TradeRepository,
    get_duckdb,
)
from polyquant.config import get_settings
from polyquant.logging_config import get_logger

logger = get_logger(__name__)


class DataPipeline:
    """Main data pipeline coordinator."""

    def __init__(self):
        self.settings = get_settings()
        self.ddb = get_duckdb()
        self.market_repo = MarketRepository(self.ddb)
        self.snapshot_repo = SnapshotRepository(self.ddb)
        self.trade_repo = TradeRepository(self.ddb)
        self.signal_repo = SignalRepository(self.ddb)
        self._active_tokens: list[str] = []
        self._market_token_map: dict[str, list[str]] = {}

    def initialize(self) -> None:
        """Initialize DB schema."""
        self.ddb.connect()
        self.ddb.init_schema()
        logger.info("Data pipeline initialized")

    # ─── Market Discovery ──────────────────────────────────────────────────────

    async def sync_markets(self) -> int:
        """Sync market metadata from Gamma API."""
        settings = self.settings
        min_vol = settings.ingestion.markets.min_volume_usd if hasattr(
            settings, "ingestion"
        ) else 10_000

        logger.info("Syncing markets from Gamma API...")
        async with PolymarketGammaClient() as gamma:
            markets = await gamma.get_all_markets(active=True)

        count = 0
        self._market_token_map = {}
        for raw in markets:
            parsed = {
                "id": raw.get("conditionId", raw.get("id", "")),
                "question": raw.get("question", ""),
                "category": raw.get("category", ""),
                "description": raw.get("description", ""),
                "outcomes": json.dumps([m.get("outcome") for m in raw.get("markets", [])]),
                "active": raw.get("active", True),
                "volume_usd": float(raw.get("volume", 0) or 0),
                "liquidity_usd": float(raw.get("liquidity", 0) or 0),
                "end_time": raw.get("endDate"),
            }
            if parsed["volume_usd"] < min_vol:
                continue
            self.market_repo.upsert_market(parsed)
            token_ids = [
                m.get("clobTokenIds", [""])[0]
                for m in raw.get("markets", [])
                if m.get("clobTokenIds")
            ]
            self._market_token_map[parsed["id"]] = token_ids
            count += 1

        self._active_tokens = [
            tid
            for tids in self._market_token_map.values()
            for tid in tids
            if tid
        ]
        logger.info(f"Synced {count} markets, {len(self._active_tokens)} tokens")
        return count

    # ─── Market Snapshots ──────────────────────────────────────────────────────

    async def ingest_snapshots(self) -> int:
        """Ingest current price snapshots for all active tokens."""
        if not self._active_tokens:
            await self.sync_markets()

        now = datetime.now(timezone.utc)
        snapshots = []

        async with PolymarketCLOBClient() as clob:
            for token_id in self._active_tokens[:200]:  # Limit per run
                try:
                    mid = await clob.get_midpoint(token_id)
                    spread_data = await clob.get_spread(token_id)
                    if mid is None:
                        continue

                    bid = spread_data.get("bid")
                    ask = spread_data.get("ask")
                    log_odds = None
                    if mid and 0 < mid < 1:
                        log_odds = math.log(mid / (1 - mid))

                    snap = {
                        "id": abs(hash(f"{token_id}:{now.isoformat()}")),
                        "market_id": self._get_market_for_token(token_id),
                        "token_id": token_id,
                        "timestamp": now.isoformat(),
                        "price": mid,
                        "best_bid": float(bid) if bid else None,
                        "best_ask": float(ask) if ask else None,
                        "spread": (float(ask) - float(bid)) if (bid and ask) else None,
                        "implied_probability": mid,
                        "log_odds": log_odds,
                        "volume_usd": 0.0,
                        "num_trades": 0,
                    }
                    snapshots.append(snap)
                except Exception as e:
                    logger.debug(f"Snapshot error for {token_id}: {e}")

        if snapshots:
            self.snapshot_repo.insert_snapshots(snapshots)
            logger.info(f"Ingested {len(snapshots)} snapshots")
        return len(snapshots)

    # ─── Order Book Snapshots ──────────────────────────────────────────────────

    async def ingest_order_books(self) -> int:
        """Capture order book depth for all active tokens."""
        if not self._active_tokens:
            return 0

        now = datetime.now(timezone.utc)
        ob_records = []

        async with PolymarketCLOBClient() as clob:
            for token_id in self._active_tokens[:100]:
                try:
                    raw_ob = await clob.get_order_book(token_id)
                    raw_ob["captured_at"] = now.isoformat()
                    parsed = parse_order_book(raw_ob, token_id)
                    parsed["id"] = abs(hash(f"ob:{token_id}:{now.isoformat()}"))
                    parsed["market_id"] = self._get_market_for_token(token_id)
                    parsed["levels"] = 10
                    ob_records.append(parsed)
                except Exception as e:
                    logger.debug(f"OB error for {token_id}: {e}")

        if ob_records:
            df = pd.DataFrame(ob_records)
            self.ddb.connect().register("_ob_df", df)
            self.ddb.execute("INSERT INTO orderbook_snapshots SELECT * FROM _ob_df")
            logger.info(f"Captured {len(ob_records)} order book snapshots")
        return len(ob_records)

    # ─── Trade Ticks ──────────────────────────────────────────────────────────

    async def ingest_recent_trades(self) -> int:
        """Ingest recent trades for active tokens."""
        if not self._active_tokens:
            return 0

        all_trades = []
        async with PolymarketCLOBClient() as clob:
            for token_id in self._active_tokens[:50]:
                try:
                    raw_trades = await clob.get_trades(token_id, limit=50)
                    for t in raw_trades:
                        trade = {
                            "id": t.get("id", f"{token_id}:{t.get('timestamp', '')}"),
                            "market_id": self._get_market_for_token(token_id),
                            "token_id": token_id,
                            "timestamp": t.get("timestamp"),
                            "price": float(t.get("price", 0)),
                            "size": float(t.get("size", t.get("amount", 0))),
                            "side": t.get("side"),
                            "usd_volume": float(t.get("price", 0)) * float(
                                t.get("size", t.get("amount", 0))
                            ),
                            "tx_hash": t.get("transaction_hash"),
                            "maker_address": t.get("maker_address"),
                            "taker_address": t.get("taker_address"),
                        }
                        all_trades.append(trade)
                except Exception as e:
                    logger.debug(f"Trades error for {token_id}: {e}")

        if all_trades:
            self.trade_repo.insert_trades(all_trades)
            logger.info(f"Ingested {len(all_trades)} trades")
        return len(all_trades)

    # ─── Historical Data Load ──────────────────────────────────────────────────

    async def backfill_price_history(
        self,
        market_ids: list[str],
        lookback_days: int = 90,
        fidelity: int = 300,  # 5-minute candles
    ) -> None:
        """Backfill historical price data from CLOB API."""
        now = datetime.now(timezone.utc)
        start = now - timedelta(days=lookback_days)
        start_ts = int(start.timestamp())
        end_ts = int(now.timestamp())

        async with PolymarketCLOBClient() as clob:
            for market_id in market_ids:
                try:
                    history = await clob.get_price_history(
                        market_id, start_ts, end_ts, fidelity
                    )
                    snapshots = []
                    for candle in history:
                        ts = datetime.fromtimestamp(candle.get("t", 0), tz=timezone.utc)
                        price = float(candle.get("p", 0))
                        if 0 < price < 1:
                            log_odds = math.log(price / (1 - price))
                        else:
                            log_odds = None
                        snapshots.append({
                            "id": abs(hash(f"hist:{market_id}:{ts.isoformat()}")),
                            "market_id": market_id,
                            "token_id": market_id,  # Approximation
                            "timestamp": ts.isoformat(),
                            "price": price,
                            "price_open": float(candle.get("o", price)),
                            "price_high": float(candle.get("h", price)),
                            "price_low": float(candle.get("l", price)),
                            "price_close": float(candle.get("c", price)),
                            "volume_usd": float(candle.get("v", 0)),
                            "implied_probability": price,
                            "log_odds": log_odds,
                        })
                    if snapshots:
                        self.snapshot_repo.insert_snapshots(snapshots)
                        logger.info(f"Backfilled {len(snapshots)} candles for {market_id}")
                except Exception as e:
                    logger.error(f"Backfill error for {market_id}: {e}")

    # ─── News & Sentiment ──────────────────────────────────────────────────────

    async def ingest_news(self, queries: list[str]) -> int:
        """Ingest news for given keyword queries."""
        all_articles = []
        gdelt = GDELTClient()

        for query in queries:
            try:
                articles = await gdelt.search(query, max_records=75, timespan="1d")
                all_articles.extend(articles)
            except Exception as e:
                logger.warning(f"GDELT error for '{query}': {e}")

        # Also try NewsAPI if key is available
        settings = self.settings
        if settings.data_sources.news.newsapi_key:
            async with NewsAPIClient() as newsapi:
                for query in queries[:5]:
                    try:
                        articles = await newsapi.search(
                            query,
                            from_date=datetime.now(timezone.utc) - timedelta(days=1),
                        )
                        all_articles.extend(articles)
                    except Exception as e:
                        logger.warning(f"NewsAPI error for '{query}': {e}")

        if all_articles:
            df = pd.DataFrame(all_articles).drop_duplicates("id")
            self.ddb.connect().register("_news_df", df)
            self.ddb.execute("INSERT OR IGNORE INTO news_articles SELECT * FROM _news_df")
            logger.info(f"Ingested {len(df)} news articles")
        return len(all_articles)

    # ─── Scheduler ────────────────────────────────────────────────────────────

    def schedule_jobs(self) -> None:
        """Register all scheduled ingestion jobs."""
        schedule.every(5).minutes.do(lambda: asyncio.run(self.ingest_snapshots()))
        schedule.every(1).minutes.do(lambda: asyncio.run(self.ingest_order_books()))
        schedule.every(1).minutes.do(lambda: asyncio.run(self.ingest_recent_trades()))
        schedule.every(15).minutes.do(
            lambda: asyncio.run(self.ingest_news(self._get_market_queries()))
        )
        schedule.every(6).hours.do(lambda: asyncio.run(self.sync_markets()))
        logger.info("Ingestion jobs scheduled")

    def _get_market_queries(self) -> list[str]:
        """Generate news query terms from active markets."""
        try:
            df = self.market_repo.get_active_markets()
            return [row["question"][:100] for _, row in df.head(20).iterrows()]
        except Exception:
            return ["prediction market", "Polymarket"]

    def _get_market_for_token(self, token_id: str) -> str:
        """Reverse-lookup market_id from token_id."""
        for market_id, tokens in self._market_token_map.items():
            if token_id in tokens:
                return market_id
        return token_id  # Fallback

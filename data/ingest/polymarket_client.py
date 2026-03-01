"""
Polymarket data ingestion client.

Pulls from:
  - CLOB API: order books, trades, market prices
  - Gamma API: market metadata, categories
  - The Graph / Subgraph: historical trades, wallet flows

All public endpoints — no private keys required for read access.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Optional
from urllib.parse import urljoin

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from polyquant.config import get_settings
from polyquant.logging_config import get_logger

logger = get_logger(__name__)


class PolymarketCLOBClient:
    """
    Client for Polymarket's Central Limit Order Book (CLOB) API.

    Docs: https://docs.polymarket.com/clob-api
    Rate limit: 5 req/s on public endpoints.
    """

    def __init__(self):
        settings = get_settings()
        pm = settings.data_sources.polymarket
        self.base_url = pm.clob_api_url
        self.rate_limit = pm.rate_limit.requests_per_second
        self._last_request_time = 0.0
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "PolymarketCLOBClient":
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=30.0,
            headers={"Accept": "application/json"},
        )
        return self

    async def __aexit__(self, *args) -> None:
        if self._client:
            await self._client.aclose()

    async def _rate_limited_request(
        self, method: str, path: str, **kwargs
    ) -> dict[str, Any]:
        """Rate-limited HTTP request with automatic retry."""
        elapsed = time.monotonic() - self._last_request_time
        min_interval = 1.0 / self.rate_limit
        if elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)

        self._last_request_time = time.monotonic()

        response = await self._client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def get_markets(
        self,
        active: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Fetch list of markets from CLOB API."""
        params = {"active": str(active).lower(), "limit": limit, "offset": offset}
        data = await self._rate_limited_request("GET", "/markets", params=params)
        return data.get("data", data) if isinstance(data, dict) else data

    async def get_all_markets(self, active: bool = True) -> list[dict[str, Any]]:
        """Paginate through all markets."""
        all_markets = []
        offset = 0
        limit = 100
        while True:
            batch = await self.get_markets(active=active, limit=limit, offset=offset)
            if not batch:
                break
            all_markets.extend(batch)
            if len(batch) < limit:
                break
            offset += limit
            logger.debug(f"Fetched {len(all_markets)} markets so far...")
        logger.info(f"Total markets fetched: {len(all_markets)}")
        return all_markets

    async def get_order_book(self, token_id: str) -> dict[str, Any]:
        """Fetch current order book for a token."""
        data = await self._rate_limited_request("GET", f"/book", params={"token_id": token_id})
        return data

    async def get_last_trade_price(self, token_id: str) -> Optional[float]:
        """Get last traded price for a token."""
        data = await self._rate_limited_request(
            "GET", "/last-trade-price", params={"token_id": token_id}
        )
        price = data.get("price")
        return float(price) if price is not None else None

    async def get_midpoint(self, token_id: str) -> Optional[float]:
        """Get midpoint price for a token."""
        data = await self._rate_limited_request(
            "GET", "/midpoint", params={"token_id": token_id}
        )
        mid = data.get("mid")
        return float(mid) if mid is not None else None

    async def get_spread(self, token_id: str) -> dict[str, Any]:
        """Get bid/ask spread info."""
        return await self._rate_limited_request(
            "GET", "/spread", params={"token_id": token_id}
        )

    async def get_price_history(
        self,
        market_id: str,
        start_ts: int,
        end_ts: int,
        fidelity: int = 60,  # seconds
    ) -> list[dict[str, Any]]:
        """
        Get price history (OHLC candles).
        fidelity: candle width in seconds (60, 300, 3600, etc.)
        """
        data = await self._rate_limited_request(
            "GET",
            "/prices-history",
            params={
                "market": market_id,
                "startTs": start_ts,
                "endTs": end_ts,
                "fidelity": fidelity,
            },
        )
        return data.get("history", [])

    async def get_trades(
        self,
        token_id: str,
        limit: int = 100,
        before: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Fetch recent trades for a token."""
        params: dict[str, Any] = {"token_id": token_id, "limit": limit}
        if before:
            params["before"] = before
        data = await self._rate_limited_request("GET", "/trades", params=params)
        return data.get("data", data) if isinstance(data, dict) else data

    async def stream_order_books(
        self,
        token_ids: list[str],
        snapshot_interval: float = 5.0,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Poll order books at regular intervals (pseudo-stream).
        Yields order book snapshots.
        """
        while True:
            for token_id in token_ids:
                try:
                    ob = await self.get_order_book(token_id)
                    ob["token_id"] = token_id
                    ob["captured_at"] = datetime.now(timezone.utc).isoformat()
                    yield ob
                except Exception as e:
                    logger.warning(f"Order book error for {token_id}: {e}")
            await asyncio.sleep(snapshot_interval)


class PolymarketGammaClient:
    """
    Client for Polymarket Gamma (market discovery) API.
    Provides richer market metadata, categories, related markets.
    """

    def __init__(self):
        settings = get_settings()
        self.base_url = settings.data_sources.polymarket.gamma_api_url
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "PolymarketGammaClient":
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=30.0,
            headers={"Accept": "application/json"},
        )
        return self

    async def __aexit__(self, *args) -> None:
        if self._client:
            await self._client.aclose()

    async def get_events(
        self,
        limit: int = 100,
        offset: int = 0,
        active: bool = True,
        category: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Fetch market events (groups of related markets)."""
        params: dict[str, Any] = {"limit": limit, "offset": offset, "active": active}
        if category:
            params["category"] = category
        response = await self._client.get("/events", params=params)
        response.raise_for_status()
        return response.json()

    async def get_markets(
        self,
        limit: int = 100,
        offset: int = 0,
        active: bool = True,
        closed: bool = False,
        min_volume: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Fetch markets with rich metadata."""
        params: dict[str, Any] = {
            "limit": limit,
            "offset": offset,
            "active": str(active).lower(),
            "closed": str(closed).lower(),
        }
        response = await self._client.get("/markets", params=params)
        response.raise_for_status()
        markets = response.json()
        if min_volume > 0:
            markets = [m for m in markets if float(m.get("volume", 0)) >= min_volume]
        return markets

    async def get_all_markets(self, **kwargs) -> list[dict[str, Any]]:
        """Paginate through all Gamma markets."""
        all_markets = []
        offset = 0
        limit = 100
        while True:
            batch = await self.get_markets(limit=limit, offset=offset, **kwargs)
            if not batch:
                break
            all_markets.extend(batch)
            if len(batch) < limit:
                break
            offset += limit
        return all_markets


class PolymarketSubgraphClient:
    """
    GraphQL client for Polymarket's The Graph subgraph.
    Provides wallet-level trade history and event data.
    """

    def __init__(self):
        settings = get_settings()
        self.subgraph_url = settings.data_sources.polymarket.subgraph_url
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "PolymarketSubgraphClient":
        self._client = httpx.AsyncClient(timeout=30.0)
        return self

    async def __aexit__(self, *args) -> None:
        if self._client:
            await self._client.aclose()

    async def _query(self, gql: str, variables: dict | None = None) -> dict:
        payload = {"query": gql, "variables": variables or {}}
        response = await self._client.post(self.subgraph_url, json=payload)
        response.raise_for_status()
        result = response.json()
        if "errors" in result:
            raise ValueError(f"GraphQL error: {result['errors']}")
        return result.get("data", {})

    async def get_trades(
        self,
        market_id: str,
        first: int = 1000,
        skip: int = 0,
        timestamp_gt: int = 0,
    ) -> list[dict[str, Any]]:
        """Fetch trades for a specific market from subgraph."""
        gql = """
        query GetTrades($marketId: String!, $first: Int!, $skip: Int!, $ts: BigInt!) {
          trades(
            where: { market: $marketId, timestamp_gt: $ts }
            first: $first
            skip: $skip
            orderBy: timestamp
            orderDirection: asc
          ) {
            id
            timestamp
            price
            amount
            outcomeIndex
            type
            maker { id }
            taker { id }
            market { id }
          }
        }
        """
        data = await self._query(gql, {
            "marketId": market_id,
            "first": first,
            "skip": skip,
            "ts": str(timestamp_gt),
        })
        return data.get("trades", [])

    async def get_wallet_positions(self, wallet_address: str) -> list[dict[str, Any]]:
        """Get all positions (current and historical) for a wallet."""
        gql = """
        query GetPositions($wallet: String!) {
          userPositions(where: { user: $wallet }) {
            id
            market { id question }
            outcome
            amount
            avgPrice
            realizedPnl
            user { id }
          }
          trades(
            where: { maker: $wallet }
            first: 1000
            orderBy: timestamp
            orderDirection: desc
          ) {
            id
            timestamp
            price
            amount
            outcomeIndex
            type
            market { id question }
          }
        }
        """
        return await self._query(gql, {"wallet": wallet_address.lower()})

    async def get_all_trades_paginated(
        self,
        market_id: str,
        timestamp_gt: int = 0,
    ) -> list[dict[str, Any]]:
        """Paginate through all trades for a market."""
        all_trades = []
        skip = 0
        batch_size = 1000
        while True:
            batch = await self.get_trades(
                market_id, first=batch_size, skip=skip, timestamp_gt=timestamp_gt
            )
            if not batch:
                break
            all_trades.extend(batch)
            if len(batch) < batch_size:
                break
            skip += batch_size
        return all_trades


def parse_clob_market(raw: dict) -> dict:
    """Normalize a raw CLOB API market into our schema."""
    tokens = raw.get("tokens", [])
    token_ids = [t.get("token_id", "") for t in tokens]
    outcomes = [t.get("outcome", "") for t in tokens]

    return {
        "id": raw.get("condition_id", raw.get("market_slug", "")),
        "question": raw.get("question", ""),
        "category": raw.get("category", ""),
        "description": raw.get("description", ""),
        "outcomes": json.dumps(outcomes),
        "token_ids": token_ids,
        "active": raw.get("active", True),
        "volume_usd": float(raw.get("volume", 0) or 0),
        "liquidity_usd": float(raw.get("liquidity", 0) or 0),
        "end_time": raw.get("end_date_iso"),
        "resolution_source": raw.get("resolution_source", ""),
    }


def parse_order_book(raw: dict, token_id: str) -> dict:
    """Parse and compute metrics from raw order book response."""
    bids = [[float(b["price"]), float(b["size"])] for b in raw.get("bids", [])]
    asks = [[float(a["price"]), float(a["size"])] for a in raw.get("asks", [])]

    best_bid = bids[0][0] if bids else None
    best_ask = asks[0][0] if asks else None
    spread = (best_ask - best_bid) if (best_bid and best_ask) else None
    mid_price = ((best_bid + best_ask) / 2) if (best_bid and best_ask) else None

    # Order Book Imbalance (OBI)
    bid_vol = sum(b[1] for b in bids)
    ask_vol = sum(a[1] for a in asks)
    total_vol = bid_vol + ask_vol
    obi = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0.0

    # Weighted mid price
    if bids and asks:
        weighted_mid = (best_ask * bid_vol + best_bid * ask_vol) / (bid_vol + ask_vol)
    else:
        weighted_mid = mid_price

    return {
        "token_id": token_id,
        "timestamp": raw.get("captured_at", datetime.now(timezone.utc).isoformat()),
        "bids": json.dumps(bids),
        "asks": json.dumps(asks),
        "mid_price": mid_price,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread": spread,
        "order_book_imbalance": obi,
        "bid_depth_usd": bid_vol,
        "ask_depth_usd": ask_vol,
        "weighted_mid": weighted_mid,
    }

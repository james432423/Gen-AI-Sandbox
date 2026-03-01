"""
External data ingestion:
  - News (NewsAPI + GDELT)
  - Social sentiment (Twitter/X, Reddit)
  - Google Trends
  - Alternative venue prices (Kalshi, Metaculus)
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import httpx
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from polyquant.config import get_settings
from polyquant.logging_config import get_logger

logger = get_logger(__name__)

_vader = SentimentIntensityAnalyzer()


def _vader_sentiment(text: str) -> tuple[float, float]:
    """Return (compound_score, magnitude) using VADER."""
    scores = _vader.polarity_scores(text or "")
    compound = scores["compound"]
    magnitude = abs(scores["pos"] - scores["neg"])
    return compound, magnitude


def _article_id(url: str, published_at: str) -> str:
    raw = f"{url}:{published_at}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


# ─── News ─────────────────────────────────────────────────────────────────────

class NewsAPIClient:
    """NewsAPI.org client for recent news headlines."""

    BASE_URL = "https://newsapi.org/v2"

    def __init__(self):
        settings = get_settings()
        self.api_key = settings.data_sources.news.newsapi_key
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "NewsAPIClient":
        self._client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            timeout=20.0,
            headers={"X-Api-Key": self.api_key},
        )
        return self

    async def __aexit__(self, *args) -> None:
        if self._client:
            await self._client.aclose()

    async def search(
        self,
        query: str,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        language: str = "en",
        page_size: int = 100,
    ) -> list[dict[str, Any]]:
        """Search articles by keyword."""
        if not self.api_key:
            logger.warning("NewsAPI key not set, skipping")
            return []

        params: dict[str, Any] = {
            "q": query,
            "language": language,
            "pageSize": page_size,
            "sortBy": "publishedAt",
        }
        if from_date:
            params["from"] = from_date.strftime("%Y-%m-%dT%H:%M:%S")
        if to_date:
            params["to"] = to_date.strftime("%Y-%m-%dT%H:%M:%S")

        resp = await self._client.get("/everything", params=params)
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        return [self._normalize(a) for a in articles]

    def _normalize(self, article: dict) -> dict:
        full_text = f"{article.get('title', '')} {article.get('description', '')}"
        sentiment, magnitude = _vader_sentiment(full_text)
        pub_at = article.get("publishedAt", "")
        url = article.get("url", "")
        return {
            "id": _article_id(url, pub_at),
            "source": "newsapi",
            "published_at": pub_at,
            "title": article.get("title"),
            "description": article.get("description"),
            "url": url,
            "author": article.get("author"),
            "sentiment_score": sentiment,
            "sentiment_magnitude": magnitude,
            "entities": json.dumps([]),
            "keywords": json.dumps([]),
            "related_market_ids": json.dumps([]),
        }


class GDELTClient:
    """
    GDELT 2.0 DOC API client.
    Free, no key required. Returns news with rich event metadata.
    """

    BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

    def __init__(self):
        settings = get_settings()
        self.enabled = settings.data_sources.news.gdelt_enabled

    async def search(
        self,
        query: str,
        mode: str = "artlist",
        max_records: int = 75,
        timespan: str = "3d",
        source_country: str = "",
    ) -> list[dict[str, Any]]:
        """Search GDELT news archive."""
        if not self.enabled:
            return []

        params: dict[str, Any] = {
            "query": query,
            "mode": mode,
            "maxrecords": max_records,
            "timespan": timespan,
            "format": "json",
            "sort": "DateDesc",
        }
        if source_country:
            params["sourcecountry"] = source_country

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(self.BASE_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        articles = data.get("articles", [])
        return [self._normalize(a) for a in articles]

    def _normalize(self, article: dict) -> dict:
        full_text = f"{article.get('title', '')} {article.get('seendescription', '')}"
        sentiment, magnitude = _vader_sentiment(full_text)
        url = article.get("url", "")
        pub_at = article.get("seendate", "")
        return {
            "id": _article_id(url, pub_at),
            "source": "gdelt",
            "published_at": pub_at,
            "title": article.get("title"),
            "description": article.get("seendescription"),
            "url": url,
            "author": article.get("domain"),
            "sentiment_score": sentiment,
            "sentiment_magnitude": magnitude,
            "entities": json.dumps([]),
            "keywords": json.dumps(article.get("tags", [])[:10]),
            "related_market_ids": json.dumps([]),
        }


# ─── Social Sentiment ─────────────────────────────────────────────────────────

class TwitterClient:
    """
    Twitter/X v2 API client for recent tweets.
    Requires a bearer token (free tier: 500k tweets/month).
    """

    BASE_URL = "https://api.twitter.com/2"

    def __init__(self):
        settings = get_settings()
        self.bearer_token = settings.data_sources.social.twitter_bearer_token
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "TwitterClient":
        self._client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            timeout=20.0,
            headers={"Authorization": f"Bearer {self.bearer_token}"},
        )
        return self

    async def __aexit__(self, *args) -> None:
        if self._client:
            await self._client.aclose()

    async def search_recent(
        self,
        query: str,
        max_results: int = 100,
        start_time: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        """Search recent tweets (last 7 days on free tier)."""
        if not self.bearer_token:
            logger.warning("Twitter bearer token not set, skipping")
            return []

        params: dict[str, Any] = {
            "query": f"{query} lang:en -is:retweet",
            "max_results": min(max_results, 100),
            "tweet.fields": "created_at,author_id,public_metrics,context_annotations",
            "expansions": "author_id",
            "user.fields": "public_metrics",
        }
        if start_time:
            params["start_time"] = start_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        resp = await self._client.get("/tweets/search/recent", params=params)
        resp.raise_for_status()
        data = resp.json()

        users = {u["id"]: u for u in data.get("includes", {}).get("users", [])}
        tweets = data.get("data", [])
        return [self._normalize(t, users) for t in tweets]

    def _normalize(self, tweet: dict, users: dict) -> dict:
        author = users.get(tweet.get("author_id", ""), {})
        metrics = tweet.get("public_metrics", {})
        followers = author.get("public_metrics", {}).get("followers_count", 0)
        engagement = (
            metrics.get("like_count", 0)
            + metrics.get("retweet_count", 0) * 3
            + metrics.get("reply_count", 0) * 2
        )
        sentiment, magnitude = _vader_sentiment(tweet.get("text", ""))
        uid = f"tw_{tweet.get('id', '')}"
        return {
            "id": uid,
            "platform": "twitter",
            "posted_at": tweet.get("created_at"),
            "text": tweet.get("text"),
            "author": tweet.get("author_id"),
            "author_followers": followers,
            "likes": metrics.get("like_count", 0),
            "reposts": metrics.get("retweet_count", 0),
            "replies": metrics.get("reply_count", 0),
            "engagement_score": float(engagement),
            "sentiment_score": sentiment,
            "keywords": json.dumps([]),
            "related_market_ids": json.dumps([]),
        }


# ─── Google Trends ────────────────────────────────────────────────────────────

class GoogleTrendsClient:
    """
    Google Trends client via pytrends.
    No API key required. Rate limited — use sparingly.
    """

    def __init__(self):
        settings = get_settings()
        self.geo = settings.data_sources.social.reddit_user_agent  # geo from config

    def get_interest_over_time(
        self,
        keywords: list[str],
        timeframe: str = "today 3-m",
        geo: str = "US",
    ) -> dict[str, list[dict]]:
        """
        Fetch Google Trends interest over time for keywords.

        Returns: {keyword: [{timestamp, interest}, ...]}
        """
        try:
            from pytrends.request import TrendReq

            pytrends = TrendReq(hl="en-US", tz=360, timeout=(10, 25))
            pytrends.build_payload(keywords[:5], timeframe=timeframe, geo=geo)
            df = pytrends.interest_over_time()
        except Exception as e:
            logger.warning(f"Google Trends error: {e}")
            return {}

        if df.empty:
            return {}

        result = {}
        for kw in keywords:
            if kw not in df.columns:
                continue
            series = df[kw].reset_index()
            result[kw] = [
                {
                    "keyword": kw,
                    "timestamp": row["date"].isoformat(),
                    "interest": int(row[kw]),
                }
                for _, row in series.iterrows()
            ]
        return result


# ─── Alternative Venues ───────────────────────────────────────────────────────

class KalshiClient:
    """
    Kalshi prediction market API client.
    Used for cross-venue arbitrage analysis.
    """

    def __init__(self):
        settings = get_settings()
        av = settings.data_sources.alternative_venues
        self.base_url = av.kalshi_api_url
        self.api_key = av.kalshi_api_key

    async def get_markets(self, limit: int = 200) -> list[dict[str, Any]]:
        """Fetch active Kalshi markets."""
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=20.0, headers=headers) as client:
            resp = await client.get(
                f"{self.base_url}/markets",
                params={"limit": limit, "status": "open"},
            )
            if resp.status_code == 200:
                return resp.json().get("markets", [])
            logger.warning(f"Kalshi API returned {resp.status_code}")
            return []

    async def get_market(self, ticker: str) -> Optional[dict[str, Any]]:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(f"{self.base_url}/markets/{ticker}")
            if resp.status_code == 200:
                return resp.json().get("market")
            return None


class MetaculusClient:
    """Metaculus API client for cross-venue probability comparison."""

    def __init__(self):
        settings = get_settings()
        self.base_url = settings.data_sources.alternative_venues.metaculus_api_url

    async def get_questions(
        self,
        limit: int = 100,
        order_by: str = "-weekly_movement",
    ) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                f"{self.base_url}/questions/",
                params={
                    "limit": limit,
                    "order_by": order_by,
                    "status": "open",
                    "format": "json",
                },
            )
            resp.raise_for_status()
            return resp.json().get("results", [])

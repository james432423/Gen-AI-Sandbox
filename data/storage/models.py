"""
SQLAlchemy ORM models for all PolyQuant data entities.
Compatible with both PostgreSQL (TimescaleDB) and DuckDB via abstraction.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


# ─── Markets ──────────────────────────────────────────────────────────────────

class Market(Base):
    """Polymarket prediction market."""
    __tablename__ = "markets"

    id = Column(String(100), primary_key=True)          # Polymarket condition_id
    question = Column(Text, nullable=False)
    category = Column(String(100))
    description = Column(Text)
    outcomes = Column(Text)                              # JSON: ["Yes", "No"] etc.
    resolution_source = Column(Text)
    start_time = Column(DateTime(timezone=True))
    end_time = Column(DateTime(timezone=True))
    resolution_time = Column(DateTime(timezone=True))
    resolved = Column(Boolean, default=False)
    resolution_value = Column(Float)                    # 0.0 or 1.0 for binary
    active = Column(Boolean, default=True)
    volume_usd = Column(Float, default=0.0)
    liquidity_usd = Column(Float, default=0.0)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    updated_at = Column(DateTime(timezone=True), onupdate=datetime.utcnow)

    # Relationships
    snapshots = relationship("MarketSnapshot", back_populates="market")
    trades = relationship("Trade", back_populates="market")
    order_books = relationship("OrderBookSnapshot", back_populates="market")

    __table_args__ = (
        Index("idx_markets_category", "category"),
        Index("idx_markets_resolved", "resolved"),
        Index("idx_markets_end_time", "end_time"),
    )


class Token(Base):
    """Individual outcome token in a market (e.g. YES, NO)."""
    __tablename__ = "tokens"

    id = Column(String(100), primary_key=True)          # token_id from Polymarket
    market_id = Column(String(100), ForeignKey("markets.id"), nullable=False)
    outcome = Column(String(50), nullable=False)         # "Yes" / "No" / "Candidate A"
    outcome_index = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (
        Index("idx_tokens_market", "market_id"),
    )


# ─── Price & Volume Time Series ───────────────────────────────────────────────

class MarketSnapshot(Base):
    """
    OHLCV-style snapshot of a market at a point in time.
    TimescaleDB hypertable candidate — partition on timestamp.
    """
    __tablename__ = "market_snapshots"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    market_id = Column(String(100), ForeignKey("markets.id"), nullable=False)
    token_id = Column(String(100), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)

    # Price fields (probability 0–1)
    price = Column(Float, nullable=False)               # Mid price
    best_bid = Column(Float)
    best_ask = Column(Float)
    spread = Column(Float)                              # ask - bid
    price_open = Column(Float)                          # Candle open
    price_high = Column(Float)
    price_low = Column(Float)
    price_close = Column(Float)

    # Volume
    volume_usd = Column(Float, default=0.0)
    num_trades = Column(Integer, default=0)
    liquidity_usd = Column(Float)

    # Derived
    implied_probability = Column(Float)                # = price (for binary)
    log_odds = Column(Float)                           # logit(price)

    market = relationship("Market", back_populates="snapshots")

    __table_args__ = (
        Index("idx_snapshots_market_time", "market_id", "timestamp"),
        Index("idx_snapshots_token_time", "token_id", "timestamp"),
    )


class Trade(Base):
    """Individual trade / tick."""
    __tablename__ = "trades"

    id = Column(String(200), primary_key=True)          # trade_id from exchange
    market_id = Column(String(100), ForeignKey("markets.id"), nullable=False)
    token_id = Column(String(100), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)

    price = Column(Float, nullable=False)
    size = Column(Float, nullable=False)                # Shares
    side = Column(String(10))                           # "BUY" / "SELL"
    usd_volume = Column(Float)

    # Aggressor direction (derived via Lee-Ready rule or exchange flag)
    aggressor_side = Column(String(10))

    # On-chain
    tx_hash = Column(String(100))
    maker_address = Column(String(100))
    taker_address = Column(String(100))

    market = relationship("Market", back_populates="trades")

    __table_args__ = (
        Index("idx_trades_market_time", "market_id", "timestamp"),
        Index("idx_trades_token_time", "token_id", "timestamp"),
        Index("idx_trades_maker", "maker_address"),
        Index("idx_trades_taker", "taker_address"),
    )


class OrderBookSnapshot(Base):
    """
    Order book depth snapshot.
    Stores top N bids and asks as JSON arrays.
    """
    __tablename__ = "orderbook_snapshots"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    market_id = Column(String(100), ForeignKey("markets.id"), nullable=False)
    token_id = Column(String(100), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)

    # JSON arrays: [[price, size], [price, size], ...]
    bids = Column(Text)                                 # JSON
    asks = Column(Text)                                 # JSON
    levels = Column(Integer, default=10)

    # Derived microstructure metrics
    mid_price = Column(Float)
    spread = Column(Float)
    order_book_imbalance = Column(Float)               # (bid_vol - ask_vol) / total
    bid_depth_usd = Column(Float)
    ask_depth_usd = Column(Float)
    weighted_mid = Column(Float)                       # Volume-weighted mid

    market = relationship("Market", back_populates="order_books")

    __table_args__ = (
        Index("idx_ob_market_time", "market_id", "timestamp"),
    )


# ─── External Data ────────────────────────────────────────────────────────────

class NewsArticle(Base):
    """News article with timestamp and NLP-extracted signals."""
    __tablename__ = "news_articles"

    id = Column(String(200), primary_key=True)
    source = Column(String(100))                        # "newsapi" / "gdelt"
    published_at = Column(DateTime(timezone=True), nullable=False, index=True)
    title = Column(Text)
    description = Column(Text)
    url = Column(Text)
    author = Column(String(200))

    # NLP signals
    sentiment_score = Column(Float)                    # -1 to 1
    sentiment_magnitude = Column(Float)
    entities = Column(Text)                            # JSON: extracted entities
    keywords = Column(Text)                            # JSON: top keywords
    topic_cluster = Column(Integer)                    # Topic model cluster

    # Market relevance
    related_market_ids = Column(Text)                  # JSON: [market_id, ...]
    relevance_score = Column(Float)

    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)


class SocialMention(Base):
    """Social media mention (Twitter, Reddit) relevant to a market."""
    __tablename__ = "social_mentions"

    id = Column(String(200), primary_key=True)
    platform = Column(String(50))                      # "twitter" / "reddit"
    posted_at = Column(DateTime(timezone=True), nullable=False, index=True)
    text = Column(Text)
    author = Column(String(200))
    author_followers = Column(Integer)

    # Engagement
    likes = Column(Integer, default=0)
    reposts = Column(Integer, default=0)
    replies = Column(Integer, default=0)
    engagement_score = Column(Float)

    # NLP
    sentiment_score = Column(Float)
    keywords = Column(Text)                            # JSON
    related_market_ids = Column(Text)                  # JSON

    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (
        Index("idx_social_platform_time", "platform", "posted_at"),
    )


class GoogleTrendData(Base):
    """Google Trends interest-over-time data."""
    __tablename__ = "google_trends"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    keyword = Column(String(200), nullable=False)
    market_id = Column(String(100))
    timestamp = Column(DateTime(timezone=True), nullable=False)
    interest = Column(Integer)                         # 0–100

    __table_args__ = (
        UniqueConstraint("keyword", "timestamp", name="uq_trends_keyword_time"),
        Index("idx_trends_keyword_time", "keyword", "timestamp"),
    )


# ─── Wallet / Flow Data ───────────────────────────────────────────────────────

class Wallet(Base):
    """Aggregated wallet-level statistics."""
    __tablename__ = "wallets"

    address = Column(String(100), primary_key=True)
    first_seen = Column(DateTime(timezone=True))
    last_seen = Column(DateTime(timezone=True))

    # Trading stats
    total_trades = Column(Integer, default=0)
    total_volume_usd = Column(Float, default=0.0)
    markets_traded = Column(Integer, default=0)
    win_rate = Column(Float)                           # Fraction of positions that resolved favorably
    pnl_usd = Column(Float)                           # Estimated P&L

    # Scores
    sharpness_score = Column(Float)                    # Composite sharp score (0–1)
    predictive_accuracy = Column(Float)               # Accuracy before repricing
    early_mover_score = Column(Float)                 # Trades before major moves
    cluster_id = Column(Integer)                       # KMeans cluster

    updated_at = Column(DateTime(timezone=True), onupdate=datetime.utcnow)

    __table_args__ = (
        Index("idx_wallets_sharpness", "sharpness_score"),
        Index("idx_wallets_cluster", "cluster_id"),
    )


class WalletTrade(Base):
    """Individual wallet trade for flow analysis (denormalized from Trade)."""
    __tablename__ = "wallet_trades"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    wallet_address = Column(String(100), ForeignKey("wallets.address"), nullable=False)
    trade_id = Column(String(200), ForeignKey("trades.id"))
    market_id = Column(String(100), nullable=False)
    token_id = Column(String(100))
    timestamp = Column(DateTime(timezone=True), nullable=False)
    side = Column(String(10))
    price = Column(Float)
    size = Column(Float)
    usd_value = Column(Float)

    # Post-trade performance tracking
    price_1h_later = Column(Float)
    price_4h_later = Column(Float)
    price_24h_later = Column(Float)
    resolution_price = Column(Float)
    trade_pnl_usd = Column(Float)

    __table_args__ = (
        Index("idx_wt_wallet_time", "wallet_address", "timestamp"),
        Index("idx_wt_market_time", "market_id", "timestamp"),
    )


# ─── Signals & Alpha ──────────────────────────────────────────────────────────

class Signal(Base):
    """Generated trading signal from any module."""
    __tablename__ = "signals"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    market_id = Column(String(100), nullable=False)
    token_id = Column(String(100))
    timestamp = Column(DateTime(timezone=True), nullable=False)

    module = Column(String(100))                       # Which module generated this
    signal_type = Column(String(100))                  # e.g. "overreaction_fade"
    direction = Column(String(10))                     # "LONG" / "SHORT"
    strength = Column(Float)                           # 0–1 probability/confidence
    expected_edge_bps = Column(Float)
    horizon_hours = Column(Float)                      # Expected holding period

    # Metadata
    features = Column(Text)                            # JSON: input features
    notes = Column(Text)

    # Realized outcome (filled in after resolution/close)
    realized_pnl_bps = Column(Float)
    was_correct = Column(Boolean)

    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (
        Index("idx_signals_market_time", "market_id", "timestamp"),
        Index("idx_signals_module", "module"),
    )


class BacktestResult(Base):
    """Results from a backtest run."""
    __tablename__ = "backtest_results"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    run_id = Column(String(100), nullable=False)
    module = Column(String(100))
    signal_type = Column(String(100))
    run_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    # Parameters
    params = Column(Text)                              # JSON

    # Performance metrics
    total_trades = Column(Integer)
    win_rate = Column(Float)
    sharpe_ratio = Column(Float)
    calmar_ratio = Column(Float)
    max_drawdown = Column(Float)
    annualized_return = Column(Float)
    total_return = Column(Float)
    turnover_daily = Column(Float)

    # Cost-adjusted
    gross_sharpe = Column(Float)
    net_sharpe = Column(Float)
    net_return = Column(Float)

    # Walk-forward stats
    oos_sharpe = Column(Float)
    is_oos_correlation = Column(Float)                 # Signal decay indicator

    notes = Column(Text)

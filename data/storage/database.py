"""
Database abstraction layer.

Provides:
  - DuckDB connection for fast analytical queries (research layer)
  - SQLAlchemy engine for PostgreSQL (production layer)
  - Repository pattern for each entity type
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generator, Optional

import duckdb
import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from data.storage.models import Base
from polyquant.config import get_settings
from polyquant.logging_config import get_logger

logger = get_logger(__name__)


# ─── DuckDB Research Layer ─────────────────────────────────────────────────────

class DuckDBConnection:
    """
    Thread-local DuckDB connection pool for analytical queries.
    DuckDB is single-writer / multi-reader — ideal for research notebooks.
    """

    _instance: Optional["DuckDBConnection"] = None

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn: Optional[duckdb.DuckDBPyConnection] = None

    @classmethod
    def get_instance(cls) -> "DuckDBConnection":
        if cls._instance is None:
            settings = get_settings()
            cls._instance = cls(settings.database.duckdb.path)
        return cls._instance

    def connect(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = duckdb.connect(self.db_path)
            self._install_extensions()
            logger.info(f"DuckDB connected: {self.db_path}")
        return self._conn

    def _install_extensions(self) -> None:
        conn = self._conn
        for ext in ["httpfs", "json"]:
            try:
                conn.execute(f"INSTALL {ext}; LOAD {ext};")
            except Exception:
                pass  # Already installed

    @contextmanager
    def cursor(self) -> Generator[duckdb.DuckDBPyConnection, None, None]:
        conn = self.connect()
        try:
            yield conn
        except Exception as e:
            logger.error(f"DuckDB error: {e}")
            raise

    def query(self, sql: str, params: dict | None = None) -> pd.DataFrame:
        """Execute SQL and return a Pandas DataFrame."""
        with self.cursor() as conn:
            if params:
                return conn.execute(sql, list(params.values())).df()
            return conn.execute(sql).df()

    def execute(self, sql: str, params: list | None = None) -> None:
        with self.cursor() as conn:
            conn.execute(sql, params or [])

    def init_schema(self) -> None:
        """Create all tables in DuckDB from the schema SQL file."""
        schema_path = Path(__file__).parent / "schema_duckdb.sql"
        if schema_path.exists():
            with open(schema_path) as f:
                sql = f.read()
            with self.cursor() as conn:
                conn.executescript(sql)
            logger.info("DuckDB schema initialized")

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None


def get_duckdb() -> DuckDBConnection:
    return DuckDBConnection.get_instance()


# ─── PostgreSQL Production Layer ───────────────────────────────────────────────

class PostgreSQLDatabase:
    """SQLAlchemy-based PostgreSQL session manager."""

    _instance: Optional["PostgreSQLDatabase"] = None

    def __init__(self, url: str, pool_size: int = 10, max_overflow: int = 20):
        self.url = url
        self.engine = create_engine(
            url,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_pre_ping=True,
            echo=False,
        )
        self.SessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=self.engine
        )

    @classmethod
    def get_instance(cls) -> "PostgreSQLDatabase":
        if cls._instance is None:
            settings = get_settings()
            pg = settings.database.postgres
            cls._instance = cls(
                url=pg.url,
                pool_size=pg.pool_size,
                max_overflow=pg.max_overflow,
            )
        return cls._instance

    def init_schema(self) -> None:
        """Create all SQLAlchemy-defined tables."""
        Base.metadata.create_all(self.engine)
        logger.info("PostgreSQL schema initialized")

    def enable_timescaledb(self) -> None:
        """Enable TimescaleDB extension and convert hypertables."""
        hypertables = [
            ("market_snapshots", "timestamp"),
            ("trades", "timestamp"),
            ("orderbook_snapshots", "timestamp"),
            ("signals", "timestamp"),
        ]
        with self.engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;"))
            for table, time_col in hypertables:
                try:
                    conn.execute(
                        text(
                            f"SELECT create_hypertable('{table}', '{time_col}', "
                            f"if_not_exists => TRUE, migrate_data => TRUE);"
                        )
                    )
                    logger.info(f"Hypertable enabled: {table}")
                except Exception as e:
                    logger.warning(f"Hypertable {table}: {e}")
            conn.commit()

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        db = self.SessionLocal()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()


def get_postgres() -> PostgreSQLDatabase:
    return PostgreSQLDatabase.get_instance()


# ─── Unified Repository ────────────────────────────────────────────────────────

class MarketRepository:
    """CRUD operations for markets using DuckDB for read, Postgres for write."""

    def __init__(self, ddb: DuckDBConnection, pg: Optional[PostgreSQLDatabase] = None):
        self.ddb = ddb
        self.pg = pg

    def upsert_market(self, market: dict[str, Any]) -> None:
        sql = """
        INSERT OR REPLACE INTO markets
            (id, question, category, description, outcomes,
             resolution_source, start_time, end_time, active,
             volume_usd, liquidity_usd, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        self.ddb.execute(sql, [
            market.get("id"),
            market.get("question"),
            market.get("category"),
            market.get("description"),
            json.dumps(market.get("outcomes", [])),
            market.get("resolution_source"),
            market.get("start_time"),
            market.get("end_time"),
            market.get("active", True),
            market.get("volume_usd", 0.0),
            market.get("liquidity_usd", 0.0),
            datetime.utcnow().isoformat(),
        ])

    def get_active_markets(self, min_volume: float = 0.0) -> pd.DataFrame:
        return self.ddb.query(
            "SELECT * FROM markets WHERE active = true AND volume_usd >= ?",
            {"min_volume": min_volume},
        )

    def get_market(self, market_id: str) -> Optional[dict]:
        df = self.ddb.query(
            "SELECT * FROM markets WHERE id = ?", {"id": market_id}
        )
        if df.empty:
            return None
        return df.iloc[0].to_dict()


class SnapshotRepository:
    """Market snapshot CRUD."""

    def __init__(self, ddb: DuckDBConnection):
        self.ddb = ddb

    def insert_snapshots(self, snapshots: list[dict[str, Any]]) -> None:
        if not snapshots:
            return
        df = pd.DataFrame(snapshots)
        self.ddb.connect().register("_snap_df", df)
        self.ddb.execute("INSERT OR IGNORE INTO market_snapshots SELECT * FROM _snap_df")

    def get_price_series(
        self,
        token_id: str,
        start: datetime,
        end: datetime,
        resample: str = "5min",
    ) -> pd.DataFrame:
        """Return resampled OHLCV price series."""
        df = self.ddb.query(
            """
            SELECT timestamp, price, volume_usd, best_bid, best_ask, spread
            FROM market_snapshots
            WHERE token_id = ?
              AND timestamp BETWEEN ? AND ?
            ORDER BY timestamp
            """,
            {"token_id": token_id, "start": start, "end": end},
        )
        if df.empty:
            return df
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
        if resample:
            df = df.resample(resample).agg({
                "price": ["first", "max", "min", "last"],
                "volume_usd": "sum",
                "best_bid": "last",
                "best_ask": "last",
                "spread": "mean",
            })
            df.columns = ["open", "high", "low", "close", "volume", "bid", "ask", "spread"]
        return df


class TradeRepository:
    """Trade tick CRUD."""

    def __init__(self, ddb: DuckDBConnection):
        self.ddb = ddb

    def insert_trades(self, trades: list[dict[str, Any]]) -> None:
        if not trades:
            return
        df = pd.DataFrame(trades)
        self.ddb.connect().register("_trade_df", df)
        self.ddb.execute("INSERT OR IGNORE INTO trades SELECT * FROM _trade_df")

    def get_trades(
        self,
        market_id: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        return self.ddb.query(
            """
            SELECT * FROM trades
            WHERE market_id = ?
              AND timestamp BETWEEN ? AND ?
            ORDER BY timestamp
            """,
            {"market_id": market_id, "start": start, "end": end},
        )


class SignalRepository:
    """Signal CRUD and retrieval."""

    def __init__(self, ddb: DuckDBConnection):
        self.ddb = ddb

    def insert_signal(self, signal: dict[str, Any]) -> None:
        sql = """
        INSERT INTO signals
            (market_id, token_id, timestamp, module, signal_type,
             direction, strength, expected_edge_bps, horizon_hours, features, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        self.ddb.execute(sql, [
            signal.get("market_id"),
            signal.get("token_id"),
            signal.get("timestamp", datetime.utcnow().isoformat()),
            signal.get("module"),
            signal.get("signal_type"),
            signal.get("direction"),
            signal.get("strength"),
            signal.get("expected_edge_bps"),
            signal.get("horizon_hours"),
            json.dumps(signal.get("features", {})),
            signal.get("notes"),
        ])

    def get_recent_signals(self, hours: int = 24, min_strength: float = 0.5) -> pd.DataFrame:
        return self.ddb.query(
            """
            SELECT * FROM signals
            WHERE timestamp >= NOW() - INTERVAL (? || ' hours')
              AND strength >= ?
            ORDER BY strength DESC, timestamp DESC
            """,
            {"hours": hours, "min_strength": min_strength},
        )

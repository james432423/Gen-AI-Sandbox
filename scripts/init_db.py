"""
Initialize PolyQuant database schema.
Run once before first use: python scripts/init_db.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.storage.database import get_duckdb
from polyquant.logging_config import get_logger, setup_logging

setup_logging()
logger = get_logger("init_db")


def main():
    logger.info("Initializing PolyQuant database...")

    # DuckDB (research layer — always available)
    ddb = get_duckdb()
    ddb.connect()
    ddb.init_schema()
    logger.info("✓ DuckDB schema initialized")

    # Optionally init PostgreSQL
    try:
        from data.storage.database import get_postgres
        pg = get_postgres()
        pg.init_schema()

        # Try to enable TimescaleDB
        try:
            pg.enable_timescaledb()
            logger.info("✓ TimescaleDB hypertables enabled")
        except Exception as e:
            logger.warning(f"TimescaleDB not available (non-critical): {e}")

        logger.info("✓ PostgreSQL schema initialized")
    except Exception as e:
        logger.warning(f"PostgreSQL not available (using DuckDB only): {e}")

    logger.info("Database initialization complete!")
    logger.info("Next: Run 'python scripts/ingest.py --lookback 90' to populate data")


if __name__ == "__main__":
    main()

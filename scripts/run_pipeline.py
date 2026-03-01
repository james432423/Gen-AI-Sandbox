"""
Main pipeline runner — for scheduled / Docker deployment.
Runs all ingestion + module cycles on a schedule.
"""

import asyncio
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import schedule
import time

from data.pipeline.orchestrator import DataPipeline
from polyquant.logging_config import get_logger, setup_logging

setup_logging()
logger = get_logger("run_pipeline")
pipeline = DataPipeline()
_running = True


def handle_shutdown(signum, frame):
    global _running
    logger.info("Shutdown signal received")
    _running = False


signal.signal(signal.SIGTERM, handle_shutdown)
signal.signal(signal.SIGINT, handle_shutdown)


async def startup():
    """One-time startup tasks."""
    pipeline.initialize()
    logger.info("Syncing markets from Polymarket...")
    n = await pipeline.sync_markets()
    logger.info(f"Found {n} markets. Starting continuous ingestion.")


def main():
    asyncio.run(startup())
    pipeline.schedule_jobs()
    logger.info("Pipeline running. Press Ctrl+C to stop.")

    while _running:
        schedule.run_pending()
        time.sleep(1)

    logger.info("Pipeline stopped cleanly.")


if __name__ == "__main__":
    main()

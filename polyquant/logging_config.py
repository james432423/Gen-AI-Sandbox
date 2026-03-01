"""Structured logging setup using loguru."""

import logging
import sys
from pathlib import Path

from loguru import logger

from polyquant.config import get_settings


def setup_logging() -> None:
    """Configure loguru for structured, leveled logging."""
    settings = get_settings()
    log_cfg = settings.logging

    # Remove default loguru handler
    logger.remove()

    # Console handler — human-readable
    logger.add(
        sys.stdout,
        level=log_cfg.level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<cyan>{name}</cyan> | "
               "<level>{level: <8}</level> | "
               "{message}",
        colorize=True,
    )

    # File handler — JSON-structured for parsing
    log_file = Path(log_cfg.file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.add(
        str(log_file),
        level=log_cfg.level,
        rotation=log_cfg.max_bytes,
        retention=log_cfg.backup_count,
        serialize=True,  # JSON output
        enqueue=True,    # Thread-safe
    )

    # Intercept standard library logging
    class InterceptHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                level = logger.level(record.levelname).name
            except ValueError:
                level = record.levelno
            frame, depth = sys._getframe(6), 6
            while frame and frame.f_code.co_filename == logging.__file__:
                frame = frame.f_back  # type: ignore[assignment]
                depth += 1
            logger.opt(depth=depth, exception=record.exc_info).log(
                level, record.getMessage()
            )

    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)


def get_logger(name: str):
    """Get a named logger."""
    return logger.bind(module=name)

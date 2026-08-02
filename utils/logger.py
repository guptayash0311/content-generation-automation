"""
Structured logging setup for the AI Content Intelligence Platform.

Provides a factory function that returns loggers with consistent formatting.
Every log record includes: timestamp (ISO 8601), level, logger name, message.

Usage:
    from utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Starting %s", operation)
"""

from __future__ import annotations

import logging
import sys
from typing import Optional


_FORMATTER = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """
    Return a configured Logger for the given component name.

    Loggers are cached by the logging module — calling this multiple times
    with the same name returns the same instance. A StreamHandler is added
    only if the logger has no handlers yet (prevents duplicate output).

    Args:
        name: Typically `__name__` of the calling module.
        level: Optional level override ('DEBUG', 'INFO', etc.).

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_FORMATTER)
        logger.addHandler(handler)

    if level:
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    elif logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)

    logger.propagate = False
    return logger


def configure_root_logger(level: str = "INFO") -> None:
    """
    Configure the root logger once at application startup.

    Call this from main.py before any other logging calls.
    All module loggers will inherit the root level unless they
    set their own.

    Args:
        level: Logging level string ('DEBUG', 'INFO', 'WARNING', 'ERROR').
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    # Silence noisy third-party loggers
    for noisy in ("urllib3", "httpx", "openai", "httpcore", "feedparser"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

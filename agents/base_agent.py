"""
BaseAgent — Abstract base class for all platform agents.

Provides:
- A named logger scoped to the agent (e.g. 'agents.ResearchAgent')
- _log_start / _log_end helpers for consistent operation timing
- _log_error helper for structured error logging

All agents inherit from this class. Subclasses receive a concrete name
and implement their own public interface (no abstract run() is enforced
at the base level — each agent has a different signature).
"""

from __future__ import annotations

import time
from abc import ABC

from utils.logger import get_logger


class BaseAgent(ABC):
    """
    Abstract base for all agents in the AI Content Intelligence Platform.

    Provides structured logging and timing utilities. Subclasses should
    call _log_start at the top of their primary method and _log_end at
    the bottom to automatically track execution time.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.logger = get_logger(f"agents.{name}")

    def _log_start(self, operation: str) -> float:
        """
        Log the start of an operation and return a monotonic start timestamp.

        Args:
            operation: Short description of the operation (e.g. 'collect_all_sources').

        Returns:
            Monotonic timestamp to pass to _log_end.
        """
        self.logger.info("[%s] ▶ %s", self.name, operation)
        return time.monotonic()

    def _log_end(self, operation: str, start_time: float) -> float:
        """
        Log the completion of an operation with elapsed wall-clock time.

        Args:
            operation: Same description used in _log_start.
            start_time: Timestamp returned by _log_start.

        Returns:
            Elapsed seconds.
        """
        elapsed = time.monotonic() - start_time
        self.logger.info("[%s] ✓ %s completed in %.2fs", self.name, operation, elapsed)
        return elapsed

    def _log_error(self, operation: str, error: Exception) -> None:
        """
        Log an error that occurred during an operation.

        Args:
            operation: Operation during which the error occurred.
            error: The exception that was raised.
        """
        self.logger.error(
            "[%s] ✗ Error in '%s': %s",
            self.name, operation, error,
            exc_info=True,
        )

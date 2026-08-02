"""
Retry decorator with exponential backoff.

Provides a configurable decorator that wraps any callable, retrying it on
failure with increasing delays. Designed for transient errors in network
calls (RSS, HTTP, SMTP, OpenRouter).

Usage:
    from utils.retry import with_retry

    @with_retry(max_attempts=3, base_delay=2.0, exceptions=(requests.HTTPError,))
    def my_network_call():
        ...
"""

from __future__ import annotations

import functools
import time
from typing import Callable, Optional, Type, TypeVar

from utils.logger import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable)


def with_retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff_factor: float = 2.0,
    exceptions: tuple[Type[Exception], ...] = (Exception,),
    on_failure: Optional[Callable[[Exception, int], None]] = None,
) -> Callable[[F], F]:
    """
    Decorator factory — retries a function on specified exceptions with exponential backoff.

    Args:
        max_attempts: Total attempts including the initial call (min=1).
        base_delay: Seconds to wait before the first retry.
        max_delay: Maximum delay cap — delays never exceed this value.
        backoff_factor: Multiplier applied to the delay after each failure.
        exceptions: Tuple of exception types that trigger a retry.
            Other exceptions propagate immediately without retrying.
        on_failure: Optional callback invoked on each failure:
            ``on_failure(exception, attempt_number)`` — useful for metrics.

    Returns:
        Decorator that wraps the target function with retry logic.

    Example:
        delay schedule with base=1.0 and factor=2.0:
        attempt 1 fails → sleep 1s
        attempt 2 fails → sleep 2s
        attempt 3 fails → raise
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            delay = base_delay
            last_exception: Optional[Exception] = None

            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exception = exc

                    if on_failure is not None:
                        try:
                            on_failure(exc, attempt)
                        except Exception:
                            pass  # Never let the callback crash the retry loop

                    if attempt < max_attempts:
                        sleep_time = min(delay, max_delay)
                        logger.warning(
                            "Attempt %d/%d failed for '%s': %s. Retrying in %.1fs.",
                            attempt,
                            max_attempts,
                            func.__qualname__,
                            exc,
                            sleep_time,
                        )
                        time.sleep(sleep_time)
                        delay *= backoff_factor
                    else:
                        logger.error(
                            "All %d attempts exhausted for '%s'. Last error: %s",
                            max_attempts,
                            func.__qualname__,
                            exc,
                        )

            raise last_exception  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator

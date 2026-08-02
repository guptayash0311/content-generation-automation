"""
Date windowing helpers for the AI Content Intelligence Platform.

Provides utilities for computing analysis time windows and formatting
timestamps consistently across all components.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def utcnow() -> datetime:
    """Return the current UTC datetime (always timezone-aware)."""
    return datetime.now(timezone.utc)


def window_start(hours: int) -> datetime:
    """
    Return the UTC datetime that marks the start of a time window.

    Args:
        hours: Window size in hours.

    Returns:
        Current UTC time minus `hours` hours.
    """
    return utcnow() - timedelta(hours=hours)


def weekly_window() -> tuple[datetime, datetime]:
    """
    Return (start, end) for the Weekly Content Radar analysis window.

    The weekly window covers the previous 7 days (168 hours).

    Returns:
        Tuple of (7 days ago UTC, now UTC).
    """
    end = utcnow()
    start = end - timedelta(days=7)
    return start, end


def priority_window() -> tuple[datetime, datetime]:
    """
    Return (start, end) for the Priority Content Radar analysis window.

    The priority window covers the previous 72 hours (3 days).

    Returns:
        Tuple of (72 hours ago UTC, now UTC).
    """
    end = utcnow()
    start = end - timedelta(hours=72)
    return start, end


def format_display(dt: datetime) -> str:
    """
    Format a datetime for human-readable display in email templates.

    Example: "July 14, 2025 at 02:30 UTC"
    """
    return dt.strftime("%B %d, %Y at %H:%M UTC")


def format_iso(dt: datetime) -> str:
    """Format a datetime as ISO 8601 string for database storage."""
    return dt.isoformat()


def format_short_date(dt: datetime) -> str:
    """Format a datetime as a compact date string. Example: '2025-07-14'"""
    return dt.strftime("%Y-%m-%d")

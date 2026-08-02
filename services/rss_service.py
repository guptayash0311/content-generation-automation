"""
RSS/Atom feed reader service.

Provides a clean, error-tolerant interface for fetching and parsing
RSS or Atom feeds using feedparser + requests. All failures are logged
and a safe empty list is returned — the caller never receives an exception.

Design:
- Uses `requests` for HTTP (better timeout control than feedparser's built-in fetch).
- `feedparser` handles the actual parsing of the downloaded content.
- Retry is applied to the HTTP download only (not to parsing).
- Each call to `fetch()` is independent — one feed failing never affects others.
"""

from __future__ import annotations

import calendar
from datetime import datetime, timezone
from typing import Optional

import feedparser
import requests

from utils.logger import get_logger
from utils.retry import with_retry
from utils.text_utils import clean_html, truncate

logger = get_logger(__name__)

# Safety cap — prevents pathologically large feeds from bloating the pipeline
MAX_ENTRIES_PER_FEED = 50


class FeedEntry:
    """
    Lightweight, parsed representation of a single feed entry.

    Exists as an intermediate type between feedparser's raw data and
    the domain NewsItem model. Collectors in ResearchAgent convert these
    to NewsItem instances.
    """

    __slots__ = ("title", "summary", "url", "published_at", "tags", "raw_content")

    def __init__(
        self,
        title: str,
        summary: str,
        url: str,
        published_at: datetime,
        tags: list[str],
        raw_content: Optional[str],
    ) -> None:
        self.title = title
        self.summary = summary
        self.url = url
        self.published_at = published_at
        self.tags = tags
        self.raw_content = raw_content


class RSSService:
    """
    Fetches and parses RSS/Atom feeds.

    Instantiate once and call `fetch()` for each feed URL. Each call is
    completely independent.
    """

    def __init__(self, timeout: int = 30) -> None:
        self._timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0.0.0 Safari/537.36"
            )
        })


    def fetch(self, url: str, source_name: str = "") -> list[FeedEntry]:
        """
        Fetch and parse a single RSS/Atom feed URL.

        Args:
            url: The RSS/Atom feed URL to fetch.
            source_name: Human-readable label for logging and error messages.

        Returns:
            List of FeedEntry objects. Empty on any failure.
        """
        label = source_name or url
        try:
            return self._fetch_internal(url, label)
        except Exception as exc:
            logger.error("Feed fetch failed for '%s': %s", label, exc)
            return []

    @with_retry(
        max_attempts=3,
        base_delay=2.0,
        max_delay=15.0,
        exceptions=(requests.RequestException, OSError),
    )
    def _fetch_internal(self, url: str, label: str) -> list[FeedEntry]:
        """Internal fetch with retry applied to HTTP layer only."""
        logger.debug("Fetching feed: %s", url)

        response = self._session.get(url, timeout=self._timeout)
        response.raise_for_status()

        feed = feedparser.parse(response.content)

        if feed.bozo and not feed.entries:
            logger.warning(
                "Feed '%s' returned a malformed document (bozo=%s). Skipping.",
                label, getattr(feed, "bozo_exception", "unknown"),
            )
            return []

        entries: list[FeedEntry] = []
        for raw_entry in feed.entries[:MAX_ENTRIES_PER_FEED]:
            entry = self._parse_entry(raw_entry)
            if entry is not None:
                entries.append(entry)

        logger.info("Feed '%s': fetched %d valid entries.", label, len(entries))
        return entries

    def _parse_entry(self, entry) -> Optional[FeedEntry]:
        """Parse a single feedparser entry dict into a FeedEntry."""
        try:
            title = clean_html(getattr(entry, "title", "")).strip()
            if not title:
                return None

            url = getattr(entry, "link", "")
            if not url or not url.startswith("http"):
                return None

            # Summary: prefer .summary, fall back to .content[0]
            summary_raw = getattr(entry, "summary", "")
            if not summary_raw:
                content_list = getattr(entry, "content", [])
                summary_raw = content_list[0].get("value", "") if content_list else ""
            summary = truncate(clean_html(summary_raw), max_length=600)

            published_at = self._parse_date(entry)

            tags = [
                tag.term
                for tag in getattr(entry, "tags", [])
                if hasattr(tag, "term") and tag.term
            ]

            # Full content for richer analysis (if available)
            content_list = getattr(entry, "content", [])
            raw_content: Optional[str] = None
            if content_list:
                raw_content = truncate(
                    clean_html(content_list[0].get("value", "")), max_length=2000
                )

            return FeedEntry(
                title=title,
                summary=summary,
                url=url,
                published_at=published_at,
                tags=tags,
                raw_content=raw_content,
            )
        except Exception as exc:
            logger.debug("Skipping malformed entry: %s", exc)
            return None

    @staticmethod
    def _parse_date(entry) -> datetime:
        """
        Extract the publication datetime from a feedparser entry.

        Tries published_parsed, then updated_parsed, then created_parsed.
        Falls back to current UTC time if no date is available.
        """
        for attr in ("published_parsed", "updated_parsed", "created_parsed"):
            time_struct = getattr(entry, attr, None)
            if time_struct is not None:
                try:
                    timestamp = calendar.timegm(time_struct)
                    return datetime.fromtimestamp(timestamp, tz=timezone.utc)
                except (OverflowError, OSError, ValueError):
                    continue
        return datetime.now(timezone.utc)

"""
NewsItem — The universal normalised representation of any collected piece of content.

All research sources (RSS feeds, APIs, scrapers) normalise their output into
this model before it enters the analysis pipeline. No raw dictionaries pass
between components.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class NewsItem(BaseModel):
    """
    Immutable, normalised representation of a single collected content item.

    Every research source — RSS feeds, APIs, scrapers — must produce NewsItem
    instances. The model is frozen (immutable) once created.

    Create instances via the `NewsItem.create()` factory, which auto-generates
    the ID from the URL.
    """

    id: str = Field(description="SHA-256 digest of the URL, truncated to 16 hex chars")
    title: str = Field(description="Article or post title")
    summary: str = Field(description="Short description or first paragraph (≤600 chars)")
    url: str = Field(description="Canonical URL of the content")
    source: str = Field(
        description=(
            "Source identifier, e.g. 'arxiv_cs.AI', 'hackernews', "
            "'reddit_r_MachineLearning', 'openai'"
        )
    )
    published_at: datetime = Field(description="Publication timestamp — always UTC")
    tags: list[str] = Field(default_factory=list, description="Topic tags from the source")
    raw_content: Optional[str] = Field(
        default=None,
        description="Full text if available; used for richer LLM analysis",
    )

    model_config = {"frozen": True}  # Immutable after creation

    @field_validator("published_at", mode="before")
    @classmethod
    def ensure_utc(cls, v: datetime) -> datetime:
        """Ensure all timestamps are timezone-aware UTC."""
        if isinstance(v, datetime):
            if v.tzinfo is None:
                return v.replace(tzinfo=timezone.utc)
            return v.astimezone(timezone.utc)
        return v

    @classmethod
    def create(
        cls,
        *,
        title: str,
        summary: str,
        url: str,
        source: str,
        published_at: datetime,
        tags: Optional[list[str]] = None,
        raw_content: Optional[str] = None,
    ) -> "NewsItem":
        """
        Factory method — auto-generates the ID from the URL hash.

        Always use this factory instead of the constructor directly.

        Args:
            title: Article or post title.
            summary: Short description or first paragraph.
            url: Canonical URL (used to generate the unique ID).
            source: Source identifier string.
            published_at: Publication datetime (timezone-aware or naive UTC).
            tags: Optional list of topic tags.
            raw_content: Optional full text for deeper analysis.

        Returns:
            New immutable NewsItem instance.
        """
        item_id = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        return cls(
            id=item_id,
            title=title,
            summary=summary,
            url=url,
            source=source,
            published_at=published_at,
            tags=tags or [],
            raw_content=raw_content,
        )

    def is_within_window(self, hours: int) -> bool:
        """Return True if this item was published within the last `hours` hours."""
        now = datetime.now(timezone.utc)
        delta = now - self.published_at
        return delta.total_seconds() <= hours * 3600

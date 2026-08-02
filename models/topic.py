"""
Topic — A merged, deduplicated cluster of related NewsItems.

The TrendAnalysisAgent produces Topics by grouping NewsItems that discuss
the same underlying event, paper, or announcement. A Topic aggregates
evidence from multiple sources into a single coherent subject.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from models.news_item import NewsItem


class Topic(BaseModel):
    """
    A cluster of related NewsItems representing a single distinct subject or event.

    Multiple sources covering the same story are merged into one Topic.
    The TrendAnalysisAgent is responsible for creating Topic instances;
    all downstream agents consume them read-only.
    """

    topic_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="UUID4 unique identifier for this topic",
    )
    title: str = Field(description="Concise, descriptive title for this topic")
    summary: str = Field(
        description="Synthesised summary combining information from all source items"
    )
    sources: list[NewsItem] = Field(
        description="All NewsItems that contribute to this topic, ordered by relevance"
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Unified, deduplicated tags from all contributing sources",
    )
    content_category: str = Field(
        default="general",
        description=(
            "Topic category: 'research' | 'tool' | 'industry' | "
            "'engineering' | 'event' | 'general'"
        ),
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def primary_url(self) -> str:
        """URL of the most authoritative (first) source."""
        return self.sources[0].url if self.sources else ""

    @property
    def primary_source(self) -> str:
        """Source identifier of the most authoritative source."""
        return self.sources[0].source if self.sources else ""

    @property
    def source_count(self) -> int:
        """Number of distinct sources covering this topic."""
        return len({item.source for item in self.sources})

    @property
    def most_recent_publication(self) -> datetime:
        """Published date of the most recently published contributing item."""
        if not self.sources:
            return self.created_at
        return max(item.published_at for item in self.sources)

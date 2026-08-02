"""
Deduplication service — removes near-duplicate NewsItems before LLM analysis.

Implements two-tier structural deduplication:
  Tier 1: Exact URL match (hash-based, O(1) per item)
  Tier 2: Near-duplicate title detection (difflib SequenceMatcher, O(n²))

Semantic deduplication (e.g. two articles from different angles on the same story)
is delegated to the TrendAnalysisAgent, which uses LLM clustering.

This service is intentionally kept dependency-free (no LLM calls, no DB).
"""

from __future__ import annotations

import difflib

from models.news_item import NewsItem
from utils.logger import get_logger

logger = get_logger(__name__)

# Titles with similarity ratio >= this value are treated as near-duplicates.
# 0.82 is empirically chosen to catch "GPT-4o Launched" vs "OpenAI Launches GPT-4o"
# while not falsely deduplicating distinct stories with similar phrasing.
TITLE_SIMILARITY_THRESHOLD = 0.82


class DedupService:
    """
    Removes exact-URL and near-duplicate-title NewsItems from a collection.

    Input: flat list of NewsItem from all collectors.
    Output: deduplicated list, preserving first occurrence.

    Note: order is preserved. When a duplicate is detected, the first
    occurrence (earliest in the list) is kept.
    """

    def deduplicate(self, items: list[NewsItem]) -> list[NewsItem]:
        """
        Run both dedup passes on the input list.

        Args:
            items: Raw collected NewsItems (may contain duplicates).

        Returns:
            Deduplicated list preserving insertion order.
        """
        original_count = len(items)
        items = self._deduplicate_by_url(items)
        after_url_dedup = len(items)
        items = self._deduplicate_by_title(items)
        after_title_dedup = len(items)

        logger.info(
            "Dedup: %d → %d (url) → %d (title) items. Removed %d total.",
            original_count,
            after_url_dedup,
            after_title_dedup,
            original_count - after_title_dedup,
        )
        return items

    # ------------------------------------------------------------------
    # Tier 1: Exact URL dedup
    # ------------------------------------------------------------------

    def _deduplicate_by_url(self, items: list[NewsItem]) -> list[NewsItem]:
        """Remove items sharing an identical URL, keeping the first occurrence."""
        seen_urls: set[str] = set()
        unique: list[NewsItem] = []
        for item in items:
            canonical = item.url.rstrip("/").lower()
            if canonical not in seen_urls:
                seen_urls.add(canonical)
                unique.append(item)
        return unique

    # ------------------------------------------------------------------
    # Tier 2: Near-duplicate title dedup
    # ------------------------------------------------------------------

    def _deduplicate_by_title(self, items: list[NewsItem]) -> list[NewsItem]:
        """
        Remove items whose titles are highly similar to already-kept items.

        Uses difflib.SequenceMatcher for comparison. This is O(n²) but
        acceptable for our expected volume (<500 items per run).

        Items from the same source are never deduplicated against each other
        (different stories from the same outlet may legitimately share title words).
        """
        unique: list[NewsItem] = []
        for candidate in items:
            is_duplicate = False
            for kept in unique:
                # Skip same-source comparison to avoid false positives
                if candidate.source == kept.source:
                    continue
                ratio = difflib.SequenceMatcher(
                    None,
                    candidate.title.lower(),
                    kept.title.lower(),
                ).ratio()
                if ratio >= TITLE_SIMILARITY_THRESHOLD:
                    is_duplicate = True
                    logger.debug(
                        "Near-dup (%.2f): '%s' ≈ '%s'",
                        ratio,
                        candidate.title[:60],
                        kept.title[:60],
                    )
                    break
            if not is_duplicate:
                unique.append(candidate)
        return unique

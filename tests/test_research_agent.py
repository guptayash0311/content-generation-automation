"""Unit tests for DedupService."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from models.news_item import NewsItem
from services.dedup_service import DedupService


def _item(title: str, url: str, source: str = "test") -> NewsItem:
    return NewsItem.create(
        title=title,
        summary="Test summary",
        url=url,
        source=source,
        published_at=datetime.now(timezone.utc),
    )


class TestDedupService:

    def setup_method(self):
        self.service = DedupService()

    def test_removes_exact_url_duplicates(self):
        items = [
            _item("GPT-5 Launch", "https://openai.com/gpt-5"),
            _item("GPT-5 is Released", "https://openai.com/gpt-5"),  # same URL
            _item("Llama 4", "https://meta.ai/llama-4"),
        ]
        result = self.service.deduplicate(items)
        assert len(result) == 2
        assert result[0].url == "https://openai.com/gpt-5"
        assert result[1].url == "https://meta.ai/llama-4"

    def test_removes_near_duplicate_titles(self):
        items = [
            _item("OpenAI Releases GPT-5 Model", "https://openai.com/gpt-5", "openai"),
            _item("OpenAI releases GPT-5 model", "https://techcrunch.com/gpt-5", "techcrunch"),
            _item("Meta releases Llama 4", "https://meta.ai/llama-4", "meta"),
        ]
        result = self.service.deduplicate(items)
        # Near-duplicate title should be removed (same source excluded from same-source check)
        assert len(result) == 2

    def test_keeps_distinct_items(self):
        items = [
            _item("GPT-5 launches with improved reasoning", "https://openai.com/a"),
            _item("Llama 4 beats GPT-4 on benchmarks", "https://meta.ai/b"),
            _item("Speculative decoding cuts inference cost", "https://arxiv.org/c"),
        ]
        result = self.service.deduplicate(items)
        assert len(result) == 3

    def test_empty_input_returns_empty(self):
        assert self.service.deduplicate([]) == []

    def test_single_item_returns_single(self):
        items = [_item("Test", "https://example.com/test")]
        result = self.service.deduplicate(items)
        assert len(result) == 1

    def test_same_source_not_deduped_by_title(self):
        """Items from the same source should NOT be deduped by title similarity."""
        items = [
            _item("OpenAI Blog: GPT-5 Released", "https://openai.com/gpt-5-part-1", "openai"),
            _item("OpenAI Blog: GPT-5 Details", "https://openai.com/gpt-5-part-2", "openai"),
        ]
        result = self.service.deduplicate(items)
        # Same source — both should be kept even if titles are similar
        assert len(result) == 2

    def test_preserves_first_occurrence(self):
        """When deduplicating by URL, the FIRST item in the list is kept."""
        items = [
            _item("First Version of Title", "https://example.com/article"),
            _item("Second Version of Title", "https://example.com/article"),
        ]
        result = self.service.deduplicate(items)
        assert result[0].title == "First Version of Title"

    def test_url_trailing_slash_dedup(self):
        """URLs differing only by trailing slash should be treated as duplicates."""
        items = [
            _item("Article", "https://example.com/article/", "a"),
            _item("Article Duplicate", "https://example.com/article", "b"),
        ]
        result = self.service.deduplicate(items)
        assert len(result) == 1

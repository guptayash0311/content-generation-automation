"""Unit tests for RSSService."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
import responses as responses_lib

from services.rss_service import RSSService

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <link>https://example.com</link>
    <item>
      <title>OpenAI Releases GPT-5</title>
      <link>https://openai.com/blog/gpt-5</link>
      <description>Major AI model release with improved reasoning.</description>
      <pubDate>Mon, 14 Jul 2025 10:00:00 +0000</pubDate>
    </item>
    <item>
      <title>Meta AI Llama 4 Launch</title>
      <link>https://ai.meta.com/blog/llama-4</link>
      <description>Open-source model matching proprietary performance.</description>
      <pubDate>Sun, 13 Jul 2025 09:00:00 +0000</pubDate>
    </item>
  </channel>
</rss>"""


class TestRSSService:

    def setup_method(self):
        self.service = RSSService(timeout=10)

    @responses_lib.activate
    def test_fetch_returns_entries_on_success(self):
        responses_lib.add(
            responses_lib.GET,
            "https://example.com/rss",
            body=SAMPLE_RSS.encode(),
            status=200,
            content_type="application/rss+xml",
        )
        entries = self.service.fetch("https://example.com/rss", "test_source")
        assert len(entries) == 2
        assert entries[0].title == "OpenAI Releases GPT-5"
        assert entries[0].url == "https://openai.com/blog/gpt-5"

    @responses_lib.activate
    def test_fetch_returns_empty_on_http_error(self):
        responses_lib.add(
            responses_lib.GET,
            "https://example.com/rss",
            status=503,
        )
        entries = self.service.fetch("https://example.com/rss", "test_source")
        assert entries == []

    @responses_lib.activate
    def test_fetch_returns_empty_on_connection_error(self):
        responses_lib.add(
            responses_lib.GET,
            "https://example.com/rss",
            body=ConnectionError("Network unreachable"),
        )
        entries = self.service.fetch("https://example.com/rss", "test_source")
        assert entries == []

    @responses_lib.activate
    def test_fetch_handles_empty_rss(self):
        empty_rss = b'<?xml version="1.0"?><rss version="2.0"><channel></channel></rss>'
        responses_lib.add(
            responses_lib.GET,
            "https://example.com/rss",
            body=empty_rss,
            status=200,
        )
        entries = self.service.fetch("https://example.com/rss", "test_source")
        assert entries == []

    @responses_lib.activate
    def test_fetch_cleans_html_from_summary(self):
        rss_with_html = b"""<?xml version="1.0"?>
<rss version="2.0"><channel>
  <item>
    <title>Test</title>
    <link>https://example.com/test</link>
    <description><![CDATA[<p>Clean this <strong>HTML</strong></p>]]></description>
    <pubDate>Mon, 14 Jul 2025 10:00:00 +0000</pubDate>
  </item>
</channel></rss>"""
        responses_lib.add(
            responses_lib.GET, "https://example.com/rss",
            body=rss_with_html, status=200,
        )
        entries = self.service.fetch("https://example.com/rss", "test")
        assert "<" not in entries[0].summary
        assert "Clean this HTML" in entries[0].summary

    def test_parse_date_falls_back_to_utcnow(self):
        """_parse_date returns a UTC datetime even for entries without a date."""
        entry = MagicMock()
        del entry.published_parsed
        del entry.updated_parsed
        del entry.created_parsed
        entry.published_parsed = None
        entry.updated_parsed = None
        entry.created_parsed = None

        result = self.service._parse_date(entry)
        assert result.tzinfo == timezone.utc

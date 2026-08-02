"""
ResearchAgent — Collects and normalises content from all AI news sources.

Architecture:
- Each source has a dedicated private collector method (_collect_*)
- All collectors return list[NewsItem] and swallow their own exceptions
- The main run() method calls all collectors in sequence and aggregates results
- A single collector failing never aborts the pipeline

Sources covered:
  RSS   → arXiv (cs.AI, cs.LG, cs.CL), OpenAI (Release Notes + News), Papers With Code,
           Microsoft AI, HackerNews, The Rundown AI, Ben's Bites, Product Hunt,
           Reddit RSS, Y Combinator, dev.to
  HTML  → Anthropic, Google DeepMind, Meta AI, HuggingFace Blog, OpenAI Research Index
  API   → GitHub Search API
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

import requests
from bs4 import BeautifulSoup

from agents.base_agent import BaseAgent
from config.settings import Settings
from models.news_item import NewsItem
from services.dedup_service import DedupService
from services.rss_service import RSSService
from utils.date_utils import window_start
from utils.text_utils import clean_html, truncate


class ResearchAgent(BaseAgent):
    """
    Collects AI news from all configured sources and normalises to NewsItem.

    Designed for resilience: each collector is isolated. Failures in one
    source are logged and the pipeline continues with whatever was collected.
    """

    def __init__(
        self,
        settings: Settings,
        rss_service: RSSService,
        dedup_service: DedupService,
    ) -> None:
        super().__init__("ResearchAgent")
        self._settings = settings
        self._rss = rss_service
        self._dedup = dedup_service
        self._http = requests.Session()
        self._http.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })

    def run(self, hours: int) -> list[NewsItem]:
        """
        Collect news from all sources published within the last `hours` hours.

        Args:
            hours: Time window (168 for weekly, 72 for priority).

        Returns:
            Deduplicated, recency-sorted list of NewsItems.
        """
        start = self._log_start(f"collect_all_sources (window={hours}h)")

        collectors = [
            self._collect_arxiv,
            self._collect_huggingface,
            self._collect_papers_with_code,
            self._collect_openai,
            self._collect_openai_research,
            self._collect_anthropic,
            self._collect_deepmind,
            self._collect_meta_ai,
            self._collect_microsoft_ai,
            self._collect_hackernews,
            self._collect_reddit,
            self._collect_github_trending,
            self._collect_the_rundown,
            self._collect_bens_bites,
            self._collect_product_hunt,
            self._collect_ycombinator,
            self._collect_dev_to,
        ]

        all_items: list[NewsItem] = []
        source_counts: dict[str, int] = {}

        for collector in collectors:
            try:
                items = collector(hours=hours)
                all_items.extend(items)
                source_counts[collector.__name__] = len(items)
            except Exception as exc:
                self.logger.error(
                    "Collector '%s' raised unexpectedly: %s", collector.__name__, exc
                )
                source_counts[collector.__name__] = 0

        self.logger.info(
            "Raw collection: %d items from %d collectors. Per-collector: %s",
            len(all_items), len(collectors), source_counts,
        )

        unique_items = self._dedup.deduplicate(all_items)
        unique_items.sort(key=lambda x: x.published_at, reverse=True)

        self._log_end("collect_all_sources", start)
        self.logger.info(
            "Research complete: %d unique items collected.", len(unique_items)
        )
        return unique_items

    # ------------------------------------------------------------------
    # Generic RSS helper
    # ------------------------------------------------------------------

    def _collect_rss_source(
        self, url: str, source_name: str, hours: int
    ) -> list[NewsItem]:
        """Generic RSS collector — fetch, filter by time window, normalise."""
        entries = self._rss.fetch(url, source_name)
        cutoff = window_start(hours)
        items: list[NewsItem] = []
        for entry in entries:
            if entry.published_at < cutoff:
                continue
            items.append(
                NewsItem.create(
                    title=entry.title,
                    summary=entry.summary,
                    url=entry.url,
                    source=source_name,
                    published_at=entry.published_at,
                    tags=entry.tags,
                    raw_content=entry.raw_content,
                )
            )
        return items

    def _get_feed_url(self, *keys: str, default: str = "") -> str:
        """Navigate the feeds config dict by dot-path keys."""
        node: Any = self._settings.feeds
        for key in keys:
            if not isinstance(node, dict):
                return default
            node = node.get(key, {})
        return node if isinstance(node, str) else default

    # ------------------------------------------------------------------
    # Individual source collectors
    # ------------------------------------------------------------------

    def _collect_arxiv(self, hours: int) -> list[NewsItem]:
        """arXiv — cs.AI, cs.LG, cs.CL feeds."""
        categories = self._settings.feeds.get("arxiv", {})
        items: list[NewsItem] = []
        for category, url in categories.items():
            items.extend(self._collect_rss_source(url, f"arxiv_{category}", hours))
        return items

    def _collect_huggingface(self, hours: int) -> list[NewsItem]:
        """HuggingFace Blog — scraped HTML for latest posts."""
        url = self._get_feed_url("huggingface", "blog", default="https://huggingface.co/blog")
        try:
            resp = self._http.get(url, timeout=self._settings.request_timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            items: list[NewsItem] = []
            seen_urls = set()

            for a in soup.find_all("a", href=True):
                href = a["href"]
                title = clean_html(a.get_text()).strip()
                if href.startswith("/blog/") and href != "/blog/" and len(title) > 5:
                    full_url = "https://huggingface.co" + href if href.startswith("/") else href
                    if full_url in seen_urls:
                        continue
                    seen_urls.add(full_url)

                    items.append(
                        NewsItem.create(
                            title=f"HuggingFace: {title}",
                            summary=f"Hugging Face Blog Update: {title}",
                            url=full_url,
                            source="huggingface",
                            published_at=datetime.now(timezone.utc),
                            tags=["huggingface", "open_source", "ai"],
                        )
                    )
            self.logger.info("HuggingFace scraper: found %d items.", len(items))
            return items[:15]
        except Exception as exc:
            self.logger.warning("HuggingFace scraper failed: %s", exc)
            return []

    def _collect_papers_with_code(self, hours: int) -> list[NewsItem]:
        url = self._get_feed_url("papers_with_code", "rss")
        return self._collect_rss_source(url, "papers_with_code", hours) if url else []

    def _collect_openai(self, hours: int) -> list[NewsItem]:
        """OpenAI — Release Notes & News RSS feeds."""
        items: list[NewsItem] = []
        rel_url = self._get_feed_url("openai", "release_notes_rss")
        if rel_url:
            items.extend(self._collect_rss_source(rel_url, "openai_releases", hours))
        news_url = self._get_feed_url("openai", "news_rss")
        if news_url:
            items.extend(self._collect_rss_source(news_url, "openai_news", hours))
        return items

    def _collect_openai_research(self, hours: int) -> list[NewsItem]:
        """OpenAI Research Index — scraped HTML for research breakthroughs."""
        url = self._get_feed_url("openai", "research_url", default="https://openai.com/research/index/")
        try:
            resp = self._http.get(url, timeout=self._settings.request_timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            items: list[NewsItem] = []
            seen_urls = set()

            for a in soup.find_all("a", href=True):
                href = a["href"]
                text = clean_html(a.get_text()).strip()
                if (href.startswith("/index/") or "/index/" in href) and len(text) > 15:
                    full_url = "https://openai.com" + href if href.startswith("/") else href
                    if full_url in seen_urls or full_url.endswith("/index/"):
                        continue
                    seen_urls.add(full_url)

                    items.append(
                        NewsItem.create(
                            title=f"OpenAI Research: {truncate(text, 100)}",
                            summary=truncate(text, 300),
                            url=full_url,
                            source="openai_research",
                            published_at=datetime.now(timezone.utc),
                            tags=["openai", "research", "ai"],
                        )
                    )
            self.logger.info("OpenAI Research scraper: found %d items.", len(items))
            return items[:15]
        except Exception as exc:
            self.logger.warning("OpenAI Research scraper failed: %s", exc)
            return []

    def _collect_anthropic(self, hours: int) -> list[NewsItem]:
        """Anthropic — Scrape official news & feature announcements."""
        url = self._get_feed_url("anthropic", "news_url", default="https://www.anthropic.com/news")
        try:
            resp = self._http.get(url, timeout=self._settings.request_timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            items: list[NewsItem] = []
            seen_urls = set()

            for a in soup.find_all("a", href=True):
                href = a["href"]
                text = clean_html(a.get_text()).strip()
                if (href.startswith("/news/") or href.startswith("/features/")) and len(text) > 10:
                    full_url = "https://www.anthropic.com" + href if href.startswith("/") else href
                    if full_url in seen_urls:
                        continue
                    seen_urls.add(full_url)

                    items.append(
                        NewsItem.create(
                            title=f"Anthropic: {truncate(text, 100)}",
                            summary=f"Anthropic Announcement: {truncate(text, 300)}",
                            url=full_url,
                            source="anthropic",
                            published_at=datetime.now(timezone.utc),
                            tags=["anthropic", "claude", "ai"],
                        )
                    )
            self.logger.info("Anthropic scraper: found %d items.", len(items))
            return items[:15]
        except Exception as exc:
            self.logger.warning("Anthropic scraper failed: %s", exc)
            return []

    def _collect_deepmind(self, hours: int) -> list[NewsItem]:
        """Google DeepMind — Scrape official blog page."""
        url = self._get_feed_url("deepmind", "blog_url", default="https://deepmind.google/blog/")
        try:
            resp = self._http.get(url, timeout=self._settings.request_timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            items: list[NewsItem] = []
            seen_urls = set()

            for a in soup.find_all("a", href=True):
                href = a["href"]
                title = clean_html(a.get_text()).strip()
                if href.startswith("/blog/") and href != "/blog/" and len(title) > 5:
                    full_url = "https://deepmind.google" + href if href.startswith("/") else href
                    if full_url in seen_urls:
                        continue
                    seen_urls.add(full_url)

                    items.append(
                        NewsItem.create(
                            title=f"Google DeepMind: {title}",
                            summary=f"Google DeepMind Research Blog: {title}",
                            url=full_url,
                            source="deepmind",
                            published_at=datetime.now(timezone.utc),
                            tags=["deepmind", "google", "ai_research"],
                        )
                    )
            self.logger.info("DeepMind scraper: found %d items.", len(items))
            return items[:15]
        except Exception as exc:
            self.logger.warning("DeepMind scraper failed: %s", exc)
            return []

    def _collect_meta_ai(self, hours: int) -> list[NewsItem]:
        """Meta AI Research — Scrape official blog page."""
        url = self._get_feed_url("meta_ai", "blog_url", default="https://ai.meta.com/blog/")
        try:
            resp = self._http.get(url, timeout=self._settings.request_timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            items: list[NewsItem] = []
            seen_urls = set()

            for a in soup.find_all("a", href=True):
                href = a["href"]
                title = clean_html(a.get_text()).strip()
                if ("/blog/" in href or href.startswith("/blog/")) and len(title) > 10:
                    full_url = "https://ai.meta.com" + href if href.startswith("/") else href
                    if full_url in seen_urls or full_url.rstrip("/") == "https://ai.meta.com/blog":
                        continue
                    seen_urls.add(full_url)

                    items.append(
                        NewsItem.create(
                            title=f"Meta AI: {title}",
                            summary=f"Meta AI Research Update: {title}",
                            url=full_url,
                            source="meta_ai",
                            published_at=datetime.now(timezone.utc),
                            tags=["meta", "llama", "ai_research"],
                        )
                    )
            self.logger.info("Meta AI scraper: found %d items.", len(items))
            return items[:15]
        except Exception as exc:
            self.logger.warning("Meta AI scraper failed: %s", exc)
            return []

    def _collect_microsoft_ai(self, hours: int) -> list[NewsItem]:
        url = self._get_feed_url("microsoft_ai", "rss")
        return self._collect_rss_source(url, "microsoft_ai", hours) if url else []

    def _collect_hackernews(self, hours: int) -> list[NewsItem]:
        url = self._get_feed_url("hackernews", "rss")
        return self._collect_rss_source(url, "hackernews", hours) if url else []

    def _collect_reddit(self, hours: int) -> list[NewsItem]:
        """Reddit — RSS feeds for target subreddits with custom User-Agent."""
        subreddits = self._settings.feeds.get("reddit", {}).get("subreddits", [])
        items: list[NewsItem] = []

        for subreddit in subreddits:
            rss_url = f"https://www.reddit.com/r/{subreddit}/hot.rss"
            try:
                sub_items = self._collect_rss_source(rss_url, f"reddit_r_{subreddit}", hours)
                items.extend(sub_items)
            except Exception as exc:
                self.logger.warning("Reddit RSS collector failed for r/%s: %s", subreddit, exc)

        return items

    def _collect_github_trending(self, hours: int) -> list[NewsItem]:
        """GitHub — search API for recently active AI/ML repos."""
        headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
        if self._settings.github_token:
            headers["Authorization"] = f"Bearer {self._settings.github_token}"

        from utils.date_utils import format_short_date
        cutoff_str = format_short_date(window_start(hours))

        try:
            url = (
                "https://api.github.com/search/repositories"
                f"?q=topic:machine-learning+pushed:>{cutoff_str}"
                "&sort=stars&order=desc&per_page=25"
            )
            resp = self._http.get(
                url, headers=headers, timeout=self._settings.request_timeout
            )
            resp.raise_for_status()
            data = resp.json()

            items: list[NewsItem] = []
            for repo in data.get("items", []):
                desc = repo.get("description") or ""
                items.append(
                    NewsItem.create(
                        title=f"GitHub Trending: {repo.get('full_name', '')}",
                        summary=truncate(desc, 400) or f"⭐ {repo.get('stargazers_count', 0)} stars",
                        url=repo.get("html_url", ""),
                        source="github_trending",
                        published_at=datetime.now(timezone.utc),
                        tags=(repo.get("topics") or [])[:10],
                        raw_content=desc,
                    )
                )
            return items
        except Exception as exc:
            self.logger.warning("GitHub trending collector failed: %s", exc)
            return []

    def _collect_the_rundown(self, hours: int) -> list[NewsItem]:
        url = self._get_feed_url("the_rundown", "rss")
        return self._collect_rss_source(url, "the_rundown", hours) if url else []

    def _collect_bens_bites(self, hours: int) -> list[NewsItem]:
        url = self._get_feed_url("bens_bites", "rss")
        return self._collect_rss_source(url, "bens_bites", hours) if url else []

    def _collect_product_hunt(self, hours: int) -> list[NewsItem]:
        url = self._get_feed_url("product_hunt", "rss")
        return self._collect_rss_source(url, "product_hunt", hours) if url else []

    def _collect_ycombinator(self, hours: int) -> list[NewsItem]:
        url = self._get_feed_url("ycombinator", "rss")
        return self._collect_rss_source(url, "ycombinator", hours) if url else []

    def _collect_dev_to(self, hours: int) -> list[NewsItem]:
        url = self._get_feed_url("dev_to", "rss")
        return self._collect_rss_source(url, "dev_to", hours) if url else []

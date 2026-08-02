"""
Shared pytest fixtures and test configuration.

Provides:
- sample_news_items: A list of realistic NewsItem fixtures
- sample_topics: Topics built from those items
- sample_ranked_topics: RankedTopics with all scores populated
- mock_settings: A Settings-like object with test values
- mock_llm: A mock OpenRouterService that returns canned JSON
- in_memory_repo: A Repository backed by an in-memory SQLite database
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from models.news_item import NewsItem
from models.ranked_topic import RankedTopic
from models.reel_brief import ReelBrief
from models.topic import Topic


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# News Item fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_news_items() -> list[NewsItem]:
    """12 realistic, varied NewsItems across different sources."""
    return [
        NewsItem.create(
            title="OpenAI launches GPT-5 with 10x reasoning improvements",
            summary="OpenAI has released GPT-5, claiming dramatic improvements in multi-step reasoning and code generation.",
            url="https://openai.com/blog/gpt-5",
            source="openai",
            published_at=_utc(2025, 7, 14),
            tags=["openai", "gpt-5", "llm"],
        ),
        NewsItem.create(
            title="GPT-5 is here: what you need to know",
            summary="A breakdown of OpenAI's new model including benchmarks and API pricing.",
            url="https://techcrunch.com/gpt-5-breakdown",
            source="hackernews",
            published_at=_utc(2025, 7, 14),
            tags=["openai", "gpt-5"],
        ),
        NewsItem.create(
            title="Attention Is All You Need: Updated 2025 edition with flash attention",
            summary="Researchers publish a new version of the seminal transformer paper incorporating modern optimisations.",
            url="https://arxiv.org/abs/2507.12345",
            source="arxiv_cs.AI",
            published_at=_utc(2025, 7, 13),
            tags=["transformers", "attention", "research"],
        ),
        NewsItem.create(
            title="Meta AI releases Llama 4 with 70B parameter model",
            summary="Meta continues its open-source AI push with Llama 4, matching proprietary model performance.",
            url="https://ai.meta.com/blog/llama-4",
            source="meta_ai",
            published_at=_utc(2025, 7, 12),
            tags=["meta", "llama", "open-source"],
        ),
        NewsItem.create(
            title="GitHub Trending: meta-llama/llama4",
            summary="New open-source LLM reaching 50K stars in 24 hours.",
            url="https://github.com/meta-llama/llama4",
            source="github_trending",
            published_at=_utc(2025, 7, 12),
            tags=["llm", "open-source"],
        ),
        NewsItem.create(
            title="New technique reduces LLM inference cost by 40%",
            summary="A novel speculative decoding method dramatically cuts API costs for production deployments.",
            url="https://paperswithcode.com/paper/speculative-decoding-v2",
            source="papers_with_code",
            published_at=_utc(2025, 7, 11),
            tags=["inference", "optimization", "llm"],
        ),
        NewsItem.create(
            title="Ask HN: Is GPT-5 actually as good as they claim?",
            summary="HackerNews thread with 800+ comments comparing GPT-5 to alternatives.",
            url="https://news.ycombinator.com/item?id=40123456",
            source="hackernews",
            published_at=_utc(2025, 7, 14),
            tags=["gpt-5", "discussion"],
        ),
        NewsItem.create(
            title="Google DeepMind Gemini Ultra 2 achieves new coding benchmark records",
            summary="DeepMind's latest model sets SOTA on HumanEval and SWE-bench.",
            url="https://deepmind.google/blog/gemini-ultra-2",
            source="deepmind",
            published_at=_utc(2025, 7, 10),
            tags=["deepmind", "gemini", "coding"],
        ),
        NewsItem.create(
            title="r/MachineLearning: What's the best local LLM in 2025?",
            summary="Megathread comparing Llama 4, Mistral 3, and Phi-4 for local inference.",
            url="https://reddit.com/r/MachineLearning/local-llm-2025",
            source="reddit_r_MachineLearning",
            published_at=_utc(2025, 7, 13),
            tags=["local-llm", "comparison"],
        ),
        NewsItem.create(
            title="HuggingFace releases new PEFT library for efficient fine-tuning",
            summary="The new v2.0 PEFT library makes LoRA and QLoRA 30% faster with less VRAM.",
            url="https://huggingface.co/blog/peft-v2",
            source="huggingface",
            published_at=_utc(2025, 7, 11),
            tags=["fine-tuning", "lora", "peft"],
        ),
        NewsItem.create(
            title="Microsoft announces Phi-4 Mini: 3.8B model beats GPT-3.5",
            summary="Microsoft's smallest model yet achieves remarkable reasoning scores.",
            url="https://blogs.microsoft.com/ai/phi-4-mini",
            source="microsoft_ai",
            published_at=_utc(2025, 7, 9),
            tags=["microsoft", "phi", "slm"],
        ),
        NewsItem.create(
            title="AI Engineer World's Fair 2025: Key announcements roundup",
            summary="Summary of all major AI announcements from this week's AI Engineering conference.",
            url="https://therundown.ai/ai-engineer-worlds-fair-2025",
            source="the_rundown",
            published_at=_utc(2025, 7, 14),
            tags=["conference", "events", "announcements"],
        ),
    ]


# ---------------------------------------------------------------------------
# Topic fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_topics(sample_news_items: list[NewsItem]) -> list[Topic]:
    """Three realistic topics built from the sample news items."""
    return [
        Topic(
            title="OpenAI GPT-5 Launch — Major Reasoning Improvement",
            summary="OpenAI has released GPT-5 with significant multi-step reasoning gains. The AI community is actively comparing it to Gemini and Llama 4.",
            sources=sample_news_items[:3],
            tags=["openai", "gpt-5", "llm"],
            content_category="industry",
        ),
        Topic(
            title="Meta Llama 4 — Open-Source LLM Competition Heats Up",
            summary="Meta releases Llama 4 with 70B parameters, matching proprietary performance. GitHub trending with 50K stars in 24h.",
            sources=sample_news_items[3:6],
            tags=["meta", "llama", "open-source"],
            content_category="tool",
        ),
        Topic(
            title="Speculative Decoding V2 Cuts LLM Inference Cost by 40%",
            summary="New speculative decoding technique dramatically reduces inference costs for production LLM deployments.",
            sources=sample_news_items[5:7],
            tags=["inference", "optimization"],
            content_category="engineering",
        ),
    ]


# ---------------------------------------------------------------------------
# RankedTopic fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_ranked_topics(sample_topics: list[Topic]) -> list[RankedTopic]:
    """Three RankedTopics with varying scores for testing selection logic."""
    return [
        RankedTopic.from_topic_and_scores(
            topic=sample_topics[0],
            scores={
                "virality_score": 9.0,
                "novelty_score": 8.5,
                "engineering_impact": 7.5,
                "business_impact": 9.0,
                "educational_value": 8.0,
                "visual_demo_potential": 8.5,
                "instagram_suitability": 8.5,
                "community_interest": 9.5,
                "industry_impact": 9.0,
            },
            reasoning="GPT-5 is a landmark release with broad community impact.",
            content_type="industry_update",
        ),
        RankedTopic.from_topic_and_scores(
            topic=sample_topics[1],
            scores={
                "virality_score": 8.0,
                "novelty_score": 7.5,
                "engineering_impact": 8.5,
                "business_impact": 7.0,
                "educational_value": 8.0,
                "visual_demo_potential": 8.0,
                "instagram_suitability": 8.0,
                "community_interest": 8.5,
                "industry_impact": 8.0,
            },
            reasoning="Llama 4 democratises access to frontier-level models.",
            content_type="tool_tutorial",
        ),
        RankedTopic.from_topic_and_scores(
            topic=sample_topics[2],
            scores={
                "virality_score": 6.0,
                "novelty_score": 8.0,
                "engineering_impact": 9.0,
                "business_impact": 7.5,
                "educational_value": 8.5,
                "visual_demo_potential": 7.0,
                "instagram_suitability": 6.5,
                "community_interest": 7.0,
                "industry_impact": 7.5,
            },
            reasoning="High engineering value for production ML teams.",
            content_type="engineering_deep_dive",
        ),
    ]


# ---------------------------------------------------------------------------
# Mock Settings
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_settings() -> MagicMock:
    """A mock Settings object with safe test values."""
    settings = MagicMock()
    settings.openrouter_api_key = "test-api-key"
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.email_from = "test@gmail.com"
    settings.email_to = "recipient@example.com"
    settings.gmail_app_password = "test-password"
    settings.smtp_host = "smtp.gmail.com"
    settings.smtp_port = 587
    settings.db_path = ":memory:"
    settings.request_timeout = 10
    settings.llm_timeout = 30
    settings.max_retries = 1
    settings.log_level = "DEBUG"
    settings.dry_run = True
    settings.github_token = ""
    settings.priority_threshold = 7.0
    settings.feeds = {
        "arxiv": {"cs.AI": "https://export.arxiv.org/rss/cs.AI"},
        "hackernews": {"rss": "https://hnrss.org/frontpage?q=AI"},
        "reddit": {"subreddits": ["MachineLearning"]},
    }
    settings.thresholds = {
        "priority": {"threshold": 7.0},
        "weekly": {"cooldown_days": 14},
    }
    settings.models = {
        "analysis_model": "google/gemini-2.0-flash-001",
        "ranking_model": "google/gemini-2.0-flash-001",
        "brief_model": "anthropic/claude-sonnet-4-5",
    }
    return settings


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_llm() -> MagicMock:
    """Mock OpenRouterService that returns sensible canned responses."""
    llm = MagicMock()
    llm.complete.return_value = "Test LLM response"
    llm.complete_json.return_value = MagicMock()
    return llm


# ---------------------------------------------------------------------------
# In-memory Repository
# ---------------------------------------------------------------------------

@pytest.fixture
def in_memory_repo():
    """A Repository instance using an in-memory SQLite database."""
    from database.repository import Repository

    # Patch the db_path to use :memory: — we need to ensure
    # the schema is loaded from the actual schema.sql file
    with patch.object(Repository, "_initialise_schema"):
        repo = Repository(":memory:")

    # Manually initialise schema on the in-memory connection
    schema_path = Path(__file__).parent.parent / "database" / "schema.sql"
    schema_sql = schema_path.read_text(encoding="utf-8")

    # Patch the connection to use in-memory SQLite
    original_connect = sqlite3.connect
    conn = original_connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(schema_sql)
    conn.commit()

    # Override _get_connection to return our in-memory connection
    from contextlib import contextmanager

    @contextmanager
    def _mock_connection():
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    repo._get_connection = _mock_connection
    return repo

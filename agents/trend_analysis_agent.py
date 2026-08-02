"""
TrendAnalysisAgent — Transforms flat NewsItems into structured Topics.

Responsibilities:
1. Cap the item count before sending to the LLM (token management)
2. Build a structured user message with all items numbered
3. Call the LLM to cluster related items into Topics
4. Convert LLM output into domain Topic objects
5. Return Topics + supporting intelligence (signals, events, releases)

The LLM does the actual semantic clustering — deciding which items
discuss the same underlying event. This agent's job is prompt engineering,
output parsing, and assembling valid Topic instances.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from config.settings import Settings
from models.news_item import NewsItem
from models.topic import Topic
from services.openrouter_service import OpenRouterService


# Maximum items sent to the LLM in one call (balance: context window vs coverage)
MAX_ITEMS_PER_LLM_CALL = 60


# ---------------------------------------------------------------------------
# LLM response schemas
# ---------------------------------------------------------------------------

class TopicCluster(BaseModel):
    """Single topic cluster identified by the LLM."""
    title: str = Field(description="Concise, descriptive topic title")
    summary: str = Field(description="2–3 sentence synthesis of the topic")
    content_category: str = Field(
        description="'research' | 'tool' | 'industry' | 'engineering' | 'event' | 'general'"
    )
    tags: list[str] = Field(description="3–8 relevant topic tags")
    source_indices: list[int] = Field(
        description="0-based indices of the items list that belong to this topic"
    )


class TopicExtractionResponse(BaseModel):
    """Full LLM response from the topic extraction call."""
    topics: list[TopicCluster]
    emerging_signals: list[str] = Field(
        description="Short bullets on signals/trends worth watching (3–8 items)"
    )
    upcoming_events: list[str] = Field(
        description="Known upcoming AI conferences or community events (2–5 items)"
    )
    upcoming_releases: list[str] = Field(
        description="Upcoming model/product releases mentioned in the news (2–5 items)"
    )


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class TrendAnalysisAgent(BaseAgent):
    """
    Analyses a flat list of NewsItems and extracts meaningful Topics.

    Uses the configured analysis_model to perform semantic clustering.

    Args:
        settings: Platform configuration.
        llm: OpenRouterService instance.
    """

    def __init__(self, settings: Settings, llm: OpenRouterService) -> None:
        super().__init__("TrendAnalysisAgent")
        self._settings = settings
        self._llm = llm
        self._model = settings.models.get("analysis_model", "google/gemini-2.0-flash-001")

    def run(
        self, items: list[NewsItem]
    ) -> tuple[list[Topic], list[str], list[str], list[str]]:
        """
        Analyse NewsItems and extract structured Topics.

        Args:
            items: Deduplicated NewsItems from the ResearchAgent.

        Returns:
            4-tuple of:
                topics          — list of Topic objects
                emerging_signals — list of signal summary strings
                upcoming_events  — list of event description strings
                upcoming_releases — list of release description strings
        """
        start = self._log_start(f"analyse_trends ({len(items)} items)")

        if not items:
            self.logger.warning("No items received. Returning empty result.")
            return [], [], [], []

        # Cap items sent to the LLM
        analysis_items = items[:MAX_ITEMS_PER_LLM_CALL]
        if len(items) > MAX_ITEMS_PER_LLM_CALL:
            self.logger.info(
                "Capping to top %d items (total=%d) for LLM analysis.",
                MAX_ITEMS_PER_LLM_CALL, len(items),
            )

        system_prompt = self._load_system_prompt()
        user_message = self._build_user_message(analysis_items)

        try:
            response: TopicExtractionResponse = self._llm.complete_json(
                model=self._model,
                system_prompt=system_prompt,
                user_message=user_message,
                response_model=TopicExtractionResponse,
                temperature=0.2,
                max_tokens=2000,
            )

        except Exception as exc:
            self._log_error("analyse_trends", exc)
            return [], [], [], []

        topics = self._build_topics(response.topics, analysis_items)

        self._log_end("analyse_trends", start)
        self.logger.info(
            "Extracted: %d topics, %d signals, %d events, %d releases.",
            len(topics), len(response.emerging_signals),
            len(response.upcoming_events), len(response.upcoming_releases),
        )
        return (
            topics,
            response.emerging_signals,
            response.upcoming_events,
            response.upcoming_releases,
        )

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def _load_system_prompt(self) -> str:
        """Load the analysis system prompt from file, with inline fallback."""
        prompt_path = Path("prompts/analysis_prompt.txt")
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8")
        # Inline fallback — mirrors the content of analysis_prompt.txt
        return (
            "You are a senior AI industry analyst with deep expertise in machine learning, "
            "large language models, AI products, and the AI research landscape.\n\n"
            "Your task is to analyse a numbered list of AI news items and:\n"
            "1. Cluster related items into distinct, meaningful topics\n"
            "2. Each topic represents one coherent story, event, or development\n"
            "3. Identify emerging signals worth watching\n"
            "4. Note upcoming AI events and releases mentioned\n\n"
            "INCLUDE: major launches, breakthrough research, engineering innovations, "
            "useful developer tools, industry shifts, viral AI discussions\n"
            "EXCLUDE: minor bug fixes, pure marketing, duplicate news, irrelevant content"
        )

    def _build_user_message(self, items: list[NewsItem]) -> str:
        """Format items as a numbered list for LLM analysis."""
        items_text = "\n\n".join([
            f"[{i}] SOURCE: {item.source}\n"
            f"    TITLE: {item.title}\n"
            f"    DATE: {item.published_at.strftime('%Y-%m-%d')}\n"
            f"    URL: {item.url}\n"
            f"    SUMMARY: {item.summary[:300]}"
            for i, item in enumerate(items)
        ])

        return (
            f"Analyse these {len(items)} AI news items from the past analysis window "
            f"and extract meaningful topics.\n\n"
            f"{'─' * 60}\n"
            f"{items_text}\n"
            f"{'─' * 60}\n\n"
            "Return a JSON object with this exact structure:\n"
            "{\n"
            '  "topics": [\n'
            "    {\n"
            '      "title": "string",\n'
            '      "summary": "2-3 sentence synthesis",\n'
            '      "content_category": "research|tool|industry|engineering|event|general",\n'
            '      "tags": ["tag1", "tag2"],\n'
            '      "source_indices": [0, 3, 7]  // 0-based indices from the list above\n'
            "    }\n"
            "  ],\n"
            '  "emerging_signals": ["signal 1", "signal 2"],\n'
            '  "upcoming_events": ["event 1"],\n'
            '  "upcoming_releases": ["release 1"]\n'
            "}"
        )

    # ------------------------------------------------------------------
    # Domain model assembly
    # ------------------------------------------------------------------

    def _build_topics(
        self, clusters: list[TopicCluster], items: list[NewsItem]
    ) -> list[Topic]:
        """Convert LLM TopicCluster dicts into domain Topic objects."""
        topics: list[Topic] = []
        for cluster in clusters:
            # Map source_indices back to actual NewsItems (guard against out-of-range)
            sources = [
                items[i] for i in cluster.source_indices
                if 0 <= i < len(items)
            ]
            if not sources:
                self.logger.debug(
                    "Skipping topic '%s' — no valid source indices.", cluster.title[:60]
                )
                continue

            topic = Topic(
                title=cluster.title,
                summary=cluster.summary,
                sources=sources,
                tags=cluster.tags,
                content_category=cluster.content_category,
            )
            topics.append(topic)

        return topics

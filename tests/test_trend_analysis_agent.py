"""Unit tests for TrendAnalysisAgent."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agents.trend_analysis_agent import TrendAnalysisAgent, TopicExtractionResponse, TopicCluster


class TestTrendAnalysisAgent:

    def _make_extraction_response(self, n_topics: int = 2) -> TopicExtractionResponse:
        clusters = [
            TopicCluster(
                title=f"Test Topic {i}",
                summary=f"Summary for topic {i}.",
                content_category="industry",
                tags=["ai", "test"],
                source_indices=[i] if i < 12 else [0],
            )
            for i in range(n_topics)
        ]
        return TopicExtractionResponse(
            topics=clusters,
            emerging_signals=["Signal A", "Signal B"],
            upcoming_events=["Event X"],
            upcoming_releases=["Release Y"],
        )

    def test_run_returns_topics_and_meta(
        self, mock_settings, mock_llm, sample_news_items
    ):
        mock_llm.complete_json.return_value = self._make_extraction_response(3)
        agent = TrendAnalysisAgent(mock_settings, mock_llm)
        topics, signals, events, releases = agent.run(sample_news_items)

        assert len(topics) == 3
        assert len(signals) == 2
        assert len(events) == 1
        assert len(releases) == 1

    def test_run_returns_empty_on_no_items(self, mock_settings, mock_llm):
        agent = TrendAnalysisAgent(mock_settings, mock_llm)
        topics, signals, events, releases = agent.run([])
        assert topics == []
        assert signals == []
        mock_llm.complete_json.assert_not_called()

    def test_run_returns_empty_on_llm_failure(
        self, mock_settings, mock_llm, sample_news_items
    ):
        mock_llm.complete_json.side_effect = ValueError("LLM error")
        agent = TrendAnalysisAgent(mock_settings, mock_llm)
        topics, signals, events, releases = agent.run(sample_news_items)
        assert topics == []

    def test_topics_have_correct_sources(
        self, mock_settings, mock_llm, sample_news_items
    ):
        response = TopicExtractionResponse(
            topics=[
                TopicCluster(
                    title="Multi-Source Topic",
                    summary="Combined summary.",
                    content_category="industry",
                    tags=["ai"],
                    source_indices=[0, 1, 2],  # First 3 items
                )
            ],
            emerging_signals=[],
            upcoming_events=[],
            upcoming_releases=[],
        )
        mock_llm.complete_json.return_value = response
        agent = TrendAnalysisAgent(mock_settings, mock_llm)
        topics, *_ = agent.run(sample_news_items)

        assert len(topics) == 1
        assert len(topics[0].sources) == 3

    def test_invalid_source_indices_are_filtered(
        self, mock_settings, mock_llm, sample_news_items
    ):
        response = TopicExtractionResponse(
            topics=[
                TopicCluster(
                    title="Topic with bad index",
                    summary="Summary.",
                    content_category="general",
                    tags=[],
                    source_indices=[0, 999, -1],  # 999 and -1 are out of range
                )
            ],
            emerging_signals=[],
            upcoming_events=[],
            upcoming_releases=[],
        )
        mock_llm.complete_json.return_value = response
        agent = TrendAnalysisAgent(mock_settings, mock_llm)
        topics, *_ = agent.run(sample_news_items)

        assert len(topics) == 1
        assert len(topics[0].sources) == 1  # Only index 0 is valid

    def test_topic_with_no_valid_sources_is_skipped(
        self, mock_settings, mock_llm, sample_news_items
    ):
        response = TopicExtractionResponse(
            topics=[
                TopicCluster(
                    title="Invalid Topic",
                    summary="No valid sources.",
                    content_category="general",
                    tags=[],
                    source_indices=[9999],  # Out of range
                )
            ],
            emerging_signals=[],
            upcoming_events=[],
            upcoming_releases=[],
        )
        mock_llm.complete_json.return_value = response
        agent = TrendAnalysisAgent(mock_settings, mock_llm)
        topics, *_ = agent.run(sample_news_items)

        assert len(topics) == 0

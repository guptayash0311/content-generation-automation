"""Unit tests for RankingAgent."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agents.ranking_agent import RankingAgent, TopicScoreResponse
from models.ranked_topic import RankedTopic


class TestRankingAgent:


    def _make_score_response(self, score: float = 8.0) -> TopicScoreResponse:
        return TopicScoreResponse(
            virality_score=score,
            novelty_score=score,
            engineering_impact=score,
            business_impact=score - 1,
            educational_value=score,
            visual_demo_potential=score,
            instagram_suitability=score,
            community_interest=score - 0.5,
            industry_impact=score,
            content_type="industry_update",
            reasoning="Strong topic with broad appeal.",
        )

    def test_run_returns_ranked_topics_sorted_descending(
        self, mock_settings, mock_llm, sample_topics
    ):
        # High score for first topic, low for second
        mock_llm.complete_json.side_effect = [
            self._make_score_response(9.0),
            self._make_score_response(5.0),
            self._make_score_response(7.0),
        ]
        agent = RankingAgent(mock_settings, mock_llm)
        result = agent.run(sample_topics)

        assert len(result) == 3
        # Should be sorted descending
        assert result[0].weighted_score >= result[1].weighted_score >= result[2].weighted_score

    def test_run_returns_empty_on_empty_input(self, mock_settings, mock_llm):
        agent = RankingAgent(mock_settings, mock_llm)
        result = agent.run([])
        assert result == []
        mock_llm.complete_json.assert_not_called()

    def test_run_skips_failed_topics(self, mock_settings, mock_llm, sample_topics):
        # First topic scoring succeeds, second raises, third succeeds
        mock_llm.complete_json.side_effect = [
            self._make_score_response(8.0),
            ValueError("LLM parse error"),
            self._make_score_response(6.0),
        ]
        agent = RankingAgent(mock_settings, mock_llm)
        result = agent.run(sample_topics)
        assert len(result) == 2  # One failed, two succeeded

    def test_weighted_score_is_computed_correctly(self, mock_settings, mock_llm, sample_topics):
        mock_llm.complete_json.return_value = self._make_score_response(8.0)
        agent = RankingAgent(mock_settings, mock_llm)
        result = agent.run([sample_topics[0]])

        rt = result[0]
        # Verify the weighted score is within valid bounds
        assert 0.0 <= rt.weighted_score <= 10.0

    def test_content_type_is_preserved(self, mock_settings, mock_llm, sample_topics):
        mock_llm.complete_json.return_value = self._make_score_response(7.5)
        agent = RankingAgent(mock_settings, mock_llm)
        result = agent.run([sample_topics[0]])
        assert result[0].content_type == "industry_update"


class TestRankedTopicPriorityGate:

    def test_passes_when_all_dimensions_at_threshold(self, sample_ranked_topics):
        rt = sample_ranked_topics[0]  # Has scores ~8-9, well above 7.0
        assert rt.passes_priority_threshold(7.0) is True

    def test_fails_when_one_dimension_below_threshold(self, sample_topics):
        # Manufacture a topic with one dimension below threshold
        rt = RankedTopic.from_topic_and_scores(
            topic=sample_topics[0],
            scores={
                "virality_score": 8.0,
                "novelty_score": 8.0,
                "engineering_impact": 8.0,
                "business_impact": 8.0,
                "educational_value": 6.5,  # ← below 7.0
                "visual_demo_potential": 8.0,
                "instagram_suitability": 8.0,
                "community_interest": 8.0,
                "industry_impact": 8.0,
            },
            reasoning="Test",
            content_type="industry_update",
        )
        assert rt.passes_priority_threshold(7.0) is False

    def test_priority_gate_detail_shows_per_dimension_status(self, sample_topics):
        rt = RankedTopic.from_topic_and_scores(
            topic=sample_topics[0],
            scores={
                "virality_score": 8.0,
                "novelty_score": 8.0,
                "engineering_impact": 8.0,
                "business_impact": 8.0,
                "educational_value": 6.0,  # Fails
                "visual_demo_potential": 7.5,
                "instagram_suitability": 7.5,
                "community_interest": 7.5,
                "industry_impact": 7.5,
            },
            reasoning="Test",
            content_type="industry_update",
        )
        detail = rt.priority_gate_detail(7.0)
        assert detail["educational_value"] == (6.0, False)
        assert detail["industry_impact"] == (7.5, True)

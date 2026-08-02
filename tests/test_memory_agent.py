"""Unit tests for MemoryAgent."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agents.memory_agent import MemoryAgent


class TestMemoryAgent:

    def setup_method(self):
        self.mock_repo = MagicMock()
        self.agent = MemoryAgent(self.mock_repo)

    def test_store_ranked_topics_calls_upsert(self, sample_ranked_topics):
        self.agent.store_ranked_topics(sample_ranked_topics, workflow="weekly")
        assert self.mock_repo.upsert_topic.call_count == len(sample_ranked_topics)
        assert self.mock_repo.upsert_topic_scores.call_count == len(sample_ranked_topics)

    def test_store_ranked_topics_empty_list(self):
        self.agent.store_ranked_topics([], workflow="weekly")
        self.mock_repo.upsert_topic.assert_not_called()

    def test_is_topic_already_processed_returns_true_when_emailed(self):
        self.mock_repo.is_topic_emailed.return_value = True
        self.mock_repo.get_recently_emailed_topic_ids.return_value = ["topic-123"]

        result = self.agent.is_topic_already_processed("topic-123", cooldown_days=14)
        assert result is True

    def test_is_topic_already_processed_returns_false_when_not_emailed(self):
        self.mock_repo.is_topic_emailed.return_value = False

        result = self.agent.is_topic_already_processed("topic-new", cooldown_days=14)
        assert result is False

    def test_is_topic_already_processed_returns_false_when_outside_cooldown(self):
        self.mock_repo.is_topic_emailed.return_value = True
        self.mock_repo.get_recently_emailed_topic_ids.return_value = []  # Not in recent

        result = self.agent.is_topic_already_processed("topic-old", cooldown_days=14)
        assert result is False

    def test_filter_unseen_topics_removes_cooldown_topics(self, sample_ranked_topics):
        # First topic is in cooldown, second and third are not
        first_id = sample_ranked_topics[0].topic.topic_id
        self.mock_repo.is_topic_emailed.side_effect = lambda tid: tid == first_id
        self.mock_repo.get_recently_emailed_topic_ids.return_value = [first_id]

        result = self.agent.filter_unseen_topics(sample_ranked_topics, cooldown_days=14)
        assert len(result) == 2
        assert all(rt.topic.topic_id != first_id for rt in result)

    def test_filter_unseen_topics_returns_all_when_none_in_cooldown(self, sample_ranked_topics):
        self.mock_repo.is_topic_emailed.return_value = False
        self.mock_repo.get_recently_emailed_topic_ids.return_value = []

        result = self.agent.filter_unseen_topics(sample_ranked_topics, cooldown_days=14)
        assert len(result) == len(sample_ranked_topics)

    def test_mark_as_emailed_calls_repo(self, sample_ranked_topics):
        topic_ids = [rt.topic.topic_id for rt in sample_ranked_topics[:2]]
        self.agent.mark_as_emailed(
            topic_ids=topic_ids,
            workflow="weekly",
            subject="Test Weekly",
            recipient="test@example.com",
        )
        self.mock_repo.mark_topics_emailed.assert_called_once_with(topic_ids)
        self.mock_repo.log_email.assert_called_once()

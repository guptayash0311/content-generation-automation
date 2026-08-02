"""Unit tests for EmailAgent."""

from __future__ import annotations

from unittest.mock import MagicMock, patch
from datetime import datetime, timezone

import pytest

from agents.email_agent import EmailAgent
from models.email_payload import (
    PriorityEmailPayload, WeeklyEmailPayload, TrendSummary
)


def _make_weekly_payload(sample_ranked_topics, reel_briefs) -> WeeklyEmailPayload:
    """Build a minimal WeeklyEmailPayload for testing."""
    trends = [
        TrendSummary(
            rank=i + 1,
            title=rt.topic.title,
            explanation=rt.topic.summary,
            why_it_matters=rt.reasoning,
            source_count=rt.topic.source_count,
            weighted_score=rt.weighted_score,
        )
        for i, rt in enumerate(sample_ranked_topics[:5])
    ] + [
        TrendSummary(rank=j + 4, title=f"Trend {j}", explanation="Explain", why_it_matters="Because", source_count=1, weighted_score=5.0)
        for j in range(5 - len(sample_ranked_topics[:5]))
    ]
    # Pad to 5
    while len(trends) < 5:
        trends.append(TrendSummary(rank=len(trends)+1, title="Placeholder", explanation="Test", why_it_matters="Test", source_count=1, weighted_score=5.0))

    return WeeklyEmailPayload(
        reel_briefs=reel_briefs[:2],
        top_5_trends=trends[:5],
        emerging_trends=["Signal A"],
        upcoming_releases=["Release B"],
        upcoming_events=["Conference C"],
        week_start=datetime(2025, 7, 7, tzinfo=timezone.utc),
        week_end=datetime(2025, 7, 14, tzinfo=timezone.utc),
    )


class TestEmailAgent:

    def setup_method(self):
        self.mock_settings = MagicMock()
        self.mock_settings.email_to = "test@example.com"
        self.mock_smtp = MagicMock()

    def test_send_weekly_email_returns_true_on_success(
        self, sample_ranked_topics, sample_news_items
    ):
        from models.reel_brief import ReelBrief, ScriptBeat

        brief = ReelBrief(
            topic_id="test-id",
            title="Test Reel",
            topic="Testing",
            summary="A test brief",
            why_it_matters="Important",
            target_audience="Developers",
            hooks=["Hook 1", "Hook 2", "Hook 3"],
            best_hook="Hook 1",
            story_flow=["Beat 1", "Beat 2", "Beat 3", "Beat 4"],
            spoken_script=[
                ScriptBeat(
                    section="00:00–00:06 | Hook",
                    spoken_dialogue="This new AI tool changes how engineers build apps.",
                    on_camera_action="Look directly at camera, excited gesture",
                    on_screen_text="Game Changing AI Tool",
                ),
            ],
            demo_steps=[],
            camera_plan="Talking head",
            broll_suggestions=["B-roll 1"],
            screen_recording_checklist=[],
            on_screen_text=["Text 1"],
            thumbnail_text="THUMBNAIL",
            cta="Follow for more",
            caption="Full caption here",
            hashtags=[f"tag{i}" for i in range(30)],
            estimated_reel_length_seconds=60,
            estimated_shoot_time_minutes=30,
            references=["https://example.com"],
            confidence_score=0.9,
        )

        payload = _make_weekly_payload(sample_ranked_topics, [brief, brief])

        agent = EmailAgent(self.mock_settings, self.mock_smtp)
        result = agent.send_weekly_email(payload)

        assert result is True
        self.mock_smtp.send.assert_called_once()
        call_kwargs = self.mock_smtp.send.call_args.kwargs
        assert call_kwargs["to"] == "test@example.com"
        assert "Weekly" in call_kwargs["subject"]

    def test_send_weekly_email_returns_false_on_smtp_failure(
        self, sample_ranked_topics, sample_news_items
    ):
        from models.reel_brief import ReelBrief

        brief = ReelBrief(
            topic_id="test-id", title="Test Reel", topic="Testing",
            summary="A test brief", why_it_matters="Important",
            target_audience="Devs",
            hooks=["H1", "H2", "H3"], best_hook="H1",
            story_flow=["B1", "B2", "B3", "B4"], demo_steps=[],
            camera_plan="TH", broll_suggestions=["B"], screen_recording_checklist=[],
            on_screen_text=["T"], thumbnail_text="THUMB", cta="Follow",
            caption="Caption", hashtags=[f"t{i}" for i in range(30)],
            estimated_reel_length_seconds=60, estimated_shoot_time_minutes=30,
            references=["https://example.com"], confidence_score=0.8,
        )
        payload = _make_weekly_payload(sample_ranked_topics, [brief, brief])

        self.mock_smtp.send.side_effect = RuntimeError("SMTP failed")

        agent = EmailAgent(self.mock_settings, self.mock_smtp)
        result = agent.send_weekly_email(payload)

        assert result is False

    def test_send_priority_email_returns_true_on_success(
        self, sample_ranked_topics, sample_news_items
    ):
        from models.reel_brief import ReelBrief

        brief = ReelBrief(
            topic_id="priority-id", title="Priority Reel", topic="Urgent topic",
            summary="Urgent brief", why_it_matters="Breaking now",
            target_audience="All devs",
            hooks=["H1", "H2", "H3"], best_hook="H1",
            story_flow=["B1", "B2", "B3", "B4"], demo_steps=[],
            camera_plan="TH", broll_suggestions=["B"], screen_recording_checklist=[],
            on_screen_text=["T"], thumbnail_text="BREAKING", cta="Post NOW",
            caption="Urgent caption", hashtags=[f"t{i}" for i in range(30)],
            estimated_reel_length_seconds=30, estimated_shoot_time_minutes=15,
            references=["https://example.com"], confidence_score=0.95,
        )
        payload = PriorityEmailPayload(
            reel_brief=brief,
            trigger_reason="All 5 conditions exceeded 7.0",
            urgency_level="CRITICAL",
            conditions_met={
                "industry_impact": 9.0,
                "virality_score": 9.5,
                "educational_value": 8.5,
                "instagram_suitability": 8.0,
                "visual_demo_potential": 9.0,
            },
        )

        agent = EmailAgent(self.mock_settings, self.mock_smtp)
        result = agent.send_priority_email(payload)

        assert result is True
        call_kwargs = self.mock_smtp.send.call_args.kwargs
        assert "PRIORITY" in call_kwargs["subject"]
        assert "CRITICAL" in call_kwargs["subject"]

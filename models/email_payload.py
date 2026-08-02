"""
Email payload models — typed containers for email content.

WeeklyEmailPayload holds all content for the Monday weekly email.
PriorityEmailPayload holds content for the priority alert email.
Both are consumed by the EmailAgent and rendered by Jinja2 templates.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from pydantic import BaseModel, Field

from models.ranked_topic import RankedTopic
from models.reel_brief import ReelBrief


class TrendSummary(BaseModel):
    """
    A lightweight summary of a ranked topic for the Top 5 Trends section.

    Does not include a full Reel Brief — just awareness-level content.
    """

    rank: int = Field(ge=1, le=5, description="Position in the Top 5 list")
    title: str
    explanation: str = Field(description="What this topic is about")
    why_it_matters: str = Field(description="Why this trend is significant right now")
    source_count: int = Field(description="Number of distinct sources covering this topic")
    weighted_score: float = Field(description="Final weighted score from the RankingAgent")


class WeeklyEmailPayload(BaseModel):
    """
    All content required to render and send the Weekly Content Radar email.

    Consumed by EmailAgent.send_weekly_email() and the weekly_email.html template.
    """

    # The two selected Reel Briefs (exactly 2)
    reel_briefs: Annotated[list[ReelBrief], Field(min_length=2, max_length=2)] = Field(
        description="Two production-ready Reel Briefs — the core deliverable"
    )

    # Top 5 ranked topics (awareness only — no full brief)
    top_5_trends: Annotated[list[TrendSummary], Field(min_length=5, max_length=5)] = Field(
        description="Five highest-ranked topics with brief explanations"
    )

    # Supporting intelligence sections
    emerging_trends: list[str] = Field(
        description="Short bullet points on signals worth watching"
    )
    upcoming_releases: list[str] = Field(
        description="Upcoming AI product launches or model releases"
    )
    upcoming_events: list[str] = Field(
        description="AI conferences and community events in the coming weeks"
    )

    # Analysis window metadata
    week_start: datetime = Field(description="Start of the 7-day analysis window")
    week_end: datetime = Field(description="End of the analysis window (now)")
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PriorityEmailPayload(BaseModel):
    """
    All content required to render and send the Priority Content Radar email.

    Only created when ALL five priority gate conditions are met.
    Consumed by EmailAgent.send_priority_email() and priority_email.html.
    """

    # One priority Reel Brief
    reel_brief: ReelBrief

    # Why this triggered
    trigger_reason: str = Field(
        description="Human-readable explanation of why this topic triggered the priority alert"
    )
    urgency_level: str = Field(
        description="'CRITICAL' | 'HIGH' | 'ELEVATED' — computed from score magnitudes"
    )

    # Per-dimension scores that passed the gate (for transparency in the email)
    conditions_met: dict[str, float] = Field(
        description="Mapping of each priority condition name to its score"
    )

    detected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

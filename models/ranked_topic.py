"""
RankedTopic — A Topic enriched with multi-dimensional quality scores.

The RankingAgent produces RankedTopics by asking the LLM to evaluate
each Topic across eight scoring dimensions plus an industry impact score.
A weighted final score is computed automatically.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from models.topic import Topic


# ---------------------------------------------------------------------------
# Scoring dimension weights — must sum to 1.0
# ---------------------------------------------------------------------------
SCORE_WEIGHTS: dict[str, float] = {
    "virality_score": 0.15,
    "novelty_score": 0.20,
    "engineering_impact": 0.15,
    "business_impact": 0.10,
    "educational_value": 0.15,
    "visual_demo_potential": 0.10,
    "instagram_suitability": 0.10,
    "community_interest": 0.05,
}


def compute_weighted_score(scores: dict[str, float]) -> float:
    """Compute the final weighted score from individual dimension scores."""
    total = sum(scores.get(dim, 0.0) * weight for dim, weight in SCORE_WEIGHTS.items())
    return round(min(total, 10.0), 3)


class RankedTopic(BaseModel):
    """
    A Topic with all scoring dimensions populated and a computed final score.

    Flow: RankingAgent → Decision Gate → BriefGenerationAgent.

    The `industry_impact` dimension is evaluated separately from the
    weighted score — it is used only in the Priority workflow gate.
    """

    topic: Topic

    # ── Individual dimension scores (0–10 scale) ────────────────────────
    virality_score: float = Field(ge=0.0, le=10.0)
    novelty_score: float = Field(ge=0.0, le=10.0)
    engineering_impact: float = Field(ge=0.0, le=10.0)
    business_impact: float = Field(ge=0.0, le=10.0)
    educational_value: float = Field(ge=0.0, le=10.0)
    visual_demo_potential: float = Field(ge=0.0, le=10.0)
    instagram_suitability: float = Field(ge=0.0, le=10.0)
    community_interest: float = Field(ge=0.0, le=10.0)

    # ── Priority gate dimension (evaluated separately) ───────────────────
    industry_impact: float = Field(ge=0.0, le=10.0)

    # ── Final computed score ─────────────────────────────────────────────
    weighted_score: float = Field(ge=0.0, le=10.0)

    # ── LLM justification ───────────────────────────────────────────────
    reasoning: str = Field(description="LLM explanation for the assigned scores")

    # ── Content archetype — used by the diversity planner ────────────────
    content_type: str = Field(
        description=(
            "'industry_update' | 'engineering_deep_dive' | 'tool_tutorial' | "
            "'research_paper' | 'company_news' | 'viral_discussion'"
        )
    )

    @property
    def content_category(self) -> str:
        """Topic category string delegated from inner Topic model."""
        return self.topic.content_category


    @classmethod
    def from_topic_and_scores(
        cls,
        *,
        topic: Topic,
        scores: dict[str, float],
        reasoning: str,
        content_type: str,
    ) -> "RankedTopic":
        """
        Factory — builds a RankedTopic and auto-computes the weighted score.

        Args:
            topic: The Topic being scored.
            scores: Dict mapping dimension names to float scores (0–10).
            reasoning: LLM explanation for the scores.
            content_type: Content archetype string.

        Returns:
            New RankedTopic with weighted_score computed.
        """
        weighted = compute_weighted_score(scores)
        return cls(
            topic=topic,
            weighted_score=weighted,
            reasoning=reasoning,
            content_type=content_type,
            virality_score=scores.get("virality_score", 0.0),
            novelty_score=scores.get("novelty_score", 0.0),
            engineering_impact=scores.get("engineering_impact", 0.0),
            business_impact=scores.get("business_impact", 0.0),
            educational_value=scores.get("educational_value", 0.0),
            visual_demo_potential=scores.get("visual_demo_potential", 0.0),
            instagram_suitability=scores.get("instagram_suitability", 0.0),
            community_interest=scores.get("community_interest", 0.0),
            industry_impact=scores.get("industry_impact", 0.0),
        )

    def passes_priority_threshold(self, threshold: float = 7.0) -> bool:
        """
        Return True if ALL five priority-gate conditions meet or exceed the threshold.

        Conditions (all must pass):
          - industry_impact >= threshold
          - virality_score >= threshold
          - educational_value >= threshold
          - instagram_suitability >= threshold
          - visual_demo_potential >= threshold
        """
        return all([
            self.industry_impact >= threshold,
            self.virality_score >= threshold,
            self.educational_value >= threshold,
            self.instagram_suitability >= threshold,
            self.visual_demo_potential >= threshold,
        ])

    def priority_gate_detail(self, threshold: float = 7.0) -> dict[str, tuple[float, bool]]:
        """
        Return per-dimension pass/fail status for the priority gate.

        Returns:
            Dict mapping dimension name to (score, passed) tuple.
        """
        return {
            "industry_impact": (self.industry_impact, self.industry_impact >= threshold),
            "virality_score": (self.virality_score, self.virality_score >= threshold),
            "educational_value": (self.educational_value, self.educational_value >= threshold),
            "instagram_suitability": (
                self.instagram_suitability, self.instagram_suitability >= threshold
            ),
            "visual_demo_potential": (
                self.visual_demo_potential, self.visual_demo_potential >= threshold
            ),
        }

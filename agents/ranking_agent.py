"""
RankingAgent — Scores each Topic across all quality dimensions.

For each Topic, the agent calls the LLM to evaluate:
  Virality, Novelty, Engineering Impact, Business Impact,
  Educational Value, Visual Demo Potential, Instagram Suitability,
  Community Interest, Industry Impact

A weighted final score is computed from the first eight dimensions.
Industry Impact is stored separately for the Priority workflow gate.

Topics are scored individually (not batched) to ensure accurate,
focused evaluation without cross-contamination between topics.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from config.settings import Settings
from models.ranked_topic import RankedTopic
from models.topic import Topic
from services.openrouter_service import OpenRouterService


# ---------------------------------------------------------------------------
# LLM response schema for topic scoring
# ---------------------------------------------------------------------------

class TopicScoreResponse(BaseModel):
    """LLM response for a single topic's dimensional scores."""
    virality_score: float = Field(ge=0.0, le=10.0)
    novelty_score: float = Field(ge=0.0, le=10.0)
    engineering_impact: float = Field(ge=0.0, le=10.0)
    business_impact: float = Field(ge=0.0, le=10.0)
    educational_value: float = Field(ge=0.0, le=10.0)
    visual_demo_potential: float = Field(ge=0.0, le=10.0)
    instagram_suitability: float = Field(ge=0.0, le=10.0)
    community_interest: float = Field(ge=0.0, le=10.0)
    industry_impact: float = Field(ge=0.0, le=10.0)
    content_type: str = Field(
        description=(
            "'industry_update' | 'engineering_deep_dive' | 'tool_tutorial' | "
            "'research_paper' | 'company_news' | 'viral_discussion'"
        )
    )
    reasoning: str = Field(description="2–4 sentence justification for the scores")


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class RankingAgent(BaseAgent):
    """
    Evaluates and ranks Topics using multi-dimensional LLM scoring.

    Each topic is scored in a separate LLM call for accuracy.
    Failed scorings are logged and skipped — the pipeline continues
    with whatever topics could be scored successfully.

    Args:
        settings: Platform configuration.
        llm: OpenRouterService instance.
    """

    def __init__(self, settings: Settings, llm: OpenRouterService) -> None:
        super().__init__("RankingAgent")
        self._settings = settings
        self._llm = llm
        self._model = settings.models.get("ranking_model", "google/gemini-2.0-flash-001")

    def run(self, topics: list[Topic]) -> list[RankedTopic]:
        """
        Score and rank all Topics.

        Args:
            topics: Topics from TrendAnalysisAgent.

        Returns:
            List of RankedTopics sorted by weighted_score descending.
        """
        start = self._log_start(f"rank_topics ({len(topics)} topics)")

        if not topics:
            self.logger.warning("No topics received — returning empty list.")
            return []

        system_prompt = self._load_system_prompt()
        ranked: list[RankedTopic] = []

        for i, topic in enumerate(topics, 1):
            self.logger.debug(
                "Scoring topic %d/%d: '%s'", i, len(topics), topic.title[:70]
            )
            try:
                ranked_topic = self._score_topic(topic, system_prompt)
                ranked.append(ranked_topic)
            except Exception as exc:
                self.logger.error(
                    "Scoring failed for topic '%s': %s — skipping.",
                    topic.title[:60], exc,
                )

        ranked.sort(key=lambda rt: rt.weighted_score, reverse=True)

        self._log_end("rank_topics", start)
        if ranked:
            self.logger.info(
                "Ranked %d topics. #1: '%s' (%.2f)  #last: '%s' (%.2f)",
                len(ranked),
                ranked[0].topic.title[:50], ranked[0].weighted_score,
                ranked[-1].topic.title[:50], ranked[-1].weighted_score,
            )
        return ranked

    def _score_topic(self, topic: Topic, system_prompt: str) -> RankedTopic:
        """Score a single topic via the LLM and build a RankedTopic."""
        user_message = self._build_scoring_message(topic)

        score_response: TopicScoreResponse = self._llm.complete_json(
            model=self._model,
            system_prompt=system_prompt,
            user_message=user_message,
            response_model=TopicScoreResponse,
            temperature=0.1,
            max_tokens=1024,
        )

        scores = {
            "virality_score": score_response.virality_score,
            "novelty_score": score_response.novelty_score,
            "engineering_impact": score_response.engineering_impact,
            "business_impact": score_response.business_impact,
            "educational_value": score_response.educational_value,
            "visual_demo_potential": score_response.visual_demo_potential,
            "instagram_suitability": score_response.instagram_suitability,
            "community_interest": score_response.community_interest,
            "industry_impact": score_response.industry_impact,
        }

        return RankedTopic.from_topic_and_scores(
            topic=topic,
            scores=scores,
            reasoning=score_response.reasoning,
            content_type=score_response.content_type,
        )

    def _load_system_prompt(self) -> str:
        prompt_path = Path("prompts/ranking_prompt.txt")
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8")
        return (
            "You are an expert AI content strategist who evaluates AI topics for "
            "Instagram Reels targeted at developers and tech enthusiasts.\n\n"
            "Score each topic from 0 to 10 on all dimensions. Be strict: "
            "only truly exceptional topics earn above 8. "
            "A topic about a minor model update should score 4–5 on virality. "
            "A breakthrough paper getting viral attention might score 9–10.\n\n"
            "Scoring rubric:\n"
            "0–3: Low — minor, niche, or irrelevant\n"
            "4–5: Medium — interesting but not exceptional\n"
            "6–7: Good — worth covering\n"
            "8–9: High — strong content candidate\n"
            "10: Exceptional — once-in-a-year industry event"
        )

    def _build_scoring_message(self, topic: Topic) -> str:
        sources_text = "\n".join([
            f"  • [{s.source}] {s.title[:80]} ({s.published_at.strftime('%Y-%m-%d')})"
            for s in topic.sources[:5]
        ])
        return (
            f"Topic: {topic.title}\n\n"
            f"Category: {topic.content_category}\n\n"
            f"Summary: {topic.summary}\n\n"
            f"Source count: {topic.source_count} distinct sources\n"
            f"Sources:\n{sources_text}\n\n"
            "Score this topic on each dimension (0–10) and return JSON:\n\n"
            "{\n"
            '  "virality_score": <float>,         // social spread & buzz potential\n'
            '  "novelty_score": <float>,           // genuinely new vs incremental\n'
            '  "engineering_impact": <float>,      // affects how devs build things\n'
            '  "business_impact": <float>,         // industry/commercial significance\n'
            '  "educational_value": <float>,       // teaches something valuable\n'
            '  "visual_demo_potential": <float>,   // can be shown visually on screen\n'
            '  "instagram_suitability": <float>,   // format fits Reels (15–90s)\n'
            '  "community_interest": <float>,      // Reddit/HN/Twitter discussion level\n'
            '  "industry_impact": <float>,         // long-term industry significance\n'
            '  "content_type": "<type>",           // industry_update|engineering_deep_dive|'
            'tool_tutorial|research_paper|company_news|viral_discussion\n'
            '  "reasoning": "<2-4 sentence justification>"\n'
            "}"
        )

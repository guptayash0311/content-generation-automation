"""
BriefGenerationAgent — Generates production-ready Instagram Reel Briefs.

For each selected RankedTopic, this agent calls the LLM with a rich,
detailed prompt and parses the response into a fully validated ReelBrief.

The brief contains everything a solo creator needs:
hooks, story flow, demo steps, camera plan, B-roll, captions, hashtags,
estimated duration, and shoot time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from config.settings import Settings
from models.ranked_topic import RankedTopic
from models.reel_brief import ReelBrief, ScriptBeat
from services.openrouter_service import OpenRouterService


# ---------------------------------------------------------------------------
# LLM response schema — mirrors ReelBrief but without generated_at
# ---------------------------------------------------------------------------

class ReelBriefLLMResponse(BaseModel):
    """Direct LLM output — parsed and then hydrated into ReelBrief."""
    title: str
    topic: str
    summary: str
    why_it_matters: str
    target_audience: str
    hooks: Annotated[list[str], Field(min_length=3, max_length=3)]
    best_hook: str
    story_flow: list[str]
    spoken_script: list[ScriptBeat] = Field(default_factory=list)
    demo_steps: list[str]
    camera_plan: str
    broll_suggestions: list[str]
    screen_recording_checklist: list[str]
    on_screen_text: list[str]
    thumbnail_text: str
    cta: str
    caption: str
    hashtags: list[str]
    estimated_reel_length_seconds: int = Field(ge=15, le=90)
    estimated_shoot_time_minutes: int = Field(ge=5)
    references: list[str]
    confidence_score: float = Field(ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class BriefGenerationAgent(BaseAgent):
    """
    Generates production-ready Instagram Reel Briefs from RankedTopics.

    Args:
        settings: Platform configuration.
        llm: OpenRouterService instance.
    """

    def __init__(self, settings: Settings, llm: OpenRouterService) -> None:
        super().__init__("BriefGenerationAgent")
        self._settings = settings
        self._llm = llm
        self._model = settings.models.get("brief_model", "anthropic/claude-sonnet-4-5")

    def generate(self, ranked_topic: RankedTopic) -> ReelBrief:
        """
        Generate a complete Reel Brief for the given ranked topic.

        Args:
            ranked_topic: A high-scoring RankedTopic to create a brief for.

        Returns:
            Fully validated ReelBrief instance.

        Raises:
            ValueError: If the LLM response cannot be parsed or validated.
            RuntimeError: If all LLM retry attempts fail.
        """
        start = self._log_start(f"generate_brief '{ranked_topic.topic.title[:60]}'")

        system_prompt = self._load_system_prompt()
        user_message = self._build_user_message(ranked_topic)

        llm_response: ReelBriefLLMResponse = self._llm.complete_json(
            model=self._model,
            system_prompt=system_prompt,
            user_message=user_message,
            response_model=ReelBriefLLMResponse,
            temperature=0.65,   # Slightly higher temperature for creative brief writing
            max_tokens=2000,
        )

        brief = ReelBrief(
            topic_id=ranked_topic.topic.topic_id,
            title=llm_response.title,
            topic=llm_response.topic,
            summary=llm_response.summary,
            why_it_matters=llm_response.why_it_matters,
            target_audience=llm_response.target_audience,
            hooks=llm_response.hooks,
            best_hook=llm_response.best_hook,
            story_flow=llm_response.story_flow,
            spoken_script=llm_response.spoken_script,
            demo_steps=llm_response.demo_steps,
            camera_plan=llm_response.camera_plan,
            broll_suggestions=llm_response.broll_suggestions,
            screen_recording_checklist=llm_response.screen_recording_checklist,
            on_screen_text=llm_response.on_screen_text,
            thumbnail_text=llm_response.thumbnail_text,
            cta=llm_response.cta,
            caption=llm_response.caption,
            hashtags=llm_response.hashtags,
            estimated_reel_length_seconds=llm_response.estimated_reel_length_seconds,
            estimated_shoot_time_minutes=llm_response.estimated_shoot_time_minutes,
            references=llm_response.references,
            confidence_score=llm_response.confidence_score,
        )

        self._log_end("generate_brief", start)
        self.logger.info(
            "Brief generated: '%s' | confidence=%.2f | ~%ds Reel",
            brief.title, brief.confidence_score, brief.estimated_reel_length_seconds,
        )
        return brief

    def _load_system_prompt(self) -> str:
        prompt_path = Path("prompts/brief_prompt.txt")
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8")
        return (
            "You are an expert Instagram Reels content strategist specialising in AI/ML "
            "content for developer and tech enthusiast audiences.\n\n"
            "Generate production-ready Reel Briefs that are:\n"
            "- Specific and actionable (no vague guidance)\n"
            "- Optimised for solo creator production\n"
            "- Educationally valuable AND engaging\n"
            "- Formatted for 15–90 second Reels\n\n"
            "Hooks must grab attention in the first 2 seconds. "
            "Story flow must be tight with no wasted time. "
            "Camera plan must be realistic for a single person with a laptop/phone."
        )

    def _build_user_message(self, rt: RankedTopic) -> str:
        sources = "\n".join([f"  - {s.url}" for s in rt.topic.sources[:5]])
        return (
            f"Generate a complete Instagram Reel Brief for this topic.\n\n"
            f"━━━ TOPIC ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"Title: {rt.topic.title}\n"
            f"Category: {rt.content_category}\n"
            f"Summary: {rt.topic.summary}\n\n"
            f"━━━ SCORES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"Virality: {rt.virality_score}/10\n"
            f"Educational Value: {rt.educational_value}/10\n"
            f"Visual Demo Potential: {rt.visual_demo_potential}/10\n"
            f"Instagram Suitability: {rt.instagram_suitability}/10\n"
            f"Weighted Score: {rt.weighted_score}/10\n\n"
            f"━━━ ANALYST NOTES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"{rt.reasoning}\n\n"
            f"━━━ SOURCES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"{sources}\n\n"
            "Return a JSON object with ALL of these fields:\n\n"
            "title               — short punchy Reel title (≤60 chars)\n"
            "topic               — one-sentence topic description\n"
            "summary             — 2–3 sentence creator briefing\n"
            "why_it_matters      — why this is timely and relevant\n"
            "target_audience     — who this is for\n"
            "hooks               — array of EXACTLY 3 opening lines\n"
            "best_hook           — which of the 3 to use\n"
            "story_flow          — array of 4–6 ordered story beats\n"
            "spoken_script       — array of objects [{section, spoken_dialogue, on_camera_action, on_screen_text}] forming a complete teleprompter script for 45-60s Reel\n"
            "demo_steps          — array of demo steps (empty if no demo)\n"
            "camera_plan         — camera angles and visual approach\n"
            "broll_suggestions   — array of B-roll ideas or stock keywords\n"
            "screen_recording_checklist — step-by-step screen recording guide\n"
            "on_screen_text      — array of text overlay suggestions\n"
            "thumbnail_text      — bold thumbnail text (≤6 words)\n"
            "cta                 — specific call-to-action\n"
            "caption             — full Instagram caption with emojis\n"
            "hashtags            — array of 30 hashtags (without #)\n"
            "estimated_reel_length_seconds — integer 15–90\n"
            "estimated_shoot_time_minutes  — integer ≥5\n"
            "references          — array of source URLs\n"
            "confidence_score    — float 0.0–1.0"
        )

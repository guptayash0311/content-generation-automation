"""
Priority Content Radar Pipeline — Workflow B.

Runs every 3 days. Analyses the previous 72 hours.
Only sends an email if ALL five priority gate conditions are met.
Silent exit (no email, no error) otherwise.

Priority Gate — ALL conditions must pass:
  industry_impact    >= threshold (default 7.0)
  virality_score     >= threshold
  educational_value  >= threshold
  instagram_suitability >= threshold
  visual_demo_potential >= threshold
  AND topic not already emailed (cooldown)

Pipeline stages:
  [1] ResearchAgent    — collect from all sources (72h window)
  [2] TrendAnalysisAgent — cluster items into topics
  [3] RankingAgent     — score all topics on 9 dimensions
  [4] Priority Gate    — filter topics that pass ALL 5 conditions
  [5] MemoryAgent      — check cooldown for each passing topic
  [6] BriefGenerationAgent — generate 1 priority Reel Brief
  [7] EmailAgent       — render and send priority HTML email
  [8] MemoryAgent      — mark topic as emailed
"""

from __future__ import annotations

import time

from agents.brief_generation_agent import BriefGenerationAgent
from agents.email_agent import EmailAgent
from agents.memory_agent import MemoryAgent
from agents.ranking_agent import RankingAgent
from agents.research_agent import ResearchAgent
from agents.trend_analysis_agent import TrendAnalysisAgent
from config.settings import Settings
from models.email_payload import PriorityEmailPayload
from models.ranked_topic import RankedTopic
from models.workflow_result import WorkflowResult, WorkflowStatus
from utils.date_utils import priority_window
from utils.logger import get_logger

logger = get_logger(__name__)

PRIORITY_WINDOW_HOURS = 72   # 3 days × 24 hours


class PriorityPipeline:
    """
    Orchestrates Workflow B — Priority Content Radar.

    If no topic passes the priority gate, exits silently (no email, no error).

    Args:
        settings: Platform configuration (priority threshold, email, etc.).
        research_agent: Collects news from all sources.
        trend_agent: Clusters items into topics.
        ranking_agent: Scores topics on all dimensions.
        brief_agent: Generates one priority Reel Brief.
        email_agent: Renders and sends the priority HTML email.
        memory_agent: Reads/writes persistent state (SQLite).
    """

    def __init__(
        self,
        settings: Settings,
        research_agent: ResearchAgent,
        trend_agent: TrendAnalysisAgent,
        ranking_agent: RankingAgent,
        brief_agent: BriefGenerationAgent,
        email_agent: EmailAgent,
        memory_agent: MemoryAgent,
    ) -> None:
        self._settings = settings
        self._research = research_agent
        self._trends = trend_agent
        self._ranking = ranking_agent
        self._brief = brief_agent
        self._email = email_agent
        self._memory = memory_agent
        self._threshold = settings.priority_threshold

    def run(self, dry_run: bool = False) -> WorkflowResult:
        """
        Execute the priority pipeline.

        Args:
            dry_run: If True, skip email sending and database writes.

        Returns:
            WorkflowResult. If no qualifying topic found: status=NO_QUALIFYING_TOPIC.
        """
        pipeline_start = time.monotonic()
        window_start, window_end = priority_window()

        logger.info("=" * 70)
        logger.info("  PRIORITY CONTENT RADAR  |  72h window ending %s", window_end.date())
        logger.info("  Priority threshold: %.1f/10 on all 5 dimensions", self._threshold)
        logger.info("  dry_run=%s", dry_run)
        logger.info("=" * 70)

        # ── [1] Research ──────────────────────────────────────────────────
        logger.info("[1/6] Collecting AI news (72-hour window)...")
        items = self._research.run(hours=PRIORITY_WINDOW_HOURS)

        if not items:
            return self._no_qualifying(
                pipeline_start,
                "No items collected in the 72-hour window.",
            )

        # ── [2] Trend Analysis ────────────────────────────────────────────
        logger.info("[2/6] Analysing trends...")
        topics, *_ = self._trends.run(items)

        if not topics:
            return self._no_qualifying(
                pipeline_start,
                "No significant topics found in the 72-hour window.",
                topics_collected=len(items),
            )

        # ── [3] Ranking ───────────────────────────────────────────────────
        logger.info("[3/6] Ranking %d topics...", len(topics))
        ranked_topics = self._ranking.run(topics)

        if not ranked_topics:
            return self._no_qualifying(
                pipeline_start,
                "No topics could be scored.",
                topics_collected=len(items),
                topics_after_dedup=len(topics),
            )

        # ── [4] Priority Gate ─────────────────────────────────────────────
        logger.info(
            "[4/6] Evaluating priority gate (threshold=%.1f)...", self._threshold
        )
        qualifying = self._apply_priority_gate(ranked_topics)

        if not qualifying:
            logger.info(
                "No topic passed all 5 priority conditions at %.1f/10. "
                "Terminating without email. ✓",
                self._threshold,
            )
            return self._no_qualifying(
                pipeline_start,
                (
                    f"No topic met all priority conditions "
                    f"(threshold={self._threshold}/10). No email sent."
                ),
                topics_collected=len(items),
                topics_after_dedup=len(topics),
                topics_ranked=len(ranked_topics),
            )

        # Select the single best qualifying topic
        best = qualifying[0]
        gate_detail = best.priority_gate_detail(self._threshold)
        logger.info(
            "Priority topic selected: '%s' (score=%.2f)\n"
            "  Gate: %s",
            best.topic.title[:60], best.weighted_score,
            " | ".join(
                f"{dim}={score:.1f}{'✓' if passed else '✗'}"
                for dim, (score, passed) in gate_detail.items()
            ),
        )

        # ── [5] Brief Generation ──────────────────────────────────────────
        logger.info("[5/6] Generating priority Reel Brief...")
        try:
            brief = self._brief.generate(best)
        except Exception as exc:
            logger.error("Brief generation failed: %s", exc)
            return WorkflowResult(
                workflow="priority",
                status=WorkflowStatus.FAILED,
                email_sent=False,
                topics_collected=len(items),
                topics_after_dedup=len(topics),
                topics_ranked=len(ranked_topics),
                message=f"Brief generation failed: {exc}",
                execution_time_seconds=time.monotonic() - pipeline_start,
                errors=[str(exc)],
            )

        # ── [6] Email ─────────────────────────────────────────────────────
        logger.info("[6/6] Sending priority email...")
        urgency = self._compute_urgency_level(best)
        trigger_reason = self._build_trigger_reason(best)
        conditions: dict[str, float] = {
            dim: score for dim, (score, _) in gate_detail.items()
        }

        payload = PriorityEmailPayload(
            reel_brief=brief,
            trigger_reason=trigger_reason,
            urgency_level=urgency,
            conditions_met=conditions,
        )

        email_sent = False
        if dry_run:
            html = self._email.render_priority_html(payload)
            logger.info(
                "DRY RUN — Priority email rendered (%d chars). Not sent.", len(html)
            )
        else:
            # Store first, then mark emailed (order matters for audit trail)
            self._memory.store_ranked_topics([best], "priority")
            email_sent = self._email.send_priority_email(payload)
            if email_sent:
                self._memory.mark_as_emailed(
                    topic_ids=[best.topic.topic_id],
                    workflow="priority",
                    subject=f"PRIORITY Alert: {best.topic.title}",
                    recipient=self._settings.email_to,
                )
            else:
                logger.error("Priority email SMTP send failed.")

        elapsed = time.monotonic() - pipeline_start
        status = (
            WorkflowStatus.SUCCESS
            if (email_sent or dry_run)
            else WorkflowStatus.PARTIAL_SUCCESS
        )

        logger.info("=" * 70)
        logger.info(
            "  PRIORITY PIPELINE COMPLETE  |  status=%s  |  %.2fs",
            status.value, elapsed,
        )
        logger.info("=" * 70)

        return WorkflowResult(
            workflow="priority",
            status=status,
            email_sent=email_sent,
            topics_collected=len(items),
            topics_after_dedup=len(topics),
            topics_ranked=len(ranked_topics),
            briefs_generated=1,
            message=f"Priority pipeline complete. Email sent: {email_sent}.",
            execution_time_seconds=elapsed,
        )

    # ------------------------------------------------------------------
    # Priority gate
    # ------------------------------------------------------------------

    def _apply_priority_gate(self, ranked: list[RankedTopic]) -> list[RankedTopic]:
        """
        Return topics that:
          (a) pass ALL five priority gate conditions at the configured threshold
          (b) are NOT within the cooldown window

        Result is sorted by weighted_score descending.
        """
        qualifying: list[RankedTopic] = []
        cooldown_days = int(
            self._settings.thresholds.get("weekly", {}).get("cooldown_days", 14)
        )

        for rt in ranked:
            # Check all 5 dimensions
            if not rt.passes_priority_threshold(self._threshold):
                detail = rt.priority_gate_detail(self._threshold)
                failed_dims = [
                    f"{dim}={score:.1f}" for dim, (score, passed) in detail.items()
                    if not passed
                ]
                logger.debug(
                    "Priority gate FAIL for '%s' — failed dims: %s",
                    rt.topic.title[:50], ", ".join(failed_dims),
                )
                continue

            # Check cooldown
            if self._memory.is_topic_already_processed(
                rt.topic.topic_id, cooldown_days
            ):
                logger.info(
                    "Priority topic '%s' passed gate but is in cooldown — skipping.",
                    rt.topic.title[:60],
                )
                continue

            qualifying.append(rt)

        return qualifying  # Already sorted descending by RankingAgent

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_urgency_level(self, rt: RankedTopic) -> str:
        """
        Compute urgency label from the average of the five gate dimensions.

        >= 9.0  → CRITICAL
        >= 8.0  → HIGH
        else    → ELEVATED
        """
        avg = (
            rt.industry_impact
            + rt.virality_score
            + rt.educational_value
            + rt.instagram_suitability
            + rt.visual_demo_potential
        ) / 5.0

        if avg >= 9.0:
            return "CRITICAL"
        elif avg >= 8.0:
            return "HIGH"
        return "ELEVATED"

    def _build_trigger_reason(self, rt: RankedTopic) -> str:
        """Build a human-readable explanation of why this topic triggered the alert."""
        detail = rt.priority_gate_detail(self._threshold)
        scores_text = ", ".join(
            f"{dim.replace('_', ' ').title()}={score:.1f}"
            for dim, (score, _) in detail.items()
        )
        return (
            f"'{rt.topic.title}' exceeded the {self._threshold}/10 threshold on "
            f"all five priority dimensions: {scores_text}. "
            f"LLM assessment: {rt.reasoning[:250]}"
        )

    def _no_qualifying(
        self,
        start_time: float,
        message: str,
        topics_collected: int = 0,
        topics_after_dedup: int = 0,
        topics_ranked: int = 0,
    ) -> WorkflowResult:
        """Build a NO_QUALIFYING_TOPIC result — not an error, expected outcome."""
        return WorkflowResult(
            workflow="priority",
            status=WorkflowStatus.NO_QUALIFYING_TOPIC,
            email_sent=False,
            topics_collected=topics_collected,
            topics_after_dedup=topics_after_dedup,
            topics_ranked=topics_ranked,
            message=message,
            execution_time_seconds=time.monotonic() - start_time,
        )

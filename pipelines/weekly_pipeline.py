"""
Weekly Content Radar Pipeline — Workflow A.

Orchestrates the complete weekly research, analysis, ranking, brief generation,
and email dispatch cycle. Runs every Monday at 08:00 IST.

Pipeline stages:
  [1] ResearchAgent    — collect from all sources (7-day window)
  [2] TrendAnalysisAgent — cluster items into topics
  [3] RankingAgent     — score all topics on 9 dimensions
  [4] MemoryAgent      — store topics; filter cooldown suppressions
  [5] Diversity Planner — select top 2 topics with content-type diversity
  [6] BriefGenerationAgent — generate 2 Reel Briefs
  [7] EmailAgent       — render and send weekly HTML email
  [8] MemoryAgent      — mark selected topics as emailed (audit log)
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
from models.email_payload import TrendSummary, WeeklyEmailPayload
from models.ranked_topic import RankedTopic
from models.reel_brief import ReelBrief
from models.workflow_result import WorkflowResult, WorkflowStatus
from utils.date_utils import weekly_window
from utils.logger import get_logger

logger = get_logger(__name__)

WEEKLY_WINDOW_HOURS = 168   # 7 days × 24 hours


class WeeklyPipeline:
    """
    Orchestrates Workflow A — Weekly Content Radar.

    All agents are injected by the DI container in main.py.
    The pipeline is stateless; call run() to execute it.

    Args:
        settings: Platform configuration.
        research_agent: Collects news from all sources.
        trend_agent: Clusters items into topics.
        ranking_agent: Scores topics on all dimensions.
        brief_agent: Generates production Reel Briefs.
        email_agent: Renders and sends the HTML email.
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

    def run(self, dry_run: bool = False) -> WorkflowResult:
        """
        Execute the complete weekly pipeline.

        Args:
            dry_run: If True, skip email sending and database writes.
                     HTML output is logged for inspection.

        Returns:
            WorkflowResult summarising the outcome.
        """
        pipeline_start = time.monotonic()
        errors: list[str] = []
        week_start, week_end = weekly_window()

        logger.info("=" * 70)
        logger.info("  WEEKLY CONTENT RADAR  |  %s → %s", week_start.date(), week_end.date())
        logger.info("  dry_run=%s", dry_run)
        logger.info("=" * 70)

        # ── [1] Research ──────────────────────────────────────────────────
        logger.info("[1/7] Collecting AI news from all sources...")
        items = self._research.run(hours=WEEKLY_WINDOW_HOURS)

        if not items:
            return self._fail(
                pipeline_start,
                "Research returned 0 items — no sources responded.",
                errors=["All collectors returned empty results"],
            )

        # ── [2] Trend Analysis ────────────────────────────────────────────
        logger.info("[2/7] Analysing trends and extracting topics...")
        topics, emerging_signals, upcoming_events, upcoming_releases = (
            self._trends.run(items)
        )

        if not topics:
            return self._fail(
                pipeline_start,
                "TrendAnalysisAgent returned 0 topics.",
                topics_collected=len(items),
                errors=["LLM analysis produced no topics"],
            )

        # ── [3] Ranking ───────────────────────────────────────────────────
        logger.info("[3/7] Ranking %d topics...", len(topics))
        ranked_topics = self._ranking.run(topics)

        if not ranked_topics:
            return self._fail(
                pipeline_start,
                "RankingAgent produced 0 ranked topics.",
                topics_collected=len(items),
                topics_after_dedup=len(topics),
                errors=["All topics failed scoring"],
            )

        # ── [4] Memory: store + filter cooldown ───────────────────────────
        logger.info("[4/7] Applying memory filter...")
        if not dry_run:
            self._memory.store_ranked_topics(ranked_topics, "weekly")

        cooldown_days = int(
            self._settings.thresholds.get("weekly", {}).get("cooldown_days", 14)
        )
        filtered = self._memory.filter_unseen_topics(ranked_topics, cooldown_days)

        if not filtered:
            logger.info(
                "All %d topics are within the %d-day cooldown window. "
                "Proceeding with top-ranked topics anyway.",
                len(ranked_topics), cooldown_days,
            )
            filtered = ranked_topics  # Fallback: don't let cooldown kill the weekly email

        # ── [5] Diversity selection ───────────────────────────────────────
        logger.info("[5/7] Selecting 2 diverse topics for Reel Briefs...")
        selected = self._select_diverse_pair(filtered)

        if not selected:
            return self._fail(
                pipeline_start,
                "Diversity planner returned 0 selected topics.",
                topics_collected=len(items),
                topics_after_dedup=len(topics),
                topics_ranked=len(ranked_topics),
                errors=["No topics available after diversity selection"],
            )

        # ── [6] Brief Generation ──────────────────────────────────────────
        logger.info("[6/7] Generating Reel Briefs for %d topic(s)...", len(selected))
        briefs: list[ReelBrief] = []
        for rt in selected:
            try:
                brief = self._brief.generate(rt)
                briefs.append(brief)
            except Exception as exc:
                msg = f"Brief generation failed for '{rt.topic.title[:60]}': {exc}"
                logger.error(msg)
                errors.append(msg)

        if not briefs:
            return self._fail(
                pipeline_start,
                "Brief generation failed for all selected topics.",
                topics_collected=len(items),
                topics_after_dedup=len(topics),
                topics_ranked=len(ranked_topics),
                errors=errors,
            )

        # Ensure exactly 2 briefs (pad if only 1 generated — better than failing)
        if len(briefs) == 1:
            logger.warning("Only 1 brief generated; duplicating to satisfy email format.")
            briefs = briefs * 2

        # ── [7] Email ─────────────────────────────────────────────────────
        logger.info("[7/7] Preparing and sending weekly email...")
        top_5 = self._build_top_5_trends(ranked_topics[:5])
        payload = WeeklyEmailPayload(
            reel_briefs=briefs[:2],
            top_5_trends=top_5,
            emerging_trends=emerging_signals,
            upcoming_releases=upcoming_releases,
            upcoming_events=upcoming_events,
            week_start=week_start,
            week_end=week_end,
        )

        email_sent = False
        if dry_run:
            html = self._email.render_weekly_html(payload)
            logger.info("DRY RUN — Weekly email rendered (%d chars). Not sent.", len(html))
        else:
            email_sent = self._email.send_weekly_email(payload)
            if email_sent:
                topic_ids = [rt.topic.topic_id for rt in selected]
                self._memory.mark_as_emailed(
                    topic_ids=topic_ids,
                    workflow="weekly",
                    subject=(
                        f"Weekly AI Content Radar — {week_end.strftime('%Y-%m-%d')}"
                    ),
                    recipient=self._settings.email_to,
                )
            else:
                errors.append("SMTP send failed after retries")

        elapsed = time.monotonic() - pipeline_start
        status = (
            WorkflowStatus.SUCCESS
            if (email_sent or dry_run)
            else WorkflowStatus.PARTIAL_SUCCESS
        )

        logger.info("=" * 70)
        logger.info(
            "  WEEKLY PIPELINE COMPLETE  |  status=%s  |  %.2fs",
            status.value, elapsed,
        )
        logger.info("=" * 70)

        return WorkflowResult(
            workflow="weekly",
            status=status,
            email_sent=email_sent,
            topics_collected=len(items),
            topics_after_dedup=len(topics),
            topics_ranked=len(ranked_topics),
            briefs_generated=len(set(b.topic_id for b in briefs)),
            message=f"Weekly pipeline complete. Email sent: {email_sent}.",
            execution_time_seconds=elapsed,
            errors=errors,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _select_diverse_pair(self, ranked: list[RankedTopic]) -> list[RankedTopic]:
        """
        Select the best 2 topics ensuring content-type diversity.

        Strategy:
          1. Take the highest-scoring topic (rank #1) regardless of type.
          2. From the remainder, select the highest-scoring topic with
             a DIFFERENT content_type.
          3. If no diverse second option exists, take rank #2 as-is.

        This ensures the weekly email contains varied content
        (e.g. one industry update + one engineering deep dive).
        """
        if not ranked:
            return []
        if len(ranked) == 1:
            return [ranked[0]]

        first = ranked[0]
        second: RankedTopic | None = None

        for candidate in ranked[1:]:
            if candidate.content_type != first.content_type:
                second = candidate
                break

        if second is None:
            second = ranked[1]

        logger.info(
            "Diversity selection:\n"
            "  Reel 1 → '%s' (%s, score=%.2f)\n"
            "  Reel 2 → '%s' (%s, score=%.2f)",
            first.topic.title[:55], first.content_type, first.weighted_score,
            second.topic.title[:55], second.content_type, second.weighted_score,
        )
        return [first, second]

    def _build_top_5_trends(self, ranked: list[RankedTopic]) -> list[TrendSummary]:
        """Build the Top 5 trend summaries for the email's awareness section."""
        result: list[TrendSummary] = []
        for i, rt in enumerate(ranked[:5], 1):
            result.append(TrendSummary(
                rank=i,
                title=rt.topic.title,
                explanation=rt.topic.summary,
                why_it_matters=rt.reasoning,
                source_count=rt.topic.source_count,
                weighted_score=rt.weighted_score,
            ))
        # Pad to exactly 5 if fewer topics were ranked
        while len(result) < 5 and result:
            placeholder = result[-1].model_copy(update={"rank": len(result) + 1})
            result.append(placeholder)
        return result[:5]

    def _fail(
        self,
        start_time: float,
        message: str,
        topics_collected: int = 0,
        topics_after_dedup: int = 0,
        topics_ranked: int = 0,
        errors: list[str] | None = None,
    ) -> WorkflowResult:
        """Build a FAILED WorkflowResult with consistent structure."""
        logger.error("Weekly pipeline failed: %s", message)
        return WorkflowResult(
            workflow="weekly",
            status=WorkflowStatus.FAILED,
            email_sent=False,
            topics_collected=topics_collected,
            topics_after_dedup=topics_after_dedup,
            topics_ranked=topics_ranked,
            message=message,
            execution_time_seconds=time.monotonic() - start_time,
            errors=errors or [message],
        )

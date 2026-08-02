"""
MemoryAgent — Manages all interactions with the SQLite persistence layer.

Single responsibility: provide a clean, typed interface to the database
for all other agents and pipelines.

Responsibilities:
- Persisting ranked topics and their scores
- Cooldown / duplicate prevention checks
- Recording email audit events
- Querying recently processed topics

No business logic lives here — this is a pure persistence facade.
All agents that need persistent state inject MemoryAgent, never Repository.
"""

from __future__ import annotations

from agents.base_agent import BaseAgent
from database.repository import Repository
from models.ranked_topic import RankedTopic


class MemoryAgent(BaseAgent):
    """
    SQLite persistence facade for the AI Content Intelligence Platform.

    Injected by dependency injection into both pipeline orchestrators.

    Args:
        repository: Pre-initialised Repository instance.
    """

    def __init__(self, repository: Repository) -> None:
        super().__init__("MemoryAgent")
        self._repo = repository

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def store_ranked_topics(
        self, ranked_topics: list[RankedTopic], workflow: str
    ) -> None:
        """
        Persist a list of RankedTopics to the database.

        Uses upsert semantics — existing records are updated if the topic
        was previously seen with a different score.

        Args:
            ranked_topics: Topics returned by the RankingAgent.
            workflow: 'weekly' or 'priority' — identifies the source workflow.
        """
        start = self._log_start(f"store_ranked_topics (n={len(ranked_topics)}, workflow={workflow})")

        for rt in ranked_topics:
            topic = rt.topic
            self._repo.upsert_topic(
                topic_id=topic.topic_id,
                title=topic.title,
                summary=topic.summary,
                primary_source=topic.primary_source,
                primary_url=topic.primary_url,
                published_date=(
                    topic.sources[0].published_at.isoformat() if topic.sources else None
                ),
                workflow=workflow,
                weighted_score=rt.weighted_score,
                content_type=rt.content_type,
            )
            self._repo.upsert_topic_scores(
                topic.topic_id,
                {
                    "virality_score": rt.virality_score,
                    "novelty_score": rt.novelty_score,
                    "engineering_impact": rt.engineering_impact,
                    "business_impact": rt.business_impact,
                    "educational_value": rt.educational_value,
                    "visual_demo_potential": rt.visual_demo_potential,
                    "instagram_suitability": rt.instagram_suitability,
                    "community_interest": rt.community_interest,
                    "industry_impact": rt.industry_impact,
                },
            )

        self._log_end("store_ranked_topics", start)
        self.logger.info("Stored %d topics for workflow='%s'.", len(ranked_topics), workflow)

    def mark_as_emailed(
        self,
        topic_ids: list[str],
        workflow: str,
        subject: str,
        recipient: str,
    ) -> None:
        """
        Mark topics as emailed and write an audit log entry.

        Args:
            topic_ids: IDs of topics included in the sent email.
            workflow: 'weekly' or 'priority'.
            subject: Email subject line (for the audit log).
            recipient: Recipient email address.
        """
        self._repo.mark_topics_emailed(topic_ids)
        self._repo.log_email(
            workflow=workflow,
            topic_ids=topic_ids,
            subject=subject,
            recipient=recipient,
        )
        self.logger.info(
            "Marked %d topic(s) as emailed (workflow=%s).", len(topic_ids), workflow
        )

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def is_topic_already_processed(
        self, topic_id: str, cooldown_days: int = 14
    ) -> bool:
        """
        Return True if this topic is within the cooldown window.

        A topic is suppressed if it was emailed at any point, AND that
        email was sent within the last `cooldown_days` days.

        Args:
            topic_id: The topic's unique identifier.
            cooldown_days: Number of days in the cooldown period.

        Returns:
            True if the topic should be suppressed, False if it can proceed.
        """
        if self._repo.is_topic_emailed(topic_id):
            recent_ids = self._repo.get_recently_emailed_topic_ids(days=cooldown_days)
            if topic_id in recent_ids:
                return True
        return False

    def filter_unseen_topics(
        self, ranked_topics: list[RankedTopic], cooldown_days: int = 14
    ) -> list[RankedTopic]:
        """
        Remove topics within the cooldown window from the ranked list.

        Args:
            ranked_topics: Full ranked list from the RankingAgent.
            cooldown_days: Topics emailed within this window are removed.

        Returns:
            Filtered list with cooldown-suppressed topics removed.
        """
        filtered = []
        suppressed = 0
        for rt in ranked_topics:
            if self.is_topic_already_processed(rt.topic.topic_id, cooldown_days):
                self.logger.info(
                    "Cooldown suppression: '%s' (id=%s)",
                    rt.topic.title[:60], rt.topic.topic_id[:8],
                )
                suppressed += 1
            else:
                filtered.append(rt)

        self.logger.info(
            "Memory filter: %d → %d topics (%d suppressed, cooldown=%dd).",
            len(ranked_topics), len(filtered), suppressed, cooldown_days,
        )
        return filtered

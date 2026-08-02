"""
WorkflowResult — The final output of a pipeline execution.

Returned by both WeeklyPipeline.run() and PriorityPipeline.run()
to main.py as a structured, typed summary of what happened.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class WorkflowStatus(str, Enum):
    """Possible outcomes of a pipeline run."""

    SUCCESS = "success"
    NO_QUALIFYING_TOPIC = "no_qualifying_topic"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"


class WorkflowResult(BaseModel):
    """
    Structured summary of a completed pipeline run.

    Returned by both pipelines. main.py uses this to set the process exit
    code and log the final outcome.
    """

    workflow: str = Field(description="'weekly' | 'priority'")
    status: WorkflowStatus
    email_sent: bool

    # Collection statistics
    topics_collected: int = Field(default=0, description="Raw items collected from all sources")
    topics_after_dedup: int = Field(default=0, description="Topics after merging by TrendAgent")
    topics_ranked: int = Field(default=0, description="Topics scored by RankingAgent")
    briefs_generated: int = Field(default=0, description="Reel Briefs generated")

    # Summary message
    message: str

    # Timing
    execution_time_seconds: float

    # Non-fatal errors that occurred during the run
    errors: list[str] = Field(default_factory=list)

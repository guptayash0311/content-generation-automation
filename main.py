"""
main.py — CLI entrypoint for the AI Content Intelligence Platform.

This module is the single entry point. It:
  1. Parses CLI arguments (--workflow, --dry-run)
  2. Loads the Settings object (reads .env + YAML configs)
  3. Wires all dependencies together (DI container pattern)
  4. Runs the selected pipeline
  5. Exits with code 0 (success/no-qualifying) or 1 (failure)

Usage:
    python main.py --workflow weekly
    python main.py --workflow priority
    python main.py --workflow weekly --dry-run
    python main.py --workflow priority --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time

from config.settings import Settings
from utils.logger import configure_root_logger, get_logger


# ---------------------------------------------------------------------------
# Dependency injection helpers
# ---------------------------------------------------------------------------

def _build_core_services(settings: Settings):
    """Build shared services used by both pipelines."""
    from services.dedup_service import DedupService
    from services.openrouter_service import OpenRouterService
    from services.rss_service import RSSService
    from services.smtp_service import SMTPService

    rss = RSSService(timeout=settings.request_timeout)
    dedup = DedupService()
    llm = OpenRouterService(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        timeout=settings.llm_timeout,
        max_retries=settings.max_retries,
        fallback_models=settings.models.get("fallback_models", []),
    )
    smtp = SMTPService(
        host=settings.smtp_host,
        port=settings.smtp_port,
        username=settings.email_from,
        password=settings.gmail_app_password,
    )
    return rss, dedup, llm, smtp


def _build_weekly_pipeline(settings: Settings):
    """Construct and return a fully wired WeeklyPipeline."""
    from agents.brief_generation_agent import BriefGenerationAgent
    from agents.email_agent import EmailAgent
    from agents.memory_agent import MemoryAgent
    from agents.ranking_agent import RankingAgent
    from agents.research_agent import ResearchAgent
    from agents.trend_analysis_agent import TrendAnalysisAgent
    from database.repository import Repository
    from pipelines.weekly_pipeline import WeeklyPipeline

    rss, dedup, llm, smtp = _build_core_services(settings)
    repo = Repository(settings.db_path)

    return WeeklyPipeline(
        settings=settings,
        research_agent=ResearchAgent(settings, rss, dedup),
        trend_agent=TrendAnalysisAgent(settings, llm),
        ranking_agent=RankingAgent(settings, llm),
        brief_agent=BriefGenerationAgent(settings, llm),
        email_agent=EmailAgent(settings, smtp),
        memory_agent=MemoryAgent(repo),
    )


def _build_priority_pipeline(settings: Settings):
    """Construct and return a fully wired PriorityPipeline."""
    from agents.brief_generation_agent import BriefGenerationAgent
    from agents.email_agent import EmailAgent
    from agents.memory_agent import MemoryAgent
    from agents.ranking_agent import RankingAgent
    from agents.research_agent import ResearchAgent
    from agents.trend_analysis_agent import TrendAnalysisAgent
    from database.repository import Repository
    from pipelines.priority_pipeline import PriorityPipeline

    rss, dedup, llm, smtp = _build_core_services(settings)
    repo = Repository(settings.db_path)

    return PriorityPipeline(
        settings=settings,
        research_agent=ResearchAgent(settings, rss, dedup),
        trend_agent=TrendAnalysisAgent(settings, llm),
        ranking_agent=RankingAgent(settings, llm),
        brief_agent=BriefGenerationAgent(settings, llm),
        email_agent=EmailAgent(settings, smtp),
        memory_agent=MemoryAgent(repo),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ai-content-radar",
        description="AI Content Intelligence Platform — autonomous Reel Brief generator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --workflow weekly\n"
            "  python main.py --workflow priority\n"
            "  python main.py --workflow weekly --dry-run\n"
        ),
    )
    parser.add_argument(
        "--workflow",
        choices=["weekly", "priority"],
        required=True,
        help="Workflow to execute: 'weekly' (Monday report) or 'priority' (urgent alert).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help=(
            "Run the full pipeline without sending email or writing to the database. "
            "Useful for local testing and CI validation."
        ),
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    """Main entry point. Returns process exit code."""
    args = _parse_args()

    # Load all configuration (reads .env + YAML files)
    try:
        settings = Settings()  # type: ignore[call-arg]
    except Exception as exc:
        # Can't use the logger yet — print to stderr
        print(f"[FATAL] Configuration error: {exc}", file=sys.stderr)
        print(
            "Ensure .env exists and all required variables are set. "
            "See .env.example for reference.",
            file=sys.stderr,
        )
        return 1

    configure_root_logger(settings.log_level)
    logger = get_logger("main")

    dry_run = args.dry_run or settings.dry_run
    if dry_run:
        logger.info("DRY RUN mode enabled — no email or DB writes will occur.")

    logger.info(
        "Starting AI Content Intelligence Platform | workflow=%s | dry_run=%s",
        args.workflow, dry_run,
    )

    wall_start = time.monotonic()

    try:
        if args.workflow == "weekly":
            pipeline = _build_weekly_pipeline(settings)
        else:
            pipeline = _build_priority_pipeline(settings)

        result = pipeline.run(dry_run=dry_run)

    except Exception as exc:
        logger.critical("Unhandled pipeline exception: %s", exc, exc_info=True)
        return 1

    elapsed = time.monotonic() - wall_start

    logger.info(
        "Pipeline complete | status=%s | email_sent=%s | "
        "topics_collected=%d | briefs=%d | elapsed=%.2fs",
        result.status.value,
        result.email_sent,
        result.topics_collected,
        result.briefs_generated,
        elapsed,
    )

    if result.errors:
        logger.warning("%d non-fatal error(s) during run:", len(result.errors))
        for err in result.errors:
            logger.warning("  • %s", err)

    # Exit code: 0 for success or expected no-qualifying; 1 for failure
    return 1 if result.status.value == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())

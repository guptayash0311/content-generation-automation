"""Agents package — all six platform agents."""
from agents.base_agent import BaseAgent
from agents.memory_agent import MemoryAgent
from agents.research_agent import ResearchAgent
from agents.trend_analysis_agent import TrendAnalysisAgent
from agents.ranking_agent import RankingAgent
from agents.brief_generation_agent import BriefGenerationAgent
from agents.email_agent import EmailAgent

__all__ = [
    "BaseAgent",
    "MemoryAgent",
    "ResearchAgent",
    "TrendAnalysisAgent",
    "RankingAgent",
    "BriefGenerationAgent",
    "EmailAgent",
]

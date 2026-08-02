# AI Content Intelligence Platform - By Yash Gupta

> Autonomous AI research agent that delivers production-ready Instagram Reel Briefs directly to your inbox — every Monday morning and instantly when something major breaks.

---

## What This Is

A fully automated, production-grade Python platform that:

1. **Collects** AI news from 14 sources (arXiv, HuggingFace, Reddit, HN, GitHub, DeepMind, OpenAI, Meta AI, Microsoft AI, Papers With Code, Anthropic, The Rundown, Ben's Bites, Product Hunt)
2. **Analyses** and clusters related items into meaningful topics using an LLM
3. **Ranks** every topic across 9 quality dimensions (virality, novelty, engineering impact, visual demo potential, Instagram suitability, etc.)
4. **Selects** the best 2 diverse topics for the weekly report
5. **Generates** complete, production-ready Instagram Reel Briefs (hooks, story flow, demo steps, camera plan, B-roll, hashtags, captions, CTA)
6. **Emails** a beautiful dark-mode HTML report directly to you

**What it does NOT do:** Video creation, publishing, scheduling.

---

## Architecture

```
main.py
├── WeeklyPipeline (Monday 08:00 IST)
│   ├── ResearchAgent      — 14 source collectors
│   ├── TrendAnalysisAgent — LLM topic clustering
│   ├── RankingAgent       — 9-dimension scoring per topic
│   ├── MemoryAgent        — SQLite cooldown & dedup
│   ├── BriefGenerationAgent — Full Reel Brief via LLM
│   └── EmailAgent         — Jinja2 render + Gmail SMTP
│
└── PriorityPipeline (every 3 days)
    ├── [same research + analysis + ranking]
    ├── Priority Gate — ALL 5 dimensions ≥ 7.0/10
    ├── BriefGenerationAgent — 1 priority brief
    └── EmailAgent         — Urgent red alert email
```

**Design principles:** Clean Architecture · SOLID · Dependency Injection · Pydantic throughout · No LangChain/CrewAI/AutoGen

---

## Prerequisites

- Python 3.12+
- [OpenRouter API key](https://openrouter.ai/keys)
- Gmail account with an [App Password](https://myaccount.google.com/apppasswords)

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/your-username/ai-content-intelligence-platform.git
cd ai-content-intelligence-platform
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` with your values:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
EMAIL_FROM=your_gmail@gmail.com
EMAIL_TO=recipient@example.com
GMAIL_APP_PASSWORD=xxxx_xxxx_xxxx_xxxx
```

### 3. (Optional) Configure models and feeds

- **`config/models.yaml`** — change which LLM models are used for each task
- **`config/feeds.yaml`** — add or remove news sources
- **`config/thresholds.yaml`** — adjust scoring thresholds and cooldown periods

---

## Running

### Dry run (no email sent, no DB writes)

```bash
python main.py --workflow weekly --dry-run
python main.py --workflow priority --dry-run
```

### Production run

```bash
python main.py --workflow weekly
python main.py --workflow priority
```

### Run tests

```bash
pip install -r requirements-dev.txt
pytest
pytest --cov=. --cov-report=term-missing
```

---

## GitHub Actions (Automated Scheduling)

Add the following secrets to your GitHub repository (`Settings → Secrets and variables → Actions`):

| Secret | Value |
|--------|-------|
| `OPENROUTER_API_KEY` | Your OpenRouter key |
| `EMAIL_FROM` | Your Gmail address |
| `EMAIL_TO` | Recipient address |
| `GMAIL_APP_PASSWORD` | Gmail App Password |
| `GH_PAT` | (Optional) GitHub Personal Access Token — raises API rate limit |

The platform runs automatically:
- **Weekly**: Every Monday at 08:00 IST (02:30 UTC) via `weekly-content-radar.yml`
- **Priority**: Every 3 days at 08:00 IST (02:30 UTC) via `priority-content-radar.yml`

Both workflows can also be triggered manually via the GitHub Actions UI.

---

## Configuration Reference

### `config/models.yaml`

```yaml
analysis_model: "google/gemini-2.0-flash-001"   # Trend analysis & topic extraction
ranking_model:  "google/gemini-2.0-flash-001"   # Topic scoring
brief_model:    "anthropic/claude-sonnet-4-5"   # Reel Brief generation
```

Any [OpenRouter model ID](https://openrouter.ai/models) works here.

### `config/thresholds.yaml`

Key settings:

| Setting | Default | Description |
|---------|---------|-------------|
| `priority.threshold` | `7.0` | All 5 dimensions must meet this score to trigger a priority alert |
| `weekly.cooldown_days` | `14` | Topics emailed within this window are suppressed |
| `weekly.briefs_to_generate` | `2` | Number of Reel Briefs in the weekly email |

### `config/feeds.yaml`

Add new RSS feeds by adding to the appropriate section. The platform picks them up automatically — no code changes required.

---

## Project Structure

```
ai-content-intelligence-platform/
├── main.py                         # CLI entrypoint + DI container
├── config/
│   ├── settings.py                 # Pydantic BaseSettings — single config source
│   ├── feeds.yaml                  # All RSS/API source URLs
│   ├── models.yaml                 # LLM model selection per task
│   └── thresholds.yaml             # Scoring and workflow tuning
├── models/                         # Pydantic domain models
│   ├── news_item.py                # Normalised source record
│   ├── topic.py                    # Merged topic cluster
│   ├── ranked_topic.py             # Topic + scores + priority gate
│   ├── reel_brief.py               # Final deliverable
│   ├── email_payload.py            # Email template data containers
│   └── workflow_result.py          # Pipeline execution result
├── agents/                         # All 6 intelligent agents
│   ├── base_agent.py               # Abstract base with logging/timing
│   ├── memory_agent.py             # SQLite persistence facade
│   ├── research_agent.py           # 14-source news collector
│   ├── trend_analysis_agent.py     # LLM topic clustering
│   ├── ranking_agent.py            # 9-dimension LLM scoring
│   ├── brief_generation_agent.py   # Full Reel Brief generator
│   └── email_agent.py              # Jinja2 render + SMTP dispatch
├── services/                       # Infrastructure services
│   ├── rss_service.py              # RSS/Atom feed reader
│   ├── dedup_service.py            # Structural deduplication
│   ├── openrouter_service.py       # LLM client (OpenRouter API)
│   └── smtp_service.py             # Gmail SMTP client
├── pipelines/                      # Pipeline orchestrators
│   ├── weekly_pipeline.py          # 7-stage weekly workflow
│   └── priority_pipeline.py        # 6-stage priority workflow + gate
├── database/
│   ├── schema.sql                  # SQLite DDL (idempotent)
│   └── repository.py              # Data access layer
├── prompts/                        # LLM system prompts
│   ├── analysis_prompt.txt
│   ├── ranking_prompt.txt
│   ├── brief_prompt.txt
│   └── priority_decision_prompt.txt
├── templates/                      # Jinja2 HTML email templates
│   ├── weekly_email.html           # Dark-mode weekly report
│   └── priority_email.html         # Red alert priority email
├── tests/                          # Test suite
│   ├── conftest.py                 # Shared fixtures
│   ├── test_rss_service.py
│   ├── test_research_agent.py      # (DedupService tests)
│   ├── test_openrouter_service.py
│   ├── test_memory_agent.py
│   ├── test_ranking_agent.py
│   ├── test_trend_analysis_agent.py
│   └── test_email_agent.py
├── .github/workflows/
│   ├── weekly-content-radar.yml
│   └── priority-content-radar.yml
├── .env.example
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

---

## Priority Alert System

The priority pipeline sends an **immediate** email alert when ALL five conditions are met within the previous 72 hours:

| Dimension | Threshold |
|-----------|-----------|
| Industry Impact | ≥ 7.0/10 |
| Virality Score | ≥ 7.0/10 |
| Educational Value | ≥ 7.0/10 |
| Instagram Suitability | ≥ 7.0/10 |
| Visual Demo Potential | ≥ 7.0/10 |

If ANY single dimension falls below the threshold → **silent exit** (no email). This prevents noise from moderately-interesting topics.

The urgency level of the email (CRITICAL / HIGH / ELEVATED) is computed from the average of the five gate dimensions.

---

## Adding New Sources

1. Add the feed URL to `config/feeds.yaml`
2. Add a collector method to `agents/research_agent.py` following the existing pattern:

```python
def _collect_my_new_source(self, hours: int) -> list[NewsItem]:
    url = self._get_feed_url("my_new_source", "rss")
    return self._collect_rss_source(url, "my_new_source", hours) if url else []
```

3. Register it in `ResearchAgent.run()`:

```python
collectors = [
    ...
    self._collect_my_new_source,  # Add here
]
```

No other changes required.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.12 |
| LLM API | OpenRouter (OpenAI-compatible) |
| LLM Models | Gemini 2.0 Flash (analysis/ranking), Claude Sonnet (briefs) |
| Config | Pydantic BaseSettings + YAML |
| RSS Parsing | feedparser + requests |
| HTML Scraping | BeautifulSoup4 |
| Email Templates | Jinja2 |
| Email Dispatch | Gmail SMTP + STARTTLS |
| Database | SQLite (via built-in sqlite3) |
| Testing | pytest + responses |
| CI/CD | GitHub Actions |

---

## License

MIT License — see [LICENSE](LICENSE).

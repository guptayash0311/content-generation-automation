-- ============================================================
-- AI Content Intelligence Platform — Database Schema
-- SQLite 3.x compatible
-- ============================================================
-- Run via Repository._initialise_schema() on first connection.
-- Subsequent runs are safe — all statements use IF NOT EXISTS.
-- ============================================================

-- ============================================================
-- topics: Every topic that has passed through the pipeline
-- ============================================================
CREATE TABLE IF NOT EXISTS topics (
    id              TEXT    PRIMARY KEY,
    title           TEXT    NOT NULL,
    summary         TEXT,
    primary_source  TEXT,
    primary_url     TEXT,
    published_date  TEXT,
    workflow        TEXT    CHECK(workflow IN ('weekly', 'priority')),
    weighted_score  REAL    NOT NULL DEFAULT 0.0,
    content_type    TEXT,
    email_sent      INTEGER NOT NULL DEFAULT 0,
    brief_generated INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- ============================================================
-- topic_scores: All individual dimension scores per topic
-- Stored separately to keep the topics table lean.
-- ============================================================
CREATE TABLE IF NOT EXISTS topic_scores (
    topic_id              TEXT NOT NULL,
    virality_score        REAL DEFAULT 0.0,
    novelty_score         REAL DEFAULT 0.0,
    engineering_impact    REAL DEFAULT 0.0,
    business_impact       REAL DEFAULT 0.0,
    educational_value     REAL DEFAULT 0.0,
    visual_demo_potential REAL DEFAULT 0.0,
    instagram_suitability REAL DEFAULT 0.0,
    community_interest    REAL DEFAULT 0.0,
    industry_impact       REAL DEFAULT 0.0,
    PRIMARY KEY (topic_id),
    FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE
);

-- ============================================================
-- email_log: Audit trail for every email dispatched
-- ============================================================
CREATE TABLE IF NOT EXISTS email_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow    TEXT    NOT NULL,
    sent_at     TEXT    NOT NULL DEFAULT (datetime('now')),
    topic_ids   TEXT    NOT NULL,   -- JSON array of topic IDs
    subject     TEXT,
    recipient   TEXT,
    status      TEXT    NOT NULL DEFAULT 'sent'
);

-- ============================================================
-- Indexes optimised for the most frequent query patterns
-- ============================================================
CREATE INDEX IF NOT EXISTS idx_topics_workflow    ON topics(workflow);
CREATE INDEX IF NOT EXISTS idx_topics_created_at  ON topics(created_at);
CREATE INDEX IF NOT EXISTS idx_topics_email_sent  ON topics(email_sent);
CREATE INDEX IF NOT EXISTS idx_email_log_sent_at  ON email_log(sent_at);
CREATE INDEX IF NOT EXISTS idx_email_log_workflow ON email_log(workflow);

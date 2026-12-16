CREATE TABLE IF NOT EXISTS application_queue_entries_next (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id        INTEGER NOT NULL UNIQUE REFERENCES applications(id) ON DELETE CASCADE,
    job_id                INTEGER NOT NULL UNIQUE REFERENCES jobs(id) ON DELETE CASCADE,
    ats                   TEXT NOT NULL,
    status                TEXT NOT NULL CHECK (
        status IN (
            'ready',
            'running',
            'handoff',
            'ready_for_review',
            'verification_failed',
            'not_actionable',
            'submitted',
            'skipped',
            'blocked',
            'failed'
        )
    ),
    priority_score        REAL NOT NULL DEFAULT 0,
    rank_score            REAL NOT NULL DEFAULT 0,
    fit_score             REAL,
    freshness_score       REAL,
    resume_variant_id     INTEGER REFERENCES resume_variants(id) ON DELETE SET NULL,
    resume_source         TEXT NOT NULL DEFAULT 'deterministic',
    resume_path           TEXT,
    last_autofill_run_id  INTEGER REFERENCES application_autofill_runs(id) ON DELETE SET NULL,
    handoff_reason        TEXT,
    handoff_details       TEXT NOT NULL DEFAULT '{}',
    final_status          TEXT CHECK (
        final_status IS NULL OR final_status IN ('submitted', 'skipped', 'blocked', 'failed')
    ),
    final_note            TEXT,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL,
    completed_at          TEXT
);

INSERT OR IGNORE INTO application_queue_entries_next
SELECT
    id,
    application_id,
    job_id,
    ats,
    status,
    priority_score,
    rank_score,
    fit_score,
    freshness_score,
    resume_variant_id,
    resume_source,
    resume_path,
    last_autofill_run_id,
    handoff_reason,
    handoff_details,
    final_status,
    final_note,
    created_at,
    updated_at,
    completed_at
FROM application_queue_entries;

DROP TABLE application_queue_entries;
ALTER TABLE application_queue_entries_next RENAME TO application_queue_entries;

CREATE INDEX IF NOT EXISTS idx_application_queue_status_priority
    ON application_queue_entries(status, priority_score DESC, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_application_queue_job
    ON application_queue_entries(job_id);

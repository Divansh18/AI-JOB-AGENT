CREATE TABLE IF NOT EXISTS autonomous_apply_decisions (
    id                       INTEGER PRIMARY KEY,
    job_id                   INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    application_id           INTEGER REFERENCES applications(id) ON DELETE SET NULL,
    queue_id                 INTEGER REFERENCES application_queue_entries(id) ON DELETE SET NULL,
    decision                 TEXT NOT NULL CHECK (decision IN ('apply', 'skip', 'human_review_required', 'intelligence_failed', 'deferred')),
    reasons_json             TEXT NOT NULL,
    ats                      TEXT,
    deterministic_score      REAL,
    llm_artifact_id          INTEGER REFERENCES llm_artifacts(id) ON DELETE SET NULL,
    llm_fit_verdict          TEXT,
    llm_fit_score            REAL,
    resume_variant_id        INTEGER REFERENCES resume_variants(id) ON DELETE SET NULL,
    resume_source            TEXT,
    answer_draft_ids_json    TEXT NOT NULL DEFAULT '[]',
    autofill_run_id          INTEGER REFERENCES application_autofill_runs(id) ON DELETE SET NULL,
    submission_attempt_id    INTEGER,
    policy_snapshot_json     TEXT NOT NULL,
    evidence_refs_json       TEXT NOT NULL DEFAULT '[]',
    details_json             TEXT NOT NULL DEFAULT '{}',
    created_at               TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_autonomous_apply_job_created
    ON autonomous_apply_decisions(job_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_autonomous_apply_decision_created
    ON autonomous_apply_decisions(decision, created_at DESC);

CREATE TABLE IF NOT EXISTS application_submission_attempts (
    id                       INTEGER PRIMARY KEY,
    application_id           INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
    job_id                   INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    ats                      TEXT NOT NULL,
    status                   TEXT NOT NULL CHECK (status IN ('not_attempted', 'disabled', 'submitted', 'blocked', 'failed')),
    submitted                INTEGER NOT NULL DEFAULT 0 CHECK (submitted IN (0, 1)),
    autofill_run_id          INTEGER REFERENCES application_autofill_runs(id) ON DELETE SET NULL,
    decision_id              INTEGER REFERENCES autonomous_apply_decisions(id) ON DELETE SET NULL,
    auto_submit_enabled      INTEGER NOT NULL DEFAULT 0 CHECK (auto_submit_enabled IN (0, 1)),
    confirmation             TEXT,
    failure_reason           TEXT,
    result_json              TEXT NOT NULL DEFAULT '{}',
    created_at               TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_application_submission_attempts_app_created
    ON application_submission_attempts(application_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_application_submission_attempts_status_created
    ON application_submission_attempts(status, created_at DESC);

PRAGMA foreign_keys=OFF;

CREATE TABLE IF NOT EXISTS autonomous_apply_decisions_new (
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

INSERT INTO autonomous_apply_decisions_new (
    id, job_id, application_id, queue_id, decision, reasons_json, ats,
    deterministic_score, llm_artifact_id, llm_fit_verdict, llm_fit_score,
    resume_variant_id, resume_source, answer_draft_ids_json,
    autofill_run_id, submission_attempt_id, policy_snapshot_json,
    evidence_refs_json, details_json, created_at
)
SELECT
    id, job_id, application_id, queue_id, decision, reasons_json, ats,
    deterministic_score, llm_artifact_id, llm_fit_verdict, llm_fit_score,
    resume_variant_id, resume_source, answer_draft_ids_json,
    autofill_run_id, submission_attempt_id, policy_snapshot_json,
    evidence_refs_json, details_json, created_at
FROM autonomous_apply_decisions;

DROP TABLE autonomous_apply_decisions;
ALTER TABLE autonomous_apply_decisions_new RENAME TO autonomous_apply_decisions;

CREATE INDEX IF NOT EXISTS idx_autonomous_apply_job_created
    ON autonomous_apply_decisions(job_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_autonomous_apply_decision_created
    ON autonomous_apply_decisions(decision, created_at DESC);

PRAGMA foreign_keys=ON;

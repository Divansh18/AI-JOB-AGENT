"""Data access. All SQL lives here; services never write SQL directly."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

from ..domain.application_intelligence import (
    ApplicationIntelligenceIssue,
    GroundedAnswerDraft,
    ResumeWordingArtifact,
    ResumeWordingRequest,
    ResumeWordingSuggestion,
)
from ..domain.autonomous_application import (
    ApplicationSubmissionAttempt,
    AutonomousApplyDecision,
)
from ..domain.application_queue import (
    ApplicationQueueEntry,
    ApplicationQueueStatus,
    QUEUE_FINAL_STATUSES,
    QUEUE_HIDDEN_STATUSES,
)
from ..domain.application_planner import ApplicationPlan
from ..domain.candidate import CandidateFact, VerifiedAnswer
from ..domain.master_resume import MasterResumeRecord
from ..domain.models import Job
from .db import iso, parse_dt, utcnow


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        fingerprint=row["fingerprint"],
        content_hash=row["content_hash"],
        source=row["source_name"],
        source_id=row["source_id"],
        company_id=row["company_id"],
        company_name_raw=row["company_name_raw"],
        company_normalized=row["company_normalized"],
        external_id=row["external_id"],
        title=row["title"],
        title_normalized=row["title_normalized"],
        location_raw=row["location_raw"],
        locations=json.loads(row["locations"]),
        country=row["country"],
        remote_type=row["remote_type"],
        remote_scope=row["remote_scope"],
        employment_type=row["employment_type"],
        description_text=row["description_text"],
        apply_url=row["apply_url"],
        canonical_url=row["canonical_url"],
        posted_at=parse_dt(row["posted_at"]),
        first_seen_at=parse_dt(row["first_seen_at"]),
        raw=json.loads(row["raw"]) if row["raw"] else {},
    )


def _row_to_candidate_fact(row: sqlite3.Row) -> CandidateFact:
    return CandidateFact(
        id=row["id"],
        category=row["category"],
        key=row["fact_key"],
        value=json.loads(row["value_json"]),
        source=row["source"],
        verified=bool(row["verified"]),
        confidence=row["confidence"],
        created_at=parse_dt(row["created_at"]),
        updated_at=parse_dt(row["updated_at"]),
    )


def _row_to_candidate_answer(row: sqlite3.Row) -> VerifiedAnswer:
    return VerifiedAnswer(
        id=row["id"],
        question_key=row["question_key"],
        category=row["category"],
        answer_text=row["answer_text"],
        source=row["source"],
        evidence_refs=json.loads(row["evidence_refs"]),
        verified=bool(row["verified"]),
        human_review_required=bool(row["human_review_required"]),
        created_at=parse_dt(row["created_at"]),
        updated_at=parse_dt(row["updated_at"]),
    )


def _row_to_answer_draft(row: sqlite3.Row) -> GroundedAnswerDraft:
    return GroundedAnswerDraft(
        draft_id=row["id"],
        application_id=row["application_id"],
        job_id=row["job_id"],
        question_key=row["question_key"],
        question_text=row["question_text"],
        question_classification=row["question_classification"],
        answer_text=row["answer_text"],
        evidence_refs=json.loads(row["evidence_refs"]),
        confidence=float(row["confidence"] or 0),
        review_required=bool(row["review_required"]),
        validation_status=row["validation_status"],
        validation_errors=[
            ApplicationIntelligenceIssue(
                code=item.get("code", ""),
                message=item.get("message", ""),
                evidence_refs=item.get("evidence_refs") or [],
            )
            for item in json.loads(row["validation_errors"])
        ],
        provider=row["provider"],
        model=row["model"],
        prompt_version=row["prompt_version"],
        context_fingerprint=row["context_fingerprint"],
        prompt_hash=row["prompt_hash"],
        source_truth_hash=row["source_truth_hash"],
        from_cache=bool(row["from_cache"]),
        cost_inr=float(row["cost_inr"] or 0),
        review_status=row["review_status"] if "review_status" in row.keys() else "pending_review",
        reviewer_source=row["reviewer_source"] if "reviewer_source" in row.keys() else None,
        reviewed_at=parse_dt(row["reviewed_at"]) if "reviewed_at" in row.keys() else None,
        review_note=row["review_note"] if "review_note" in row.keys() else None,
        created_at=parse_dt(row["created_at"]),
    )


def _row_to_resume_wording_artifact(row: sqlite3.Row) -> ResumeWordingArtifact:
    request_payload = json.loads(row["request_json"]) if row["request_json"] else {}
    suggestions_payload = json.loads(row["suggestions_json"]) if row["suggestions_json"] else []
    validation_payload = json.loads(row["validation_errors"]) if row["validation_errors"] else []
    errors_payload = json.loads(row["errors_json"]) if "errors_json" in row.keys() and row["errors_json"] else []
    return ResumeWordingArtifact(
        artifact_id=row["id"],
        job_id=row["job_id"],
        resume_variant_id=row["resume_variant_id"],
        status=row["validation_status"],
        purpose=row["purpose"],
        prompt_version=row["prompt_version"],
        context_fingerprint=row["context_fingerprint"],
        source_truth_hash=row["source_truth_hash"],
        provider=row["provider"],
        model=row["model"],
        prompt_hash=row["prompt_hash"],
        request=ResumeWordingRequest(
            job_id=int(request_payload.get("job_id") or row["job_id"]),
            target_role=str(request_payload.get("target_role") or ""),
            sections=list(request_payload.get("sections") or []),
            allowed_evidence_refs=list(request_payload.get("allowed_evidence_refs") or []),
            prompt_version=str(request_payload.get("prompt_version") or row["prompt_version"]),
            source_truth_hash=str(request_payload.get("source_truth_hash") or row["source_truth_hash"]),
        )
        if request_payload
        else None,
        suggestions=[
            ResumeWordingSuggestion(
                section=item.get("section", ""),
                item_key=item.get("item_key", ""),
                action=item.get("action", "rewrite"),
                original_text=item.get("original_text", ""),
                suggested_text=item.get("suggested_text", ""),
                evidence_refs=item.get("evidence_refs") or [],
                validation_status=item.get("validation_status", "invalid"),
                validation_errors=[
                    ApplicationIntelligenceIssue(
                        code=issue.get("code", ""),
                        message=issue.get("message", ""),
                        evidence_refs=issue.get("evidence_refs") or [],
                    )
                    for issue in item.get("validation_errors", [])
                ],
                review_required=bool(item.get("review_required", True)),
            )
            for item in suggestions_payload
        ],
        validation_errors=[
            ApplicationIntelligenceIssue(
                code=item.get("code", ""),
                message=item.get("message", ""),
                evidence_refs=item.get("evidence_refs") or [],
            )
            for item in validation_payload
        ],
        errors=list(errors_payload),
        allowed_evidence_refs=json.loads(row["allowed_evidence_refs"]),
        from_cache=bool(row["from_cache"]),
        cost_inr=float(row["cost_inr"] or 0),
        review_status=row["review_status"] if "review_status" in row.keys() else "pending_review",
        reviewer_source=row["reviewer_source"] if "reviewer_source" in row.keys() else None,
        reviewed_at=parse_dt(row["reviewed_at"]) if "reviewed_at" in row.keys() else None,
        review_note=row["review_note"] if "review_note" in row.keys() else None,
        promoted_application_id=(
            int(row["promoted_application_id"])
            if "promoted_application_id" in row.keys() and row["promoted_application_id"] is not None
            else None
        ),
        created_at=parse_dt(row["created_at"]),
    )


def _row_to_application_queue_entry(row: sqlite3.Row) -> ApplicationQueueEntry:
    return ApplicationQueueEntry(
        queue_id=row["id"],
        application_id=row["application_id"],
        job_id=row["job_id"],
        ats=row["ats"],
        status=row["status"],
        priority_score=float(row["priority_score"] or 0),
        rank_score=float(row["rank_score"] or 0),
        fit_score=float(row["fit_score"]) if row["fit_score"] is not None else None,
        freshness_score=float(row["freshness_score"]) if row["freshness_score"] is not None else None,
        company=row["company_name_raw"],
        role=row["title"],
        application_url=row["apply_url"],
        resume_variant_id=row["resume_variant_id"],
        resume_source=row["resume_source"],
        resume_path=row["resume_path"],
        last_autofill_run_id=row["last_autofill_run_id"],
        handoff_reason=row["handoff_reason"],
        handoff_details=json.loads(row["handoff_details"]) if row["handoff_details"] else {},
        final_status=row["final_status"],
        final_note=row["final_note"],
        created_at=parse_dt(row["created_at"]),
        updated_at=parse_dt(row["updated_at"]),
        completed_at=parse_dt(row["completed_at"]),
    )


def _row_to_autonomous_apply_decision(row: sqlite3.Row) -> AutonomousApplyDecision:
    return AutonomousApplyDecision(
        decision_id=row["id"],
        job_id=row["job_id"],
        application_id=row["application_id"],
        queue_id=row["queue_id"],
        decision=row["decision"],
        reasons=json.loads(row["reasons_json"]) if row["reasons_json"] else [],
        ats=row["ats"],
        deterministic_score=float(row["deterministic_score"]) if row["deterministic_score"] is not None else None,
        llm_artifact_id=row["llm_artifact_id"],
        llm_fit_verdict=row["llm_fit_verdict"],
        llm_fit_score=float(row["llm_fit_score"]) if row["llm_fit_score"] is not None else None,
        resume_variant_id=row["resume_variant_id"],
        resume_source=row["resume_source"],
        answer_draft_ids=json.loads(row["answer_draft_ids_json"]) if row["answer_draft_ids_json"] else [],
        autofill_run_id=row["autofill_run_id"],
        submission_attempt_id=row["submission_attempt_id"],
        policy_snapshot=json.loads(row["policy_snapshot_json"]) if row["policy_snapshot_json"] else {},
        evidence_refs=json.loads(row["evidence_refs_json"]) if row["evidence_refs_json"] else [],
        details=json.loads(row["details_json"]) if row["details_json"] else {},
        created_at=parse_dt(row["created_at"]),
    )


def _row_to_application_submission_attempt(row: sqlite3.Row) -> ApplicationSubmissionAttempt:
    return ApplicationSubmissionAttempt(
        attempt_id=row["id"],
        application_id=row["application_id"],
        job_id=row["job_id"],
        ats=row["ats"],
        status=row["status"],
        submitted=bool(row["submitted"]),
        autofill_run_id=row["autofill_run_id"],
        decision_id=row["decision_id"],
        auto_submit_enabled=bool(row["auto_submit_enabled"]),
        confirmation=row["confirmation"],
        failure_reason=row["failure_reason"],
        result=json.loads(row["result_json"]) if row["result_json"] else {},
        created_at=parse_dt(row["created_at"]),
    )


def _row_to_master_resume(row: sqlite3.Row) -> MasterResumeRecord:
    return MasterResumeRecord(
        id=row["id"],
        identity=row["identity"],
        version=int(row["version"]),
        file_path=row["file_path"],
        active=bool(row["active"]),
        page_limit=int(row["page_limit"]),
        file_hash=row["file_hash"],
        extracted_text=row["extracted_text"],
        sections=json.loads(row["sections_json"]) if row["sections_json"] else {},
        created_at=parse_dt(row["created_at"]),
        updated_at=parse_dt(row["updated_at"]),
        last_ingested_at=parse_dt(row["last_ingested_at"]),
    )


class CompanyRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def upsert(self, *, name: str, name_normalized: str, ats_type: str, ats_token: str,
               board_url: str | None = None, priority: str = "normal",
               tags: list[str] | None = None, hq_country: str | None = None,
               active: bool = True, verified_at: str | None = None,
               added_via: str = "manual", notes: str | None = None) -> int:
        now = iso(utcnow())
        self.conn.execute(
            """
            INSERT INTO companies (name, name_normalized, ats_type, ats_token, board_url,
                                   priority, tags, hq_country, active, verified_at,
                                   added_at, added_via, verification_note)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(ats_type, ats_token) DO UPDATE SET
                name=excluded.name, name_normalized=excluded.name_normalized,
                board_url=excluded.board_url, priority=excluded.priority,
                tags=excluded.tags, hq_country=excluded.hq_country,
                active=excluded.active, verified_at=excluded.verified_at,
                verification_note=excluded.verification_note
            """,
            (name, name_normalized, ats_type, ats_token, board_url, priority,
             json.dumps(tags or []), hq_country, int(active), verified_at, now,
             added_via, notes),
        )
        row = self.conn.execute(
            "SELECT id FROM companies WHERE ats_type=? AND ats_token=?", (ats_type, ats_token)
        ).fetchone()
        return row["id"]

    def active(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM companies WHERE active=1 ORDER BY priority DESC, name"
        ).fetchall()

    def all(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM companies ORDER BY name").fetchall()

    def deactivate_missing(self, keep_keys: set[tuple[str, str]]) -> int:
        rows = self.conn.execute("SELECT id, ats_type, ats_token FROM companies WHERE active=1").fetchall()
        n = 0
        for r in rows:
            if (r["ats_type"], r["ats_token"]) not in keep_keys:
                self.conn.execute("UPDATE companies SET active=0 WHERE id=?", (r["id"],))
                n += 1
        return n

    def record_fetch(self, company_id: int, ok: bool, note: str | None = None) -> None:
        now = iso(utcnow())
        if ok:
            self.conn.execute(
                "UPDATE companies SET last_fetched_at=?, last_ok_at=?, consecutive_failures=0 WHERE id=?",
                (now, now, company_id),
            )
        else:
            self.conn.execute(
                """UPDATE companies SET last_fetched_at=?,
                   consecutive_failures=consecutive_failures+1,
                   verification_note=COALESCE(?, verification_note) WHERE id=?""",
                (now, note, company_id),
            )

    def failing(self, threshold: int = 3) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM companies WHERE active=1 AND consecutive_failures>=? ORDER BY consecutive_failures DESC",
            (threshold,),
        ).fetchall()

    def priority_map(self) -> dict[int, str]:
        return {r["id"]: r["priority"] for r in self.conn.execute("SELECT id, priority FROM companies")}


class SourceRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def ensure(self, name: str, kind: str) -> int:
        self.conn.execute(
            "INSERT OR IGNORE INTO sources (name, kind) VALUES (?,?)", (name, kind)
        )
        return self.conn.execute("SELECT id FROM sources WHERE name=?", (name,)).fetchone()["id"]

    def start_run(self, source_name: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO source_runs (source_name, started_at, status) VALUES (?,?,?)",
            (source_name, iso(utcnow()), "running"),
        )
        return cur.lastrowid

    def finish_run(self, run_id: int, *, status: str, fetched: int, new_jobs: int,
                   errors: int, error_detail: str | None = None) -> None:
        self.conn.execute(
            """UPDATE source_runs SET finished_at=?, status=?, fetched=?, new_jobs=?,
               errors=?, error_detail=? WHERE id=?""",
            (iso(utcnow()), status, fetched, new_jobs, errors, error_detail, run_id),
        )

    def recent_runs(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM source_runs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()

    def health(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            """
            SELECT source_name,
                   MAX(started_at) AS last_run,
                   SUM(fetched)    AS fetched,
                   SUM(new_jobs)   AS new_jobs,
                   SUM(errors)     AS errors,
                   MAX(CASE WHEN status='ok' THEN started_at END) AS last_ok
            FROM source_runs GROUP BY source_name ORDER BY source_name
            """
        ).fetchall()


class JobRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def upsert(self, job: Job) -> tuple[int, bool]:
        """Insert or update a job. Returns (job_id, is_new).

        first_seen_at is never overwritten: it is our authoritative freshness
        signal and the basis of the time-to-apply metric.
        """
        existing = self.conn.execute(
            "SELECT id, content_hash FROM jobs WHERE fingerprint=?", (job.fingerprint,)
        ).fetchone()
        now = iso(utcnow())
        if existing:
            self.conn.execute(
                """UPDATE jobs SET last_seen_at=?, is_active=1, content_hash=?,
                   description_text=?, description_chars=?, apply_url=?, title=?,
                   title_normalized=?, location_raw=?, locations=?, country=?,
                   remote_type=?, remote_scope=?, employment_type=?
                   WHERE id=?""",
                (now, job.content_hash, job.description_text, job.description_chars,
                 job.apply_url, job.title, job.title_normalized, job.location_raw,
                 json.dumps(job.locations), job.country, job.remote_type,
                 job.remote_scope, job.employment_type, existing["id"]),
            )
            return existing["id"], False

        cur = self.conn.execute(
            """INSERT INTO jobs (fingerprint, content_hash, source_id, source_name,
                company_id, company_name_raw, company_normalized, external_id, title,
                title_normalized, location_raw, locations, country, remote_type,
                remote_scope, employment_type, description_text, description_chars,
                apply_url, canonical_url, posted_at, first_seen_at, last_seen_at, raw)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (job.fingerprint, job.content_hash, job.source_id, job.source,
             job.company_id, job.company_name_raw, job.company_normalized,
             job.external_id, job.title, job.title_normalized, job.location_raw,
             json.dumps(job.locations), job.country, job.remote_type, job.remote_scope,
             job.employment_type, job.description_text, job.description_chars,
             job.apply_url, job.canonical_url, iso(job.posted_at),
             iso(job.first_seen_at), now, json.dumps(job.raw)[:20000]),
        )
        return cur.lastrowid, True

    def close_missing(self, source_name: str, company_id: int,
                      seen_ids: set[int]) -> int:
        """Mark a company's jobs as closed when its board no longer lists them.

        Only call this after a complete, successful fetch of that company's
        board, otherwise a network blip would close live jobs.
        """
        rows = self.conn.execute(
            "SELECT id FROM jobs WHERE is_active=1 AND source_name=? AND company_id=?",
            (source_name, company_id),
        ).fetchall()
        closed = [r["id"] for r in rows if r["id"] not in seen_ids]
        for job_id in closed:
            self.conn.execute("UPDATE jobs SET is_active=0 WHERE id=?", (job_id,))
        return len(closed)

    def get(self, job_id: int) -> Job | None:
        row = self.conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None

    def row(self, job_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    def all_active(self, exclude_duplicates: bool = True) -> list[Job]:
        sql = "SELECT * FROM jobs WHERE is_active=1"
        if exclude_duplicates:
            sql += " AND id NOT IN (SELECT duplicate_job_id FROM job_duplicates)"
        return [_row_to_job(r) for r in self.conn.execute(sql).fetchall()]

    def by_status(self, status: str) -> list[Job]:
        return [_row_to_job(r) for r in self.conn.execute(
            "SELECT * FROM jobs WHERE status=?", (status,)).fetchall()]

    def set_status(self, job_id: int, status: str) -> None:
        self.conn.execute("UPDATE jobs SET status=? WHERE id=?", (status, job_id))

    def count(self, where: str = "1=1", params: Iterable[Any] = ()) -> int:
        return self.conn.execute(f"SELECT COUNT(*) c FROM jobs WHERE {where}", tuple(params)).fetchone()["c"]

    def add_duplicate(self, canonical_id: int, duplicate_id: int, method: str, similarity: float) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO job_duplicates
               (duplicate_job_id, canonical_job_id, method, similarity, created_at)
               VALUES (?,?,?,?,?)""",
            (duplicate_id, canonical_id, method, similarity, iso(utcnow())),
        )

    def id_by_fingerprint(self, fingerprint: str) -> int | None:
        row = self.conn.execute("SELECT id FROM jobs WHERE fingerprint=?", (fingerprint,)).fetchone()
        return row["id"] if row else None

    def duplicate_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) c FROM job_duplicates").fetchone()["c"]


class FilterRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(self, job_id: int, result, filters_version: int) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO filter_results
               (job_id, passed, rules_failed, signals, notes, filters_version, evaluated_at)
               VALUES (?,?,?,?,?,?,?)""",
            (job_id, int(result.passed), json.dumps(result.rules_failed),
             json.dumps(result.signals), json.dumps(result.notes),
             filters_version, iso(utcnow())),
        )

    def get(self, job_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM filter_results WHERE job_id=?", (job_id,)).fetchone()

    def passed_job_ids(self) -> list[int]:
        return [r["job_id"] for r in self.conn.execute(
            "SELECT job_id FROM filter_results WHERE passed=1").fetchall()]

    def rule_histogram(self) -> dict[str, int]:
        hist: dict[str, int] = {}
        for r in self.conn.execute("SELECT rules_failed FROM filter_results WHERE passed=0"):
            for rule in json.loads(r["rules_failed"]):
                hist[rule] = hist.get(rule, 0) + 1
        return dict(sorted(hist.items(), key=lambda kv: -kv[1]))

    def sample_rejected(self, limit: int = 5) -> list[sqlite3.Row]:
        return self.conn.execute(
            """SELECT j.id, j.title, j.company_name_raw, j.location_raw, f.rules_failed
               FROM filter_results f JOIN jobs j ON j.id=f.job_id
               WHERE f.passed=0 ORDER BY RANDOM() LIMIT ?""", (limit,)
        ).fetchall()

    def clear(self) -> None:
        self.conn.execute("DELETE FROM filter_results")


class ScoreRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save_rank(self, job_id: int, ranked, rank_version: int) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO job_scores
               (job_id, stage, score, components, rank_version, flags, explanation,
                matched, created_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (job_id, "rank", ranked.score, json.dumps(ranked.components.as_dict()),
             rank_version, json.dumps(ranked.flags), json.dumps(ranked.explanation),
             json.dumps({"strong": ranked.matched_skills_strong,
                         "familiar": ranked.matched_skills_familiar}),
             iso(utcnow())),
        )

    def top(self, limit: int, *, min_score: float = 0.0, since: str | None = None,
            posted_since: str | None = None, exclude_applied: bool = True,
            stage: str = "rank") -> list[sqlite3.Row]:
        sql = """
            SELECT j.*, s.score, s.components, s.flags, s.explanation, s.matched,
                   f.signals, c.priority AS company_priority
            FROM job_scores s
            JOIN jobs j ON j.id = s.job_id
            LEFT JOIN filter_results f ON f.job_id = j.id
            LEFT JOIN companies c ON c.id = j.company_id
            WHERE s.stage=? AND s.score >= ?
              AND j.id NOT IN (SELECT duplicate_job_id FROM job_duplicates)
              AND j.status NOT IN ('dismissed')
        """
        params: list[Any] = [stage, min_score]
        if exclude_applied:
            sql += " AND j.id NOT IN (SELECT job_id FROM applications WHERE status != 'to_apply')"
        if since:
            sql += " AND j.first_seen_at >= ?"
            params.append(since)
        if posted_since:
            sql += " AND j.posted_at IS NOT NULL AND j.posted_at >= ?"
            params.append(posted_since)
        sql += " ORDER BY s.score DESC LIMIT ?"
        params.append(limit)
        return self.conn.execute(sql, tuple(params)).fetchall()

    def clear(self, stage: str = "rank") -> None:
        self.conn.execute("DELETE FROM job_scores WHERE stage=?", (stage,))

    def get(self, job_id: int, stage: str = "rank") -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM job_scores WHERE job_id=? AND stage=?", (job_id, stage)).fetchone()

    def count(self, *, stage: str = "rank") -> int:
        return self.conn.execute(
            "SELECT COUNT(*) c FROM job_scores WHERE stage=?", (stage,)
        ).fetchone()["c"]


class EmbeddingRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(self, job_id: int, model: str, vector: bytes, dim: int) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO job_embeddings (job_id, model, dim, vector, created_at)
               VALUES (?,?,?,?,?)""",
            (job_id, model, dim, vector, iso(utcnow())),
        )

    def get_many(self, job_ids: list[int]) -> dict[int, bytes]:
        if not job_ids:
            return {}
        marks = ",".join("?" * len(job_ids))
        rows = self.conn.execute(
            f"SELECT job_id, vector FROM job_embeddings WHERE job_id IN ({marks})", job_ids
        ).fetchall()
        return {r["job_id"]: r["vector"] for r in rows}

    def missing(self, job_ids: list[int]) -> list[int]:
        have = set(self.get_many(job_ids).keys())
        return [j for j in job_ids if j not in have]


class ApplicationRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def get_by_job(self, job_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM applications WHERE job_id=?", (job_id,)).fetchone()

    def get(self, app_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM applications WHERE id=?", (app_id,)).fetchone()

    def create(self, job_id: int, status: str, *, channel: str | None = None,
               notes: str | None = None, applied_at: datetime | None = None) -> int:
        now = iso(utcnow())
        cur = self.conn.execute(
            """INSERT INTO applications (job_id, status, applied_at, channel, notes,
                                         created_at, updated_at)
               VALUES (?,?,?,?,?,?,?)""",
            (job_id, status, iso(applied_at) if applied_at else now, channel, notes, now, now),
        )
        app_id = cur.lastrowid
        self.add_event(app_id, None, status, notes)
        return app_id

    def ensure_for_plan(self, job_id: int) -> int:
        existing = self.get_by_job(job_id)
        if existing is not None:
            return int(existing["id"])
        now = iso(utcnow())
        cur = self.conn.execute(
            """INSERT INTO applications (job_id, status, applied_at, channel, notes,
                                         created_at, updated_at)
               VALUES (?,?,?,?,?,?,?)""",
            (job_id, "to_apply", None, None, "application plan created", now, now),
        )
        app_id = cur.lastrowid
        self.add_event(app_id, None, "to_apply", "application plan created")
        return app_id

    def mark_existing_applied(
        self,
        app_id: int,
        *,
        channel: str | None = None,
        notes: str | None = None,
        applied_at: datetime | None = None,
    ) -> None:
        old = self.get(app_id)
        now = iso(utcnow())
        applied = iso(applied_at) if applied_at else now
        self.conn.execute(
            """UPDATE applications
                  SET status='applied', applied_at=?, channel=COALESCE(?, channel),
                      notes=COALESCE(?, notes), updated_at=?
                WHERE id=?""",
            (applied, channel, notes, now, app_id),
        )
        self.add_event(app_id, old["status"] if old else None, "applied", notes)

    def update_status(self, app_id: int, new_status: str, note: str | None = None) -> None:
        old = self.get(app_id)
        self.conn.execute(
            "UPDATE applications SET status=?, updated_at=? WHERE id=?",
            (new_status, iso(utcnow()), app_id),
        )
        self.add_event(app_id, old["status"] if old else None, new_status, note)

    def add_event(self, app_id: int, from_status: str | None, to_status: str,
                  note: str | None = None) -> None:
        self.conn.execute(
            """INSERT INTO application_events (application_id, from_status, to_status,
                                               occurred_at, note) VALUES (?,?,?,?,?)""",
            (app_id, from_status, to_status, iso(utcnow()), note),
        )

    def list(self, status: str | None = None) -> list[sqlite3.Row]:
        sql = """SELECT a.*, j.title, j.company_name_raw, j.apply_url, j.first_seen_at
                 FROM applications a JOIN jobs j ON j.id=a.job_id"""
        params: tuple = ()
        if status:
            sql += " WHERE a.status=?"
            params = (status,)
        sql += " ORDER BY a.updated_at DESC"
        return self.conn.execute(sql, params).fetchall()

    def needing_followup(self, days: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            """SELECT a.*, j.title, j.company_name_raw, j.apply_url
               FROM applications a JOIN jobs j ON j.id=a.job_id
               WHERE a.status IN ('applied','no_response')
                 AND julianday('now') - julianday(a.updated_at) >= ?
               ORDER BY a.updated_at ASC""", (days,)
        ).fetchall()

    def funnel(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT status, COUNT(*) c FROM applications GROUP BY status").fetchall()
        return {r["status"]: r["c"] for r in rows}


class ApplicationPlanRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def upsert(self, plan: ApplicationPlan) -> None:
        payload = json.dumps(plan.as_dict(), ensure_ascii=True, sort_keys=True)
        self.conn.execute(
            """
            INSERT INTO application_plans
                (application_id, job_id, state, plan_json, resume_variant_id,
                 resume_path, review_required, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(application_id) DO UPDATE SET
                job_id=excluded.job_id,
                state=excluded.state,
                plan_json=excluded.plan_json,
                resume_variant_id=excluded.resume_variant_id,
                resume_path=excluded.resume_path,
                review_required=excluded.review_required,
                updated_at=excluded.updated_at
            """,
            (
                plan.application_id,
                plan.job_id,
                plan.state,
                payload,
                plan.resume_id,
                plan.resume_path,
                int(plan.review_required),
                iso(plan.created_at),
                iso(plan.updated_at),
            ),
        )

    def get_by_application(self, application_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM application_plans WHERE application_id=?",
            (application_id,),
        ).fetchone()

    def get_by_job(self, job_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM application_plans WHERE job_id=?",
            (job_id,),
        ).fetchone()

    def list(self, *, state: str | None = None, limit: int = 50) -> list[sqlite3.Row]:
        sql = """
            SELECT ap.*, j.title, j.company_name_raw, j.apply_url,
                   a.status AS application_status
            FROM application_plans ap
            JOIN jobs j ON j.id = ap.job_id
            JOIN applications a ON a.id = ap.application_id
        """
        params: list[Any] = []
        if state:
            sql += " WHERE ap.state=?"
            params.append(state)
        sql += " ORDER BY ap.updated_at DESC, ap.id DESC LIMIT ?"
        params.append(limit)
        return self.conn.execute(sql, tuple(params)).fetchall()


class ApplicationAutofillRunRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def create(self, result: dict[str, Any]) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO application_autofill_runs
                (application_id, ats, url, status, result_json, fields_detected,
                 fields_filled, unresolved_fields, sensitive_fields, resume_attached,
                 human_intervention_required, errors, submitted, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                result["application_id"],
                result["ats"],
                result["url"],
                result["status"],
                json.dumps(result, ensure_ascii=True, sort_keys=True),
                json.dumps(result.get("fields_detected") or [], ensure_ascii=True, sort_keys=True),
                json.dumps(result.get("fields_filled") or [], ensure_ascii=True, sort_keys=True),
                json.dumps(result.get("unresolved_fields") or [], ensure_ascii=True, sort_keys=True),
                json.dumps(result.get("sensitive_fields") or [], ensure_ascii=True, sort_keys=True),
                int(result.get("resume_attached", False)),
                int(result.get("human_intervention_required", True)),
                json.dumps(result.get("errors") or [], ensure_ascii=True, sort_keys=True),
                0,
                iso(utcnow()),
            ),
        )
        return cur.lastrowid

    def list_by_application(self, application_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            """
            SELECT * FROM application_autofill_runs
            WHERE application_id=?
            ORDER BY created_at DESC, id DESC
            """,
            (application_id,),
        ).fetchall()


class ApplicationQueueRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def candidate_jobs(
        self,
        *,
        limit: int,
        min_score: float = 0.0,
    ) -> list[sqlite3.Row]:
        excluded_queue_statuses = sorted({*QUEUE_FINAL_STATUSES, ApplicationQueueStatus.VERIFICATION_FAILED.value})
        placeholders = ",".join("?" for _ in excluded_queue_statuses)
        return self.conn.execute(
            f"""
            SELECT j.id AS job_id, j.title, j.title_normalized, j.company_name_raw, j.apply_url,
                   j.location_raw, j.remote_type, j.remote_scope, j.employment_type,
                   j.description_text, j.first_seen_at, s.score, s.components, s.flags, f.signals,
                   a.id AS application_id, a.status AS application_status,
                   q.status AS queue_status
            FROM job_scores s
            JOIN jobs j ON j.id = s.job_id
            JOIN filter_results f ON f.job_id = j.id AND f.passed = 1
            LEFT JOIN applications a ON a.job_id = j.id
            LEFT JOIN application_queue_entries q ON q.job_id = j.id
            WHERE s.stage = 'rank'
              AND s.score >= ?
              AND j.id NOT IN (SELECT duplicate_job_id FROM job_duplicates)
              AND j.status NOT IN ('dismissed', 'applied')
              AND (a.id IS NULL OR a.status = 'to_apply')
              AND (q.id IS NULL OR q.status NOT IN ({placeholders}))
            ORDER BY s.score DESC, j.first_seen_at DESC, j.id ASC
            LIMIT ?
            """,
            (min_score, *excluded_queue_statuses, limit),
        ).fetchall()

    def upsert_ready(self, entry: ApplicationQueueEntry) -> ApplicationQueueEntry:
        now = iso(utcnow())
        self.conn.execute(
            """
            INSERT INTO application_queue_entries
                (application_id, job_id, ats, status, priority_score, rank_score,
                 fit_score, freshness_score, resume_variant_id, resume_source,
                 resume_path, handoff_details, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(application_id) DO UPDATE SET
                ats=excluded.ats,
                status=excluded.status,
                priority_score=excluded.priority_score,
                rank_score=excluded.rank_score,
                fit_score=excluded.fit_score,
                freshness_score=excluded.freshness_score,
                resume_variant_id=excluded.resume_variant_id,
                resume_source=excluded.resume_source,
                resume_path=excluded.resume_path,
                handoff_reason=NULL,
                handoff_details=excluded.handoff_details,
                final_status=NULL,
                final_note=NULL,
                completed_at=NULL,
                updated_at=excluded.updated_at
            """,
            (
                entry.application_id,
                entry.job_id,
                entry.ats,
                entry.status,
                entry.priority_score,
                entry.rank_score,
                entry.fit_score,
                entry.freshness_score,
                entry.resume_variant_id,
                entry.resume_source,
                entry.resume_path,
                json.dumps(entry.handoff_details, ensure_ascii=True, sort_keys=True),
                now,
                now,
            ),
        )
        return self.get_by_application(entry.application_id)

    def get_by_application(self, application_id: int) -> ApplicationQueueEntry | None:
        row = self.conn.execute(
            """
            SELECT q.*, j.title, j.company_name_raw, j.apply_url
            FROM application_queue_entries q
            JOIN jobs j ON j.id = q.job_id
            WHERE q.application_id=?
            """,
            (application_id,),
        ).fetchone()
        return _row_to_application_queue_entry(row) if row is not None else None

    def list(
        self,
        *,
        status: str | None = None,
        include_final: bool = False,
        limit: int = 50,
    ) -> list[ApplicationQueueEntry]:
        sql = """
            SELECT q.*, j.title, j.company_name_raw, j.apply_url
            FROM application_queue_entries q
            JOIN jobs j ON j.id = q.job_id
            WHERE 1=1
        """
        params: list[Any] = []
        if status:
            sql += " AND q.status=?"
            params.append(status)
        elif not include_final:
            placeholders = ",".join("?" for _ in QUEUE_HIDDEN_STATUSES)
            sql += f" AND q.status NOT IN ({placeholders})"
            params.extend(sorted(QUEUE_HIDDEN_STATUSES))
        sql += " ORDER BY q.priority_score DESC, q.updated_at DESC, q.id ASC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_application_queue_entry(row) for row in rows]

    def next_ready(self) -> ApplicationQueueEntry | None:
        row = self.conn.execute(
            """
            SELECT q.*, j.title, j.company_name_raw, j.apply_url
            FROM application_queue_entries q
            JOIN jobs j ON j.id = q.job_id
            WHERE q.status IN ('ready', 'handoff')
            ORDER BY
                CASE q.status WHEN 'handoff' THEN 0 ELSE 1 END,
                q.priority_score DESC,
                q.updated_at DESC,
                q.id ASC
            LIMIT 1
            """
        ).fetchone()
        return _row_to_application_queue_entry(row) if row is not None else None

    def mark_not_actionable(self, job_id: int, *, reason: str, details: dict[str, Any] | None = None) -> None:
        now = iso(utcnow())
        protected_statuses = sorted({*QUEUE_FINAL_STATUSES, ApplicationQueueStatus.VERIFICATION_FAILED.value})
        placeholders = ",".join("?" for _ in protected_statuses)
        self.conn.execute(
            f"""
            UPDATE application_queue_entries
            SET status=?,
                handoff_reason=?,
                handoff_details=?,
                updated_at=?
            WHERE job_id=?
              AND status NOT IN ({placeholders})
            """,
            (
                ApplicationQueueStatus.NOT_ACTIONABLE.value,
                reason,
                json.dumps(details or {}, ensure_ascii=True, sort_keys=True),
                now,
                job_id,
                *protected_statuses,
            ),
        )

    def update_status(
        self,
        application_id: int,
        *,
        status: str,
        last_autofill_run_id: int | None = None,
        handoff_reason: str | None = None,
        handoff_details: dict[str, Any] | None = None,
        final_status: str | None = None,
        final_note: str | None = None,
        completed: bool = False,
    ) -> ApplicationQueueEntry | None:
        now = iso(utcnow())
        self.conn.execute(
            """
            UPDATE application_queue_entries
            SET status=?,
                last_autofill_run_id=COALESCE(?, last_autofill_run_id),
                handoff_reason=?,
                handoff_details=?,
                final_status=?,
                final_note=COALESCE(?, final_note),
                completed_at=CASE WHEN ? THEN ? ELSE completed_at END,
                updated_at=?
            WHERE application_id=?
            """,
            (
                status,
                last_autofill_run_id,
                handoff_reason,
                json.dumps(handoff_details or {}, ensure_ascii=True, sort_keys=True),
                final_status,
                final_note,
                int(completed),
                now,
                now,
                application_id,
            ),
        )
        return self.get_by_application(application_id)


class AutonomousApplyDecisionRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def create(self, decision: AutonomousApplyDecision) -> AutonomousApplyDecision:
        now = iso(utcnow())
        cur = self.conn.execute(
            """
            INSERT INTO autonomous_apply_decisions
                (job_id, application_id, queue_id, decision, reasons_json, ats,
                 deterministic_score, llm_artifact_id, llm_fit_verdict, llm_fit_score,
                 resume_variant_id, resume_source, answer_draft_ids_json,
                 autofill_run_id, submission_attempt_id, policy_snapshot_json,
                 evidence_refs_json, details_json, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                decision.job_id,
                decision.application_id,
                decision.queue_id,
                decision.decision,
                json.dumps(decision.reasons, ensure_ascii=True, sort_keys=True),
                decision.ats,
                decision.deterministic_score,
                decision.llm_artifact_id,
                decision.llm_fit_verdict,
                decision.llm_fit_score,
                decision.resume_variant_id,
                decision.resume_source,
                json.dumps(decision.answer_draft_ids, ensure_ascii=True, sort_keys=True),
                decision.autofill_run_id,
                decision.submission_attempt_id,
                json.dumps(decision.policy_snapshot, ensure_ascii=True, sort_keys=True),
                json.dumps(decision.evidence_refs, ensure_ascii=True, sort_keys=True),
                json.dumps(decision.details, ensure_ascii=True, sort_keys=True),
                now,
            ),
        )
        return self.get(int(cur.lastrowid))

    def get(self, decision_id: int) -> AutonomousApplyDecision | None:
        row = self.conn.execute(
            "SELECT * FROM autonomous_apply_decisions WHERE id=?",
            (decision_id,),
        ).fetchone()
        return _row_to_autonomous_apply_decision(row) if row is not None else None

    def update_artifacts(
        self,
        decision_id: int,
        *,
        answer_draft_ids: list[int] | None = None,
        autofill_run_id: int | None = None,
        submission_attempt_id: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> AutonomousApplyDecision | None:
        current = self.get(decision_id)
        if current is None:
            return None
        merged_details = dict(current.details)
        if details:
            merged_details.update(details)
        self.conn.execute(
            """
            UPDATE autonomous_apply_decisions
            SET answer_draft_ids_json=?,
                autofill_run_id=COALESCE(?, autofill_run_id),
                submission_attempt_id=COALESCE(?, submission_attempt_id),
                details_json=?
            WHERE id=?
            """,
            (
                json.dumps(
                    answer_draft_ids if answer_draft_ids is not None else current.answer_draft_ids,
                    ensure_ascii=True,
                    sort_keys=True,
                ),
                autofill_run_id,
                submission_attempt_id,
                json.dumps(merged_details, ensure_ascii=True, sort_keys=True),
                decision_id,
            ),
        )
        return self.get(decision_id)

    def latest_for_job(self, job_id: int) -> AutonomousApplyDecision | None:
        row = self.conn.execute(
            """
            SELECT * FROM autonomous_apply_decisions
            WHERE job_id=?
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (job_id,),
        ).fetchone()
        return _row_to_autonomous_apply_decision(row) if row is not None else None

    def list_recent(self, *, limit: int = 50) -> list[AutonomousApplyDecision]:
        rows = self.conn.execute(
            """
            SELECT * FROM autonomous_apply_decisions
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [_row_to_autonomous_apply_decision(row) for row in rows]

    def count_decisions_since(self, *, decision: str, since: str) -> int:
        row = self.conn.execute(
            """
            SELECT COUNT(*) AS c
            FROM autonomous_apply_decisions
            WHERE decision=? AND created_at >= ?
            """,
            (decision, since),
        ).fetchone()
        return int(row["c"] or 0)


class ApplicationSubmissionAttemptRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def create(self, attempt: ApplicationSubmissionAttempt) -> ApplicationSubmissionAttempt:
        now = iso(utcnow())
        cur = self.conn.execute(
            """
            INSERT INTO application_submission_attempts
                (application_id, job_id, ats, status, submitted, autofill_run_id,
                 decision_id, auto_submit_enabled, confirmation, failure_reason,
                 result_json, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                attempt.application_id,
                attempt.job_id,
                attempt.ats,
                attempt.status,
                int(attempt.submitted),
                attempt.autofill_run_id,
                attempt.decision_id,
                int(attempt.auto_submit_enabled),
                attempt.confirmation,
                attempt.failure_reason,
                json.dumps(attempt.result, ensure_ascii=True, sort_keys=True),
                now,
            ),
        )
        return self.get(int(cur.lastrowid))

    def get(self, attempt_id: int) -> ApplicationSubmissionAttempt | None:
        row = self.conn.execute(
            "SELECT * FROM application_submission_attempts WHERE id=?",
            (attempt_id,),
        ).fetchone()
        return _row_to_application_submission_attempt(row) if row is not None else None

    def list_by_application(self, application_id: int) -> list[ApplicationSubmissionAttempt]:
        rows = self.conn.execute(
            """
            SELECT * FROM application_submission_attempts
            WHERE application_id=?
            ORDER BY created_at DESC, id DESC
            """,
            (application_id,),
        ).fetchall()
        return [_row_to_application_submission_attempt(row) for row in rows]

    def count_submitted_since(self, since: str) -> int:
        row = self.conn.execute(
            """
            SELECT COUNT(*) AS c
            FROM application_submission_attempts
            WHERE submitted=1 AND status='submitted' AND created_at >= ?
            """,
            (since,),
        ).fetchone()
        return int(row["c"] or 0)

    def count_submitted_for_company_since(
        self,
        *,
        company_normalized: str,
        since: str,
    ) -> int:
        row = self.conn.execute(
            """
            SELECT COUNT(*) AS c
            FROM application_submission_attempts asa
            JOIN jobs j ON j.id = asa.job_id
            WHERE asa.submitted=1
              AND asa.status='submitted'
              AND asa.created_at >= ?
              AND j.company_normalized=?
            """,
            (since, company_normalized),
        ).fetchone()
        return int(row["c"] or 0)


class CandidateFactRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(self, fact: CandidateFact) -> CandidateFact:
        now = iso(utcnow())
        self.conn.execute(
            """
            INSERT INTO candidate_facts
                (category, fact_key, value_json, source, verified, confidence, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(category, fact_key) DO UPDATE SET
                value_json=excluded.value_json,
                source=excluded.source,
                verified=excluded.verified,
                confidence=excluded.confidence,
                updated_at=excluded.updated_at
            """,
            (
                fact.category,
                fact.key,
                json.dumps(fact.value, ensure_ascii=True, sort_keys=True),
                fact.source,
                int(fact.verified),
                fact.confidence,
                now,
                now,
            ),
        )
        row = self.conn.execute(
            "SELECT * FROM candidate_facts WHERE category=? AND fact_key=?",
            (fact.category, fact.key),
        ).fetchone()
        return _row_to_candidate_fact(row)

    def get(self, category: str, key: str) -> CandidateFact | None:
        row = self.conn.execute(
            "SELECT * FROM candidate_facts WHERE category=? AND fact_key=?",
            (category, key),
        ).fetchone()
        return _row_to_candidate_fact(row) if row else None

    def list(self, *, category: str | None = None, verified: bool | None = None) -> list[CandidateFact]:
        sql = "SELECT * FROM candidate_facts WHERE 1=1"
        params: list[Any] = []
        if category:
            sql += " AND category=?"
            params.append(category)
        if verified is not None:
            sql += " AND verified=?"
            params.append(int(verified))
        sql += " ORDER BY category, fact_key"
        return [_row_to_candidate_fact(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def delete_missing_from_source(self, source: str, keep_selectors: set[tuple[str, str]]) -> int:
        rows = self.conn.execute(
            "SELECT category, fact_key FROM candidate_facts WHERE source=?",
            (source,),
        ).fetchall()
        deleted = 0
        for row in rows:
            selector = (row["category"], row["fact_key"])
            if selector in keep_selectors:
                continue
            self.conn.execute(
                "DELETE FROM candidate_facts WHERE category=? AND fact_key=?",
                selector,
            )
            deleted += 1
        return deleted


class CandidateAnswerRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(self, answer: VerifiedAnswer) -> VerifiedAnswer:
        now = iso(utcnow())
        self.conn.execute(
            """
            INSERT INTO candidate_answers
                (question_key, category, answer_text, source, evidence_refs, verified,
                 human_review_required, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(question_key, category) DO UPDATE SET
                answer_text=excluded.answer_text,
                source=excluded.source,
                evidence_refs=excluded.evidence_refs,
                verified=excluded.verified,
                human_review_required=excluded.human_review_required,
                updated_at=excluded.updated_at
            """,
            (
                answer.question_key,
                answer.category,
                answer.answer_text,
                answer.source,
                json.dumps(answer.evidence_refs, ensure_ascii=True, sort_keys=True),
                int(answer.verified),
                int(answer.human_review_required),
                now,
                now,
            ),
        )
        row = self.conn.execute(
            "SELECT * FROM candidate_answers WHERE question_key=? AND category=?",
            (answer.question_key, answer.category),
        ).fetchone()
        return _row_to_candidate_answer(row)

    def list(self, *, question_key: str | None = None, verified: bool | None = None) -> list[VerifiedAnswer]:
        sql = "SELECT * FROM candidate_answers WHERE 1=1"
        params: list[Any] = []
        if question_key:
            sql += " AND question_key=?"
            params.append(question_key)
        if verified is not None:
            sql += " AND verified=?"
            params.append(int(verified))
        sql += " ORDER BY question_key, category"
        return [_row_to_candidate_answer(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]


class MasterResumeRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def register(
        self,
        *,
        identity: str,
        version: int,
        file_path: str,
        active: bool,
        page_limit: int,
        file_hash: str,
    ) -> MasterResumeRecord:
        now = iso(utcnow())
        if active:
            self.conn.execute("UPDATE master_resumes SET active=0, updated_at=? WHERE active=1", (now,))
        self.conn.execute(
            """
            INSERT INTO master_resumes
                (identity, version, file_path, active, page_limit, file_hash,
                 sections_json, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(identity, version) DO UPDATE SET
                file_path=excluded.file_path,
                active=excluded.active,
                page_limit=excluded.page_limit,
                file_hash=excluded.file_hash,
                updated_at=excluded.updated_at
            """,
            (
                identity,
                version,
                file_path,
                int(active),
                page_limit,
                file_hash,
                "{}",
                now,
                now,
            ),
        )
        row = self.conn.execute(
            "SELECT * FROM master_resumes WHERE identity=? AND version=?",
            (identity, version),
        ).fetchone()
        return _row_to_master_resume(row)

    def record_ingestion(
        self,
        *,
        identity: str,
        version: int,
        file_hash: str,
        extracted_text: str,
        sections: dict[str, Any],
    ) -> MasterResumeRecord:
        now = iso(utcnow())
        self.conn.execute(
            """
            UPDATE master_resumes
               SET file_hash=?,
                   extracted_text=?,
                   sections_json=?,
                   updated_at=?,
                   last_ingested_at=?
             WHERE identity=? AND version=?
            """,
            (
                file_hash,
                extracted_text,
                json.dumps(sections, ensure_ascii=True, sort_keys=True),
                now,
                now,
                identity,
                version,
            ),
        )
        row = self.conn.execute(
            "SELECT * FROM master_resumes WHERE identity=? AND version=?",
            (identity, version),
        ).fetchone()
        return _row_to_master_resume(row)

    def get(self, *, identity: str, version: int) -> MasterResumeRecord | None:
        row = self.conn.execute(
            "SELECT * FROM master_resumes WHERE identity=? AND version=?",
            (identity, version),
        ).fetchone()
        return _row_to_master_resume(row) if row else None

    def get_active(self) -> MasterResumeRecord | None:
        row = self.conn.execute(
            "SELECT * FROM master_resumes WHERE active=1 ORDER BY updated_at DESC, id DESC LIMIT 1"
        ).fetchone()
        return _row_to_master_resume(row) if row else None

    def list(self) -> list[MasterResumeRecord]:
        rows = self.conn.execute(
            "SELECT * FROM master_resumes ORDER BY active DESC, updated_at DESC, id DESC"
        ).fetchall()
        return [_row_to_master_resume(row) for row in rows]


class ResumeVariantRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def create(
        self,
        *,
        job_id: int,
        fit_score: float,
        source_truth_version: int,
        source_truth_hash: str,
        master_resume_identity: str,
        master_resume_version: str,
        template_identity: str,
        page_limit: int,
        tailoring_decision: str,
        tailoring_reasons: list[str],
        tailoring_evidence_refs: list[str],
        content: dict[str, Any],
        validation_status: str,
        validation_errors: list[dict[str, Any]],
        page_validation_status: str = "not_rendered",
        output_pdf_path: str | None = None,
        page_count: int | None = None,
        output_evidence_refs: list[str] | None = None,
        render_fingerprint: str | None = None,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO resume_variants
                (job_id, created_at, fit_score, source_truth_version, source_truth_hash,
                 master_resume_identity, master_resume_version, template_identity, page_limit,
                 tailoring_decision, tailoring_reasons, tailoring_evidence_refs,
                 content_json, validation_status, validation_errors, page_validation_status,
                 output_pdf_path, page_count, output_evidence_refs, render_fingerprint)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                job_id,
                iso(utcnow()),
                fit_score,
                source_truth_version,
                source_truth_hash,
                master_resume_identity,
                master_resume_version,
                template_identity,
                page_limit,
                tailoring_decision,
                json.dumps(tailoring_reasons, ensure_ascii=True, sort_keys=True),
                json.dumps(tailoring_evidence_refs, ensure_ascii=True, sort_keys=True),
                json.dumps(content, ensure_ascii=True, sort_keys=True),
                validation_status,
                json.dumps(validation_errors, ensure_ascii=True, sort_keys=True),
                page_validation_status,
                output_pdf_path,
                page_count,
                json.dumps(output_evidence_refs or [], ensure_ascii=True, sort_keys=True),
                render_fingerprint,
            ),
        )
        return cur.lastrowid

    def get(self, resume_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM resume_variants WHERE id=?",
            (resume_id,),
        ).fetchone()

    def list(self, *, job_id: int | None = None, limit: int = 20) -> list[sqlite3.Row]:
        sql = """
            SELECT rv.*, j.title, j.company_name_raw
            FROM resume_variants rv
            JOIN jobs j ON j.id = rv.job_id
        """
        params: list[Any] = []
        if job_id is not None:
            sql += " WHERE rv.job_id=?"
            params.append(job_id)
        sql += " ORDER BY rv.created_at DESC, rv.id DESC LIMIT ?"
        params.append(limit)
        return self.conn.execute(sql, tuple(params)).fetchall()

    def find_by_render_fingerprint(self, render_fingerprint: str) -> sqlite3.Row | None:
        return self.conn.execute(
            """
            SELECT rv.*, j.title, j.company_name_raw
            FROM resume_variants rv
            JOIN jobs j ON j.id = rv.job_id
            WHERE rv.render_fingerprint=?
            ORDER BY rv.created_at DESC, rv.id DESC
            LIMIT 1
            """,
            (render_fingerprint,),
        ).fetchone()

    def update_rendered_output(
        self,
        resume_id: int,
        *,
        content: dict[str, Any],
        validation_status: str,
        validation_errors: list[dict[str, Any]],
        page_validation_status: str,
        output_pdf_path: str | None,
        page_count: int | None,
        output_evidence_refs: list[str],
        render_fingerprint: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            UPDATE resume_variants
            SET content_json=?,
                validation_status=?,
                validation_errors=?,
                page_validation_status=?,
                output_pdf_path=?,
                page_count=?,
                output_evidence_refs=?,
                render_fingerprint=COALESCE(?, render_fingerprint)
            WHERE id=?
            """,
            (
                json.dumps(content, ensure_ascii=True, sort_keys=True),
                validation_status,
                json.dumps(validation_errors, ensure_ascii=True, sort_keys=True),
                page_validation_status,
                output_pdf_path,
                page_count,
                json.dumps(output_evidence_refs, ensure_ascii=True, sort_keys=True),
                render_fingerprint,
                resume_id,
            ),
        )


class EventRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def log(self, actor: str, action: str, entity_type: str | None = None,
            entity_id: str | int | None = None, payload: dict | None = None) -> None:
        self.conn.execute(
            "INSERT INTO events (ts, actor, action, entity_type, entity_id, payload) VALUES (?,?,?,?,?,?)",
            (iso(utcnow()), actor, action, entity_type,
             str(entity_id) if entity_id is not None else None, json.dumps(payload or {})),
        )

    def tail(self, n: int = 50) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (n,)).fetchall()


class DigestRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(self, digest_date: str, path: str, counts: dict) -> None:
        self.conn.execute(
            """INSERT INTO digests (digest_date, path, counts, created_at) VALUES (?,?,?,?)
               ON CONFLICT(digest_date) DO UPDATE SET path=excluded.path,
               counts=excluded.counts, created_at=excluded.created_at""",
            (digest_date, path, json.dumps(counts), iso(utcnow())),
        )


class LlmArtifactRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(
        self,
        *,
        job_id: int,
        purpose: str,
        prompt_version: str,
        provider: str,
        model: str,
        context_fingerprint: str,
        prompt_hash: str,
        source_truth_hash: str,
        status: str,
        input_json: dict[str, Any],
        output_json: dict[str, Any] | None = None,
        validation_errors: list[dict[str, Any]] | None = None,
        evidence_refs: list[str] | None = None,
        from_cache: bool = False,
        cost_inr: float = 0.0,
    ) -> int:
        now = iso(utcnow())
        self.conn.execute(
            """
            INSERT INTO llm_artifacts
                (job_id, purpose, prompt_version, provider, model, context_fingerprint,
                 prompt_hash, source_truth_hash, status, input_json, output_json,
                 validation_errors, evidence_refs, from_cache, cost_inr, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(job_id, purpose, prompt_version, provider, model, context_fingerprint)
            DO UPDATE SET
                prompt_hash=excluded.prompt_hash,
                source_truth_hash=excluded.source_truth_hash,
                status=excluded.status,
                input_json=excluded.input_json,
                output_json=excluded.output_json,
                validation_errors=excluded.validation_errors,
                evidence_refs=excluded.evidence_refs,
                from_cache=excluded.from_cache,
                cost_inr=excluded.cost_inr,
                updated_at=excluded.updated_at
            """,
            (
                job_id,
                purpose,
                prompt_version,
                provider,
                model,
                context_fingerprint,
                prompt_hash,
                source_truth_hash,
                status,
                json.dumps(input_json, ensure_ascii=True, sort_keys=True),
                json.dumps(output_json or {}, ensure_ascii=True, sort_keys=True),
                json.dumps(validation_errors or [], ensure_ascii=True, sort_keys=True),
                json.dumps(evidence_refs or [], ensure_ascii=True, sort_keys=True),
                int(from_cache),
                cost_inr,
                now,
                now,
            ),
        )
        row = self.conn.execute(
            """
            SELECT id FROM llm_artifacts
            WHERE job_id=? AND purpose=? AND prompt_version=? AND provider=?
              AND model=? AND context_fingerprint=?
            """,
            (job_id, purpose, prompt_version, provider, model, context_fingerprint),
        ).fetchone()
        return int(row["id"])

    def get(self, artifact_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM llm_artifacts WHERE id=?",
            (artifact_id,),
        ).fetchone()

    def find_valid(
        self,
        *,
        job_id: int,
        purpose: str,
        prompt_version: str,
        provider: str,
        model: str,
        context_fingerprint: str,
    ) -> sqlite3.Row | None:
        return self.conn.execute(
            """
            SELECT * FROM llm_artifacts
            WHERE job_id=? AND purpose=? AND prompt_version=? AND provider=?
              AND model=? AND context_fingerprint=? AND status='valid'
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            """,
            (job_id, purpose, prompt_version, provider, model, context_fingerprint),
        ).fetchone()

    def list(
        self,
        *,
        job_id: int | None = None,
        purpose: str | None = None,
        limit: int = 20,
    ) -> list[sqlite3.Row]:
        sql = """
            SELECT la.*, j.title, j.company_name_raw
            FROM llm_artifacts la
            JOIN jobs j ON j.id = la.job_id
            WHERE 1=1
        """
        params: list[Any] = []
        if job_id is not None:
            sql += " AND la.job_id=?"
            params.append(job_id)
        if purpose is not None:
            sql += " AND la.purpose=?"
            params.append(purpose)
        sql += " ORDER BY la.updated_at DESC, la.id DESC LIMIT ?"
        params.append(limit)
        return self.conn.execute(sql, tuple(params)).fetchall()


class ApplicationAnswerDraftRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(self, draft: GroundedAnswerDraft) -> GroundedAnswerDraft:
        now = iso(utcnow())
        self.conn.execute(
            """
            INSERT INTO application_answer_drafts
                (application_id, job_id, question_key, question_text, question_classification,
                 answer_text, evidence_refs, confidence, review_required, validation_status,
                 validation_errors, provider, model, prompt_version, context_fingerprint,
                 prompt_hash, source_truth_hash, from_cache, cost_inr, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(application_id, question_key, prompt_version, provider, model, context_fingerprint)
            DO UPDATE SET
                job_id=excluded.job_id,
                question_text=excluded.question_text,
                question_classification=excluded.question_classification,
                answer_text=excluded.answer_text,
                evidence_refs=excluded.evidence_refs,
                confidence=excluded.confidence,
                review_required=excluded.review_required,
                validation_status=excluded.validation_status,
                validation_errors=excluded.validation_errors,
                prompt_hash=excluded.prompt_hash,
                source_truth_hash=excluded.source_truth_hash,
                from_cache=excluded.from_cache,
                cost_inr=excluded.cost_inr,
                updated_at=excluded.updated_at
            """,
            (
                draft.application_id,
                draft.job_id,
                draft.question_key,
                draft.question_text,
                draft.question_classification,
                draft.answer_text,
                json.dumps(draft.evidence_refs, ensure_ascii=True, sort_keys=True),
                draft.confidence,
                int(draft.review_required),
                draft.validation_status,
                json.dumps(
                    [issue.as_dict() for issue in draft.validation_errors],
                    ensure_ascii=True,
                    sort_keys=True,
                ),
                draft.provider or "unknown",
                draft.model or "unknown",
                draft.prompt_version or "",
                draft.context_fingerprint or "",
                draft.prompt_hash or "",
                draft.source_truth_hash,
                int(draft.from_cache),
                draft.cost_inr,
                now,
                now,
            ),
        )
        row = self.conn.execute(
            """
            SELECT * FROM application_answer_drafts
            WHERE application_id=? AND question_key=? AND prompt_version=? AND provider=?
              AND model=? AND context_fingerprint=?
            """,
            (
                draft.application_id,
                draft.question_key,
                draft.prompt_version or "",
                draft.provider or "unknown",
                draft.model or "unknown",
                draft.context_fingerprint or "",
            ),
        ).fetchone()
        return _row_to_answer_draft(row)

    def get(self, draft_id: int) -> GroundedAnswerDraft | None:
        row = self.conn.execute(
            "SELECT * FROM application_answer_drafts WHERE id=?",
            (draft_id,),
        ).fetchone()
        return _row_to_answer_draft(row) if row is not None else None

    def list_by_application(self, application_id: int) -> list[GroundedAnswerDraft]:
        rows = self.conn.execute(
            """
            SELECT * FROM application_answer_drafts
            WHERE application_id=?
            ORDER BY updated_at DESC, id DESC
            """,
            (application_id,),
        ).fetchall()
        return [_row_to_answer_draft(row) for row in rows]

    def find_by_fingerprint(
        self,
        *,
        application_id: int,
        prompt_version: str,
        provider: str,
        model: str,
        context_fingerprint: str,
    ) -> list[GroundedAnswerDraft]:
        rows = self.conn.execute(
            """
            SELECT * FROM application_answer_drafts
            WHERE application_id=? AND prompt_version=? AND provider=?
              AND model=? AND context_fingerprint=?
            ORDER BY question_key
            """,
            (application_id, prompt_version, provider, model, context_fingerprint),
        ).fetchall()
        return [_row_to_answer_draft(row) for row in rows]

    def set_review_status(
        self,
        draft_id: int,
        *,
        review_status: str,
        reviewer_source: str,
        review_note: str | None = None,
    ) -> GroundedAnswerDraft | None:
        self.conn.execute(
            """
            UPDATE application_answer_drafts
            SET review_status=?,
                reviewer_source=?,
                reviewed_at=?,
                review_note=?,
                updated_at=?
            WHERE id=?
            """,
            (
                review_status,
                reviewer_source,
                iso(utcnow()),
                review_note,
                iso(utcnow()),
                draft_id,
            ),
        )
        return self.get(draft_id)

    def list_by_review_status(
        self,
        *,
        application_id: int | None = None,
        review_status: str = "pending_review",
        limit: int = 50,
    ) -> list[GroundedAnswerDraft]:
        sql = """
            SELECT * FROM application_answer_drafts
            WHERE review_status=?
        """
        params: list[Any] = [review_status]
        if application_id is not None:
            sql += " AND application_id=?"
            params.append(application_id)
        sql += " ORDER BY updated_at DESC, id DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_answer_draft(row) for row in rows]

    def approved_for_application(self, application_id: int) -> list[GroundedAnswerDraft]:
        rows = self.conn.execute(
            """
            SELECT * FROM application_answer_drafts
            WHERE application_id=?
              AND review_status='approved'
              AND validation_status='valid'
              AND question_classification='safe_free_text'
            ORDER BY reviewed_at DESC, id DESC
            """,
            (application_id,),
        ).fetchall()
        return [_row_to_answer_draft(row) for row in rows]


class ResumeWordingArtifactRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(self, artifact: ResumeWordingArtifact) -> ResumeWordingArtifact:
        now = iso(utcnow())
        self.conn.execute(
            """
            INSERT INTO resume_wording_artifacts
                (job_id, resume_variant_id, purpose, prompt_version, provider, model,
                 context_fingerprint, prompt_hash, source_truth_hash, request_json,
                 suggestions_json, validation_status, validation_errors,
                 errors_json, allowed_evidence_refs, from_cache, cost_inr, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(job_id, purpose, prompt_version, provider, model, context_fingerprint)
            DO UPDATE SET
                resume_variant_id=excluded.resume_variant_id,
                prompt_hash=excluded.prompt_hash,
                source_truth_hash=excluded.source_truth_hash,
                request_json=excluded.request_json,
                suggestions_json=excluded.suggestions_json,
                validation_status=excluded.validation_status,
                validation_errors=excluded.validation_errors,
                errors_json=excluded.errors_json,
                allowed_evidence_refs=excluded.allowed_evidence_refs,
                from_cache=excluded.from_cache,
                cost_inr=excluded.cost_inr,
                updated_at=excluded.updated_at
            """,
            (
                artifact.job_id,
                artifact.resume_variant_id,
                artifact.purpose,
                artifact.prompt_version,
                artifact.provider or "unknown",
                artifact.model or "unknown",
                artifact.context_fingerprint,
                artifact.prompt_hash or "",
                artifact.source_truth_hash,
                json.dumps(artifact.request.as_dict() if artifact.request else {}, ensure_ascii=True, sort_keys=True),
                json.dumps(
                    [suggestion.as_dict() for suggestion in artifact.suggestions],
                    ensure_ascii=True,
                    sort_keys=True,
                ),
                artifact.status,
                json.dumps(
                    [issue.as_dict() for issue in artifact.validation_errors],
                    ensure_ascii=True,
                    sort_keys=True,
                ),
                json.dumps(artifact.errors, ensure_ascii=True, sort_keys=True),
                json.dumps(artifact.allowed_evidence_refs, ensure_ascii=True, sort_keys=True),
                int(artifact.from_cache),
                artifact.cost_inr,
                now,
                now,
            ),
        )
        row = self.conn.execute(
            """
            SELECT * FROM resume_wording_artifacts
            WHERE job_id=? AND purpose=? AND prompt_version=? AND provider=?
              AND model=? AND context_fingerprint=?
            """,
            (
                artifact.job_id,
                artifact.purpose,
                artifact.prompt_version,
                artifact.provider or "unknown",
                artifact.model or "unknown",
                artifact.context_fingerprint,
            ),
        ).fetchone()
        return _row_to_resume_wording_artifact(row)

    def get(self, artifact_id: int) -> ResumeWordingArtifact | None:
        row = self.conn.execute(
            "SELECT * FROM resume_wording_artifacts WHERE id=?",
            (artifact_id,),
        ).fetchone()
        return _row_to_resume_wording_artifact(row) if row is not None else None

    def find_by_fingerprint(
        self,
        *,
        job_id: int,
        purpose: str,
        prompt_version: str,
        provider: str,
        model: str,
        context_fingerprint: str,
    ) -> ResumeWordingArtifact | None:
        row = self.conn.execute(
            """
            SELECT * FROM resume_wording_artifacts
            WHERE job_id=? AND purpose=? AND prompt_version=? AND provider=?
              AND model=? AND context_fingerprint=?
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            """,
            (job_id, purpose, prompt_version, provider, model, context_fingerprint),
        ).fetchone()
        return _row_to_resume_wording_artifact(row) if row is not None else None

    def list_by_job(self, job_id: int, *, limit: int = 20) -> list[ResumeWordingArtifact]:
        rows = self.conn.execute(
            """
            SELECT * FROM resume_wording_artifacts
            WHERE job_id=?
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            (job_id, limit),
        ).fetchall()
        return [_row_to_resume_wording_artifact(row) for row in rows]

    def set_review_status(
        self,
        artifact_id: int,
        *,
        review_status: str,
        reviewer_source: str,
        review_note: str | None = None,
        promoted_application_id: int | None = None,
    ) -> ResumeWordingArtifact | None:
        self.conn.execute(
            """
            UPDATE resume_wording_artifacts
            SET review_status=?,
                reviewer_source=?,
                reviewed_at=?,
                review_note=?,
                promoted_application_id=?,
                updated_at=?
            WHERE id=?
            """,
            (
                review_status,
                reviewer_source,
                iso(utcnow()),
                review_note,
                promoted_application_id,
                iso(utcnow()),
                artifact_id,
            ),
        )
        return self.get(artifact_id)

    def approved_for_job(self, job_id: int) -> ResumeWordingArtifact | None:
        row = self.conn.execute(
            """
            SELECT * FROM resume_wording_artifacts
            WHERE job_id=?
              AND review_status='approved'
              AND validation_status='valid'
              AND resume_variant_id IS NOT NULL
            ORDER BY reviewed_at DESC, id DESC
            LIMIT 1
            """,
            (job_id,),
        ).fetchone()
        return _row_to_resume_wording_artifact(row) if row is not None else None

    def list_by_review_status(
        self,
        *,
        job_id: int | None = None,
        review_status: str = "pending_review",
        limit: int = 50,
    ) -> list[ResumeWordingArtifact]:
        sql = """
            SELECT * FROM resume_wording_artifacts
            WHERE review_status=?
        """
        params: list[Any] = [review_status]
        if job_id is not None:
            sql += " AND job_id=?"
            params.append(job_id)
        sql += " ORDER BY updated_at DESC, id DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_resume_wording_artifact(row) for row in rows]


class LlmCallRepo:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def log(self, **kw) -> None:
        self.conn.execute(
            """INSERT INTO llm_calls (ts, purpose, model, prompt_hash, job_id, input_tokens,
               cached_input_tokens, output_tokens, cost_usd, cost_inr, from_cache)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (iso(utcnow()), kw.get("purpose", ""), kw.get("model", ""),
             kw.get("prompt_hash", ""), kw.get("job_id"), kw.get("input_tokens", 0),
             kw.get("cached_input_tokens", 0), kw.get("output_tokens", 0),
             kw.get("cost_usd", 0.0), kw.get("cost_inr", 0.0), int(kw.get("from_cache", False))),
        )

    def spend_inr(self, since: str | None = None) -> float:
        sql = "SELECT COALESCE(SUM(cost_inr),0) s FROM llm_calls"
        params: tuple = ()
        if since:
            sql += " WHERE ts >= ?"
            params = (since,)
        return float(self.conn.execute(sql, params).fetchone()["s"])

    def count_since(self, *, purpose: str | None = None, since: str | None = None) -> int:
        sql = "SELECT COUNT(*) AS c FROM llm_calls WHERE 1=1"
        params: list[Any] = []
        if purpose:
            sql += " AND purpose=?"
            params.append(purpose)
        if since:
            sql += " AND ts >= ?"
            params.append(since)
        row = self.conn.execute(sql, tuple(params)).fetchone()
        return int(row["c"] or 0)

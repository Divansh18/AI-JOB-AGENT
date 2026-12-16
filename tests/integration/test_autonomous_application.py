from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from jobsearch.cli import main as cli_main
from jobsearch.cli.main import app
from jobsearch.config.loader import AppConfig
from jobsearch.config.schemas import (
    AutonomousApplySettings,
    CompaniesFile,
    Filters,
    LlmSettings,
    Profile,
    RankingConfig,
    Settings,
)
from jobsearch.domain.application_intelligence import (
    AnswerDraftSet,
    ApplicationIntelligenceReport,
    ApplicationQuestion,
    GroundedAnswerDraft,
    LlmJobInsight,
)
from jobsearch.domain.autonomous_application import ApplicationSubmissionAttempt
from jobsearch.domain.models import ApplicationStatus, Job
from jobsearch.domain.normalize import normalize_title
from jobsearch.persistence.db import connect, iso, migrate, utcnow
from jobsearch.persistence.repositories import (
    ApplicationAutofillRunRepo,
    ApplicationQueueRepo,
    ApplicationRepo,
    ApplicationSubmissionAttemptRepo,
    CandidateAnswerRepo,
    JobRepo,
    LlmArtifactRepo,
    LlmCallRepo,
    SourceRepo,
)
from jobsearch.services import application_submission, autonomous_application
from jobsearch.services.pipeline import StageCounts
from jobsearch.services.autofill import (
    AUTOFILL_STATUS_FILLED_FOR_REVIEW,
    AUTOFILL_STATUS_HUMAN_INTERVENTION_REQUIRED,
    AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED,
)


RUNNER = CliRunner()


def _config(
    root: Path,
    *,
    llm_enabled: bool = True,
    policy: AutonomousApplySettings | None = None,
) -> AppConfig:
    return AppConfig(
        root=root,
        settings=Settings(
            db_path="test.db",
            digest_dir="digests",
            llm=LlmSettings(enabled=llm_enabled, provider="openai", model="gpt-4.1-mini"),
            autonomous_apply=policy or AutonomousApplySettings(),
        ),
        profile=Profile(
            experience_stage="early_career",
            target_roles=["Software Engineer", "SDE I", "Backend Engineer", "Frontend Engineer"],
        ),
        filters=Filters(),
        ranking=RankingConfig(),
        companies=CompaniesFile(),
    )


def _write_config(root: Path) -> None:
    cfg = root / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "settings.yaml").write_text(
        "\n".join(
            [
                "db_path: data/test.db",
                "digest_dir: data/digests",
                "llm:",
                "  enabled: false",
                "autonomous_apply:",
                "  daily_application_cap: 3",
                "  auto_submit_enabled: false",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (cfg / "profile.yaml").write_text("experience_stage: early_career\n", encoding="utf-8")
    (cfg / "filters.yaml").write_text("version: 2\n", encoding="utf-8")
    (cfg / "ranking.yaml").write_text("version: 2\n", encoding="utf-8")
    (cfg / "companies.yaml").write_text("version: 1\ncompanies: []\n", encoding="utf-8")


def _seed_ranked_job(
    conn,
    *,
    title: str = "SDE I",
    company: str = "Acme Labs",
    apply_url: str = "https://jobs.lever.co/acme/sde-i",
    score: float = 82.0,
    passed: bool = True,
    description_text: str = "Required: 0-2 years of backend software engineering experience with Python APIs.",
    country: str = "IN",
    location_raw: str = "Bangalore, India",
    employment_type: str = "full_time",
) -> int:
    source_id = SourceRepo(conn).ensure("manual", "manual")
    now = datetime(2026, 9, 5, 0, 0, tzinfo=timezone.utc)
    job = Job(
        fingerprint=f"auto-{company}-{title}-{apply_url}",
        content_hash=f"hash-{company}-{title}-{score}",
        source="manual",
        source_id=source_id,
        title=title,
        title_normalized=normalize_title(title),
        company_name_raw=company,
        company_normalized=normalize_title(company),
        location_raw=location_raw,
        locations=[location_raw],
        country=country,
        remote_type="onsite",
        remote_scope="unknown",
        employment_type=employment_type,
        description_text=description_text,
        apply_url=apply_url,
        canonical_url=apply_url,
        posted_at=now,
        first_seen_at=now,
    )
    job_id = JobRepo(conn).upsert(job)[0]
    conn.execute(
        """
        INSERT OR REPLACE INTO filter_results
            (job_id, passed, rules_failed, signals, notes, filters_version, evaluated_at)
        VALUES (?,?,?,?,?,?,?)
        """,
        (
            job_id,
            int(passed),
            json.dumps([] if passed else ["location"]),
            json.dumps({"location": {"status": "eligible" if passed else "ineligible"}}),
            json.dumps([]),
            2,
            iso(utcnow()),
        ),
    )
    conn.execute(
        """
        INSERT OR REPLACE INTO job_scores
            (job_id, stage, score, components, rank_version, flags, explanation, matched, created_at)
        VALUES (?,?,?,?,?,?,?,?,?)
        """,
        (
            job_id,
            "rank",
            score,
            json.dumps({"fit": score - 10, "freshness": 8.0, "skills": 8.0}),
            1,
            json.dumps([]),
            json.dumps(["ranked for test"]),
            json.dumps({"strong": ["python"], "familiar": []}),
            iso(utcnow()),
        ),
    )
    return job_id


def _fake_plan_factory(
    root: Path,
    *,
    blockers_by_job: dict[int, list[str]] | None = None,
    sensitive_by_job: dict[int, list[dict[str, Any]]] | None = None,
    unanswered_by_job: dict[int, list[dict[str, Any]]] | None = None,
):
    blockers_by_job = blockers_by_job or {}
    sensitive_by_job = sensitive_by_job or {}
    unanswered_by_job = unanswered_by_job or {}

    def fake_plan(conn, config, job_id: int) -> dict[str, Any]:
        application_id = ApplicationRepo(conn).ensure_for_plan(job_id)
        job = JobRepo(conn).row(job_id)
        resume_path = root / "resumes" / f"resume-{job_id}.pdf"
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        resume_path.write_bytes(b"%PDF-1.4\n%stub\n")
        return {
            "application_id": application_id,
            "job_id": job_id,
            "company": job["company_name_raw"],
            "role": job["title"],
            "application_url": job["apply_url"],
            "resume_id": None,
            "resume_path": str(resume_path.relative_to(root)),
            "resume_decision": "tailor",
            "resume_page_count": 1,
            "resume_page_validation_status": "valid",
            "candidate_fields": [
                {"key": "full_name", "value": "Asha Example", "autofill_safe": True},
                {"key": "first_name", "value": "Asha", "autofill_safe": True},
                {"key": "last_name", "value": "Example", "autofill_safe": True},
                {"key": "email", "value": "asha@example.com", "autofill_safe": True},
                {"key": "phone", "value": "+91 99999 88888", "autofill_safe": True},
                {"key": "linkedin_url", "value": "https://linkedin.com/in/asha", "autofill_safe": True},
                {"key": "github_url", "value": "https://github.com/asha", "autofill_safe": True},
                {"key": "current_location", "value": "New Delhi, India", "autofill_safe": True},
            ],
            "known_answers": [],
            "unanswered_fields": unanswered_by_job.get(job_id, []),
            "sensitive_fields": sensitive_by_job.get(job_id, []),
            "blockers": blockers_by_job.get(job_id, []),
            "review_required": bool(sensitive_by_job.get(job_id) or unanswered_by_job.get(job_id)),
            "state": "blocked" if blockers_by_job.get(job_id) else "ready_for_review",
            "selected_resume_source": "deterministic",
        }

    return fake_plan


def _report(job_id: int, *, verdict: str = "worth_applying", status: str = "valid", errors=None):
    insight = LlmJobInsight(
        job_id=job_id,
        role_summary="Early-career backend product engineering role.",
        must_have_requirements=[],
        preferred_requirements=[],
        role_priorities=["backend APIs"],
        grounded_fit_assessment="Candidate evidence supports the backend API focus.",
        fit_verdict=verdict,
        candidate_match_evidence_refs=["fact:1"],
        gaps=[] if verdict != "poor_fit" else ["No matching required skill evidence."],
    )
    return ApplicationIntelligenceReport(
        job_id=job_id,
        status=status,
        purpose="job_intelligence",
        prompt_version="test",
        context_fingerprint=f"ctx-{job_id}-{verdict}-{status}",
        source_truth_hash="truth",
        provider="openai",
        model="gpt-4.1-mini",
        artifact_id=None,
        insight=insight if status == "valid" else None,
        errors=errors or [],
        allowed_evidence_refs=["fact:1"],
        deterministic_fit_score=80,
        deterministic_resume_decision="tailor",
        from_cache=False,
        cost_inr=0.01,
    )


def _persist_autofill(conn, *, application_id: int, status: str, human: bool = False, resume: bool = True) -> dict:
    result = {
        "application_id": application_id,
        "ats": "lever",
        "url": "https://jobs.lever.co/acme/sde-i",
        "status": status,
        "fields_detected": [{"key": "email"}],
        "fields_filled": ["email"],
        "resume_attached": resume,
        "unresolved_fields": [],
        "sensitive_fields": [],
        "errors": ["captcha_or_bot_check_detected"] if human else [],
        "blockers": [],
        "human_intervention_required": human,
        "submitted": False,
    }
    result["autofill_run_id"] = ApplicationAutofillRunRepo(conn).create(result)
    return result


def _exhaust_job_intelligence_cap(conn, count: int = 1) -> None:
    for index in range(count):
        LlmCallRepo(conn).log(
            purpose="job_intelligence",
            model="gpt-4.1-mini",
            prompt_hash=f"cap-{index}",
            job_id=None,
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.0001,
            cost_inr=0.01,
            from_cache=False,
        )


def _patch_safe_runtime(monkeypatch, tmp_path: Path, *, verdict: str = "worth_applying") -> None:
    monkeypatch.setattr(autonomous_application.pipeline, "run_all", lambda *a, **k: StageCounts(passed_filters=1, ranked=1))
    monkeypatch.setattr(
        autonomous_application.application_planner,
        "plan_application",
        _fake_plan_factory(tmp_path),
    )
    monkeypatch.setattr(
        autonomous_application.application_queue.application_planner,
        "plan_application",
        _fake_plan_factory(tmp_path),
    )
    monkeypatch.setattr(
        autonomous_application,
        "_analyze_job_intelligence",
        lambda conn, config, job_id: _report(job_id, verdict=verdict),
    )
    monkeypatch.setattr(
        autonomous_application,
        "_draft_application_answers",
        lambda conn, config, app_id: AnswerDraftSet(
            application_id=app_id,
            job_id=0,
            status="skipped",
            purpose="answer_drafting",
            prompt_version="test",
            context_fingerprint="",
            source_truth_hash="",
            drafts=[],
            questions=[],
            blocked_questions=[],
        ),
    )


def test_strong_early_career_job_gets_apply_decision_without_real_submission(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Hevo Data", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path),
        skip_discover=True,
        dry_run=True,
        limit=1,
    )

    assert payload["applications"][0]["decision"]["decision"] == "apply"
    assert payload["applications"][0]["status"] == "ready_for_autofill"
    assert payload["human_handoff"] == 0
    assert payload["ready_for_autofill"] == 1
    assert payload["ready_for_submission"] == 0
    assert payload["auto_submit_enabled"] is False


def test_bad_llm_skill_fit_skips_promising_job(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="Backend Engineer", company="Mismatch Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="poor_fit")

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True)

    assert payload["applications"][0]["decision"]["decision"] == "skip"
    assert "llm_fit_not_allowed:poor_fit" in payload["applications"][0]["decision"]["reasons"]


def test_excessive_yoe_senior_and_non_engineering_roles_skip_before_llm(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        title="Senior Backend Engineer",
        company="Senior Co",
        apply_url="https://jobs.lever.co/senior/backend",
        score=95,
    )
    _seed_ranked_job(
        conn,
        title="Backend Engineer",
        company="High YOE Co",
        apply_url="https://jobs.lever.co/high/backend",
        score=94,
        description_text="Required: 4+ years of backend software engineering experience.",
    )
    _seed_ranked_job(
        conn,
        title="Customer Onboarding Specialist",
        company="Ops Co",
        apply_url="https://jobs.lever.co/ops/onboarding",
        score=93,
    )
    calls: list[int] = []
    monkeypatch.setattr(autonomous_application, "_analyze_job_intelligence", lambda *args: calls.append(args[-1]))
    monkeypatch.setattr(autonomous_application.application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True, limit=3)
    reasons = " ".join(item["reason"] for item in payload["deterministic_skipped"])

    assert "seniority_ineligible" in reasons
    assert "experience_ineligible" in reasons
    assert "non_target_role" in reasons
    assert payload["applications"] == []
    assert calls == []


def test_wrong_geography_from_llm_gate_skips_and_cannot_be_overridden(conn, tmp_path, monkeypatch):
    job_id = _seed_ranked_job(conn, title="Backend Engineer", company="Foreign Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path)
    monkeypatch.setattr(
        autonomous_application,
        "_analyze_job_intelligence",
        lambda conn, config, jid: _report(
            jid,
            status="blocked",
            errors=["location_ineligible: foreign-only role"],
        ),
    )

    prepared = autonomous_application.application_queue.prepare_queue(conn, _config(tmp_path), limit=1)
    entry = prepared["applications"][0]
    decision = autonomous_application.decide_application(conn, _config(tmp_path), entry)

    assert entry["job_id"] == job_id
    assert decision.decision == "skip"
    assert decision.reasons == ["location_ineligible"]


def test_good_deterministic_score_but_bad_llm_fit_skips(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="Frontend Engineer", company="Good Score Bad Fit", score=95)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="stretch")

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True)

    assert payload["applications"][0]["decision"]["decision"] == "skip"
    assert "llm_fit_not_allowed:stretch" in payload["applications"][0]["decision"]["reasons"]


def test_llm_intelligence_failure_is_not_human_handoff(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="LLM Failure Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")
    monkeypatch.setattr(
        autonomous_application,
        "_analyze_job_intelligence",
        lambda conn, config, job_id: _report(
            job_id,
            status="failed",
            errors=["LLMParseError attempt 1/2: unbalanced JSON", "LLMParseError attempt 2/2: unbalanced JSON"],
        ),
    )

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True, limit=1)

    assert payload["applications"][0]["decision"]["decision"] == "intelligence_failed"
    assert payload["applications"][0]["status"] == "intelligence_failed"
    assert payload["human_handoff"] == 0
    assert payload["intelligence_failed"] == 1


def test_captcha_creates_human_handoff(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Captcha Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    def fake_process(conn, config, application_id, **kwargs):
        return {
            "application": {"application_id": application_id, "status": "handoff"},
            "autofill": _persist_autofill(
                conn,
                application_id=application_id,
                status=AUTOFILL_STATUS_HUMAN_INTERVENTION_REQUIRED,
                human=True,
            ),
            "handoff_required": True,
            "handoff_reason": "CAPTCHA or bot-check requires manual action",
        }

    monkeypatch.setattr(autonomous_application.application_queue, "process_application", fake_process)
    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, limit=1)

    assert payload["human_handoff"] == 1
    assert payload["applications"][0]["status"] == "human_review_required"
    assert payload["applications"][0]["state_reason"] == "CAPTCHA or bot-check requires manual action"


def test_missing_sensitive_answer_creates_handoff_before_autofill(conn, tmp_path, monkeypatch):
    job_id = _seed_ranked_job(conn, title="SDE I", company="Sensitive Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")
    plan = _fake_plan_factory(
        tmp_path,
        sensitive_by_job={
            job_id: [
                {
                    "question_key": "work_authorization",
                    "label": "Work authorization",
                    "required": True,
                    "status": "unresolved_review_required",
                    "reason": "sensitive application question cannot be inferred",
                }
            ]
        },
    )
    monkeypatch.setattr(autonomous_application.application_planner, "plan_application", plan)
    monkeypatch.setattr(autonomous_application.application_queue.application_planner, "plan_application", plan)
    calls: list[int] = []
    monkeypatch.setattr(autonomous_application.application_queue, "process_application", lambda *a, **k: calls.append(1))

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, limit=1)

    assert payload["human_handoff"] == 1
    assert "sensitive_field_requires_review:work_authorization" in payload["applications"][0]["decision"]["details"]["plan_blockers"]
    assert calls == []


def test_generic_planner_sensitive_categories_do_not_create_handoff_before_form_detection(conn, tmp_path, monkeypatch):
    job_id = _seed_ranked_job(conn, title="SDE I", company="Generic Sensitive Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")
    plan = _fake_plan_factory(
        tmp_path,
        sensitive_by_job={
            job_id: [
                {
                    "question_key": "work_authorization",
                    "label": "Work authorization",
                    "status": "unresolved_review_required",
                    "reason": "sensitive application question cannot be inferred",
                }
            ]
        },
    )
    monkeypatch.setattr(autonomous_application.application_planner, "plan_application", plan)
    monkeypatch.setattr(autonomous_application.application_queue.application_planner, "plan_application", plan)
    processed: list[int] = []
    monkeypatch.setattr(
        autonomous_application.application_queue,
        "process_application",
        lambda conn, config, application_id, **kwargs: {
            "application": {"application_id": application_id, "status": "ready_for_review"},
            "autofill": _persist_autofill(conn, application_id=application_id, status=AUTOFILL_STATUS_FILLED_FOR_REVIEW),
            "handoff_required": False,
        } if not processed.append(application_id) else {},
    )

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, limit=1)

    assert processed
    assert payload["human_handoff"] == 0
    assert payload["applications"][0]["status"] == "ready_for_submission"


def test_llm_answer_drafts_are_not_auto_approved_or_filled(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Answers Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    def fake_draft(conn, config, application_id):
        draft = GroundedAnswerDraft(
            application_id=application_id,
            job_id=1,
            question_key="why_are_you_interested_in_this_role",
            question_text="Why this role?",
            question_classification="safe_free_text",
            answer_text="I am interested because the role matches verified backend API work.",
            evidence_refs=["fact:1"],
            confidence=0.9,
            review_required=False,
            validation_status="valid",
            provider="openai",
            model="gpt-4.1-mini",
            prompt_version="test",
            context_fingerprint="ctx-answer",
            prompt_hash="hash",
            source_truth_hash="truth",
            draft_id=42,
        )
        return AnswerDraftSet(
            application_id=application_id,
            job_id=1,
            status="valid",
            purpose="answer_drafting",
            prompt_version="test",
            context_fingerprint="ctx-answer",
            source_truth_hash="truth",
            drafts=[draft],
            questions=[ApplicationQuestion("why_are_you_interested_in_this_role", "Why this role?", "safe_free_text")],
        )

    monkeypatch.setattr(autonomous_application, "_draft_application_answers", fake_draft)
    monkeypatch.setattr(
        autonomous_application.application_planner,
        "plan_application",
        _fake_plan_factory(
            tmp_path,
            unanswered_by_job={
                1: [],
            },
        ),
    )
    monkeypatch.setattr(
        autonomous_application.application_queue.application_planner,
        "plan_application",
        _fake_plan_factory(tmp_path),
    )
    original_plan = autonomous_application.application_planner.plan_application

    def plan_with_pending_answer(conn, config, job_id):
        plan = original_plan(conn, config, job_id)
        plan["answer_drafts"] = {
            "pending": [
                {
                    "draft_id": 42,
                    "question_key": "why_are_you_interested_in_this_role",
                    "question_classification": "safe_free_text",
                    "validation_status": "valid",
                    "autofill_safe": True,
                }
            ]
        }
        return plan

    monkeypatch.setattr(autonomous_application.application_planner, "plan_application", plan_with_pending_answer)
    monkeypatch.setattr(
        autonomous_application.application_queue,
        "process_application",
        lambda *args, **kwargs: pytest.fail("autofill must wait for explicit answer draft approval"),
    )

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, limit=1)

    assert payload["human_handoff"] == 1
    assert payload["applications"][0]["status"] == "human_review_required"
    assert payload["applications"][0]["decision"]["answer_draft_ids"] == [42]
    assert "pending_answer_review:42" in payload["applications"][0]["decision"]["details"]["plan_blockers"]


def test_unknown_employment_type_is_not_prohibited_by_default(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        title="Backend Engineer",
        company="Unknown Employment Co",
        apply_url="https://jobs.lever.co/unknown/backend",
        score=88,
        employment_type="unknown",
    )
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True, limit=1)

    assert payload["applications"][0]["decision"]["decision"] == "apply"
    assert payload["applications"][0]["status"] == "ready_for_autofill"
    assert not any("employment_type_not_allowed" in reason for reason in payload["applications"][0]["decision"]["reasons"])


def test_explicit_contract_and_freelance_are_excluded_by_employment_gate(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        title="Backend Engineer",
        company="Contract Co",
        apply_url="https://jobs.lever.co/contract/backend",
        score=89,
        employment_type="contract",
    )
    _seed_ranked_job(
        conn,
        title="Frontend Engineer",
        company="Freelance Co",
        apply_url="https://jobs.lever.co/freelance/frontend",
        score=88,
        employment_type="freelance",
    )
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True, limit=2)
    reasons = [reason for item in payload["applications"] for reason in item["decision"]["reasons"]]

    assert payload["apply_slots_used"] == 0
    assert "employment_type_not_allowed:contract" in reasons
    assert "employment_type_not_allowed:freelance" in reasons


def test_full_time_employment_type_is_accepted(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        title="Frontend Engineer",
        company="Full Time Co",
        apply_url="https://jobs.lever.co/fulltime/frontend",
        score=88,
        employment_type="full_time",
    )
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True, limit=1)

    assert payload["applications"][0]["decision"]["decision"] == "apply"
    assert payload["applications"][0]["status"] == "ready_for_autofill"


def test_autonomous_funnel_counters_are_internally_consistent(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        title="Backend Engineer",
        company="Funnel Apply Co",
        apply_url="https://jobs.lever.co/funnel/apply",
        score=88,
    )
    _seed_ranked_job(
        conn,
        title="Frontend Engineer",
        company="Funnel Skip Co",
        apply_url="https://jobs.lever.co/funnel/skip",
        score=87,
    )
    decisions = iter(["strong_match", "poor_fit"])

    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")
    monkeypatch.setattr(
        autonomous_application,
        "_analyze_job_intelligence",
        lambda conn, config, job_id: _report(job_id, verdict=next(decisions)),
    )

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True, limit=2)
    funnel = payload["funnel"]

    assert funnel["discovered"] == 2
    assert funnel["eligible_after_hard_filters"] == 2
    assert funnel["ranked"] == 2
    assert funnel["queue_actionable_candidates"] >= funnel["deep_analyzed"]
    assert funnel["policy_apply"] == 1
    assert funnel["policy_skip"] == 1
    assert funnel["ready_for_autofill"] == 1
    assert funnel["ready_for_submission"] == 0
    assert funnel["human_handoff"] == 0


def test_auto_submit_requested_still_requires_explicit_submission_approval(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Submit Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    def fake_process(conn, config, application_id, **kwargs):
        assert kwargs["auto_submit"] is False
        ApplicationQueueRepo(conn).update_status(application_id, status="ready_for_review")
        return {
            "application": {"application_id": application_id, "status": "ready_for_review"},
            "autofill": _persist_autofill(conn, application_id=application_id, status=AUTOFILL_STATUS_FILLED_FOR_REVIEW),
            "handoff_required": False,
        }

    monkeypatch.setattr(autonomous_application.application_queue, "process_application", fake_process)

    payload = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(auto_submit_enabled=True)),
        skip_discover=True,
        limit=1,
    )
    app_id = payload["applications"][0]["decision"]["application_id"]
    attempts = ApplicationSubmissionAttemptRepo(conn).list_by_application(app_id)

    assert payload["applied"] == 0
    assert payload["auto_submit_enabled"] is False
    assert payload["submission_approval_required"] is True
    assert payload["applications"][0]["status"] == "ready_for_submission"
    assert payload["applications"][0]["state_reason"] == "explicit_submission_approval_required"
    assert ApplicationRepo(conn).get(app_id)["status"] == ApplicationStatus.TO_APPLY.value
    assert ApplicationQueueRepo(conn).get_by_application(app_id).status == "ready_for_review"
    assert attempts[0].status == "disabled"
    assert attempts[0].submitted is False


def test_observed_ats_success_does_not_mark_applied_without_human_record(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Observed Submit Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    def fake_process(conn, config, application_id, **kwargs):
        assert kwargs["auto_submit"] is False
        result = _persist_autofill(
            conn,
            application_id=application_id,
            status=AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED,
        )
        result["submission_observed"] = True
        result["confirmation"] = "ATS submission success observed"
        return {
            "application": {"application_id": application_id, "status": "ready_for_review"},
            "autofill": result,
            "handoff_required": False,
        }

    monkeypatch.setattr(autonomous_application.application_queue, "process_application", fake_process)

    payload = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(auto_submit_enabled=True)),
        skip_discover=True,
        limit=1,
    )
    app_id = payload["applications"][0]["decision"]["application_id"]

    assert payload["applied"] == 0
    assert payload["human_handoff"] == 1
    assert payload["applications"][0]["status"] == "human_review_required"
    assert ApplicationRepo(conn).get(app_id)["status"] == ApplicationStatus.TO_APPLY.value


def test_direct_submission_service_requires_explicit_approval(conn, tmp_path):
    job_id = _seed_ranked_job(conn, title="SDE I", company="Fail Submit Co", score=88)
    plan = _fake_plan_factory(tmp_path)(conn, _config(tmp_path), job_id)
    autofill = _persist_autofill(
        conn,
        application_id=int(plan["application_id"]),
        status=AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED,
    )
    autofill["submission_observed"] = True

    attempt = application_submission.submit_application(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(auto_submit_enabled=True)),
        plan,
        autofill,
        auto_submit_enabled=True,
    )

    assert attempt.status == "blocked"
    assert attempt.submitted is False
    assert attempt.failure_reason == "explicit_submission_approval_required"
    assert ApplicationRepo(conn).get(int(plan["application_id"]))["status"] == ApplicationStatus.TO_APPLY.value

    observed = application_submission.record_observed_submission_success(
        conn,
        application_id=int(plan["application_id"]),
        job_id=int(plan["job_id"]),
        ats=str(autofill["ats"]),
        autofill_run_id=autofill["autofill_run_id"],
        confirmation="test observed success",
        result=autofill,
    )

    assert observed.status == "blocked"
    assert observed.submitted is False
    assert observed.failure_reason == "explicit_submission_approval_required"
    assert ApplicationRepo(conn).get(int(plan["application_id"]))["status"] == ApplicationStatus.TO_APPLY.value


def test_duplicate_or_submitted_job_is_not_reapplied(conn, tmp_path, monkeypatch):
    job_id = _seed_ranked_job(conn, title="SDE I", company="Already Applied Co", score=88)
    app_id = ApplicationRepo(conn).ensure_for_plan(job_id)
    ApplicationRepo(conn).mark_existing_applied(app_id, channel="lever", notes="already submitted")
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True)

    assert payload["applications"] == []


def test_daily_cap_is_enforced(conn, tmp_path, monkeypatch):
    job_id = _seed_ranked_job(conn, title="SDE I", company="Cap Co", score=88)
    app_id = ApplicationRepo(conn).ensure_for_plan(job_id)
    for idx in range(3):
        ApplicationSubmissionAttemptRepo(conn).create(
            ApplicationSubmissionAttempt(
                application_id=app_id,
                job_id=job_id,
                ats="lever",
                status="submitted",
                submitted=True,
                auto_submit_enabled=True,
                confirmation=f"prior {idx}",
            )
        )
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True)

    assert payload["stopped_reason"] == "daily_application_cap_reached"
    assert payload["applications"] == []


def test_valid_intelligence_cache_reused_after_daily_analysis_cap(conn, tmp_path, monkeypatch):
    job_id = _seed_ranked_job(conn, title="SDE I", company="Cache Co", score=88)
    cached_report = _report(job_id, verdict="strong_match")
    cached_artifact_id = LlmArtifactRepo(conn).save(
        job_id=job_id,
        purpose=cached_report.purpose,
        prompt_version=cached_report.prompt_version,
        provider=cached_report.provider,
        model=cached_report.model,
        context_fingerprint=cached_report.context_fingerprint,
        prompt_hash="cached-prompt",
        source_truth_hash=cached_report.source_truth_hash,
        status="valid",
        input_json={},
        output_json=cached_report.insight.as_dict() if cached_report.insight else {},
        validation_errors=[],
        evidence_refs=cached_report.allowed_evidence_refs,
        from_cache=False,
        cost_inr=0.01,
    )
    _exhaust_job_intelligence_cap(conn, count=1)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")
    analyze_calls: list[int] = []

    payload = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(max_deep_analysis_per_day=1)),
        skip_discover=True,
        dry_run=True,
        limit=1,
        analyze_job=lambda conn, config, job_id: analyze_calls.append(job_id),
        cached_job_analysis=lambda conn, config, job_id: dataclass_replace(
            cached_report,
            from_cache=True,
            artifact_id=cached_artifact_id,
        ),
    )

    assert payload["applications"][0]["decision"]["details"]["llm_report"]["from_cache"] is True
    assert payload["applications"][0]["decision"]["llm_artifact_id"] == cached_artifact_id
    assert payload["applications"][0]["decision"]["decision"] == "apply"
    assert payload["applications"][0]["status"] == "ready_for_autofill"
    assert payload["deep_analysis_cache_reused"] == 1
    assert payload["new_deep_analyses"] == 0
    assert payload["deferred_by_llm_cap"] == 0
    assert analyze_calls == []
    assert LlmCallRepo(conn).count_since(purpose="job_intelligence") == 1


def test_no_intelligence_cache_plus_daily_analysis_cap_defers(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Deferred Co", score=88)
    _exhaust_job_intelligence_cap(conn, count=1)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")
    analyze_calls: list[int] = []

    payload = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(max_deep_analysis_per_day=1)),
        skip_discover=True,
        dry_run=True,
        limit=1,
        analyze_job=lambda conn, config, job_id: analyze_calls.append(job_id),
        cached_job_analysis=lambda conn, config, job_id: None,
    )
    app_id = payload["applications"][0]["decision"]["application_id"]

    assert payload["applications"][0]["decision"]["decision"] == "deferred"
    assert payload["applications"][0]["status"] == "deferred"
    assert payload["applications"][0]["state_reason"] == "llm_daily_analysis_cap_reached"
    assert payload["deferred_by_llm_cap"] == 1
    assert payload["intelligence_failed"] == 0
    assert payload["apply_slots_used"] == 0
    assert analyze_calls == []
    assert ApplicationRepo(conn).get(app_id)["status"] == ApplicationStatus.TO_APPLY.value
    assert ApplicationQueueRepo(conn).get_by_application(app_id).status == "ready"


def test_monthly_llm_budget_cap_defers_without_intelligence_failure(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Monthly Budget Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(max_deep_analysis_per_day=3)),
        skip_discover=True,
        dry_run=True,
        limit=1,
        analyze_job=lambda conn, config, job_id: _report(
            job_id,
            status="blocked",
            errors=["monthly cap reached: INR 500.00 / 500.00"],
        ),
        cached_job_analysis=lambda conn, config, job_id: None,
    )

    assert payload["applications"][0]["decision"]["decision"] == "deferred"
    assert payload["applications"][0]["status"] == "deferred"
    assert payload["applications"][0]["state_reason"] == "llm_monthly_budget_reached"
    assert payload["deferred_by_llm_cap"] == 1
    assert payload["intelligence_failed"] == 0


def test_malformed_intelligence_response_remains_intelligence_failed(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Malformed Co", score=88)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(max_deep_analysis_per_day=3)),
        skip_discover=True,
        dry_run=True,
        limit=1,
        analyze_job=lambda conn, config, job_id: _report(
            job_id,
            status="failed",
            errors=["LLMParseError attempt 1/2: unbalanced JSON", "LLMParseError attempt 2/2: unbalanced JSON"],
        ),
        cached_job_analysis=lambda conn, config, job_id: None,
    )

    assert payload["applications"][0]["decision"]["decision"] == "intelligence_failed"
    assert payload["applications"][0]["status"] == "intelligence_failed"
    assert payload["intelligence_failed"] == 1
    assert payload["deferred_by_llm_cap"] == 0
    assert payload["new_deep_analyses"] == 1


def test_stale_intelligence_cache_does_not_bypass_daily_cap(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Stale Cache Co", score=88)
    _exhaust_job_intelligence_cap(conn, count=1)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(max_deep_analysis_per_day=1)),
        skip_discover=True,
        dry_run=True,
        limit=1,
        analyze_job=lambda conn, config, job_id: _report(job_id, verdict="strong_match"),
        cached_job_analysis=lambda conn, config, job_id: None,
    )

    assert payload["applications"][0]["decision"]["decision"] == "deferred"
    assert payload["deferred_by_llm_cap"] == 1
    assert payload["deep_analysis_cache_reused"] == 0


def test_deferred_job_is_reconsidered_when_cap_is_available(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, title="SDE I", company="Reconsider Co", score=88)
    _exhaust_job_intelligence_cap(conn, count=1)
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    first = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(max_deep_analysis_per_day=1)),
        skip_discover=True,
        dry_run=True,
        limit=1,
        cached_job_analysis=lambda conn, config, job_id: None,
    )
    assert first["applications"][0]["decision"]["decision"] == "deferred"

    second = autonomous_application.run_autonomous_apply(
        conn,
        _config(tmp_path, policy=AutonomousApplySettings(max_deep_analysis_per_day=3)),
        skip_discover=True,
        dry_run=True,
        limit=1,
        analyze_job=lambda conn, config, job_id: _report(job_id, verdict="strong_match"),
        cached_job_analysis=lambda conn, config, job_id: None,
    )

    assert second["applications"][0]["decision"]["decision"] == "apply"
    assert second["applications"][0]["status"] == "ready_for_autofill"


def test_no_company_specific_hardcoding_in_autonomous_admission(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        title="Backend Engineer",
        company="Twilio",
        apply_url="https://jobs.lever.co/twilio/backend",
        score=88,
    )
    _seed_ranked_job(
        conn,
        title="Fast Track Onboarding Specialist 2",
        company="GitLab",
        apply_url="https://jobs.lever.co/gitlab/onboarding",
        score=96,
        description_text="Coordinate customer onboarding operations.",
    )
    _patch_safe_runtime(monkeypatch, tmp_path, verdict="strong_match")

    payload = autonomous_application.run_autonomous_apply(conn, _config(tmp_path), skip_discover=True, dry_run=True, limit=2)

    assert [item["decision"]["details"]["company"] for item in payload["applications"]] == ["Twilio"]
    assert any(item["company"] == "GitLab" and "non_target_role" in item["reason"] for item in payload["deterministic_skipped"])


def test_apply_auto_cli_invokes_service(tmp_path, monkeypatch):
    _write_config(tmp_path)

    def fake_run(conn, config, **kwargs):
        return {
            "discovery": {"fetched": 0, "passed_filters": 1, "ranked": 1},
            "deterministic_queue_count": 1,
            "deterministic_queue_created_or_refreshed": 1,
            "deterministic_skipped": [],
            "deep_analyzed": 1,
            "applied": 0,
            "ready_for_submission": 1,
            "ready_for_review": 1,
            "human_handoff": 0,
            "skipped_after_analysis": 0,
            "intelligence_failed": 0,
            "failed": 0,
            "daily_submitted_before_run": 0,
            "daily_application_cap": 3,
            "auto_submit_enabled": False,
            "applications": [],
            "stopped_reason": None,
        }

    monkeypatch.setattr(cli_main.autonomous_application_service, "run_autonomous_apply", fake_run)

    result = RUNNER.invoke(
        app,
        ["apply", "auto", "--skip-discover", "--dry-run", "--json"],
        env={"JOBSEARCH_ROOT": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["daily_application_cap"] == 3


def test_apply_auto_cli_no_submit_safe_runtime_reports_ready_for_submission(tmp_path, monkeypatch):
    _write_config(tmp_path)
    cfg = tmp_path / "config" / "settings.yaml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        + "  use_llm_job_intelligence: false\n"
        + "  draft_answers: false\n",
        encoding="utf-8",
    )
    conn = connect(tmp_path / "data" / "test.db")
    migrate(conn)
    try:
        _seed_ranked_job(conn, title="SDE I", company="CLI Safe Co", score=88)
    finally:
        conn.close()

    monkeypatch.setattr(
        cli_main.autonomous_application_service.pipeline,
        "run_all",
        lambda *a, **k: StageCounts(passed_filters=1, ranked=1),
    )
    monkeypatch.setattr(
        cli_main.autonomous_application_service.application_planner,
        "plan_application",
        _fake_plan_factory(tmp_path),
    )
    monkeypatch.setattr(
        cli_main.autonomous_application_service.application_queue.application_planner,
        "plan_application",
        _fake_plan_factory(tmp_path),
    )

    def fake_process(conn, config, application_id, **kwargs):
        assert kwargs["auto_submit"] is False
        return {
            "application": {"application_id": application_id, "status": "ready_for_review"},
            "autofill": _persist_autofill(
                conn,
                application_id=application_id,
                status=AUTOFILL_STATUS_FILLED_FOR_REVIEW,
            ),
            "handoff_required": False,
        }

    monkeypatch.setattr(cli_main.autonomous_application_service.application_queue, "process_application", fake_process)

    result = RUNNER.invoke(
        app,
        ["apply", "auto", "--skip-discover", "--no-submit", "--json"],
        env={"JOBSEARCH_ROOT": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["applications"][0]["decision"]["decision"] == "apply"
    assert payload["applications"][0]["status"] == "ready_for_submission"
    assert payload["applications"][0]["state_reason"] == "explicit_submission_approval_required"
    assert payload["human_handoff"] == 0
    assert payload["ready_for_submission"] == 1


def test_apply_auto_cli_submit_flag_does_not_enable_submission(tmp_path, monkeypatch):
    _write_config(tmp_path)
    cfg = tmp_path / "config" / "settings.yaml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        + "  use_llm_job_intelligence: false\n"
        + "  draft_answers: false\n",
        encoding="utf-8",
    )
    conn = connect(tmp_path / "data" / "test.db")
    migrate(conn)
    try:
        _seed_ranked_job(conn, title="SDE I", company="CLI Submit Flag Co", score=88)
    finally:
        conn.close()

    monkeypatch.setattr(
        cli_main.autonomous_application_service.pipeline,
        "run_all",
        lambda *a, **k: StageCounts(passed_filters=1, ranked=1),
    )
    monkeypatch.setattr(
        cli_main.autonomous_application_service.application_planner,
        "plan_application",
        _fake_plan_factory(tmp_path),
    )
    monkeypatch.setattr(
        cli_main.autonomous_application_service.application_queue.application_planner,
        "plan_application",
        _fake_plan_factory(tmp_path),
    )

    def fake_process(conn, config, application_id, **kwargs):
        assert kwargs["auto_submit"] is False
        return {
            "application": {"application_id": application_id, "status": "ready_for_review"},
            "autofill": _persist_autofill(
                conn,
                application_id=application_id,
                status=AUTOFILL_STATUS_FILLED_FOR_REVIEW,
            ),
            "handoff_required": False,
        }

    monkeypatch.setattr(cli_main.autonomous_application_service.application_queue, "process_application", fake_process)

    result = RUNNER.invoke(
        app,
        ["apply", "auto", "--skip-discover", "--submit", "--json"],
        env={"JOBSEARCH_ROOT": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["auto_submit_enabled"] is False
    assert payload["submission_approval_required"] is True
    assert payload["applications"][0]["status"] == "ready_for_submission"


def dataclass_replace(report: ApplicationIntelligenceReport, **kwargs):
    from dataclasses import replace

    return replace(report, **kwargs)

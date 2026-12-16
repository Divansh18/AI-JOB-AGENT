from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from jobsearch.cli import main as cli_main
from jobsearch.cli.main import app
from jobsearch.config.loader import AppConfig
from jobsearch.config.schemas import CompaniesFile, Filters, Profile, RankingConfig, Settings
from jobsearch.domain.models import Job
from jobsearch.domain.normalize import normalize_title
from jobsearch.persistence.db import connect, iso, migrate, utcnow
from jobsearch.persistence.repositories import (
    ApplicationAutofillRunRepo,
    ApplicationQueueRepo,
    ApplicationRepo,
    JobRepo,
    SourceRepo,
)
from jobsearch.services import application_queue
from jobsearch.services.autofill import (
    AUTOFILL_STATUS_FILLED_FOR_REVIEW,
    AUTOFILL_STATUS_HUMAN_INTERVENTION_REQUIRED,
    AUTOFILL_STATUS_VERIFICATION_FAILED,
)


RUNNER = CliRunner()


def _config(root: Path) -> AppConfig:
    return AppConfig(
        root=root,
        settings=Settings(db_path="test.db", digest_dir="digests"),
        profile=Profile(),
        filters=Filters(),
        ranking=RankingConfig(),
        companies=CompaniesFile(),
    )


def _write_config(root: Path) -> None:
    cfg = root / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "settings.yaml").write_text("db_path: data/test.db\ndigest_dir: data/digests\n", encoding="utf-8")
    (cfg / "profile.yaml").write_text("experience_stage: early_career\n", encoding="utf-8")
    (cfg / "filters.yaml").write_text("version: 2\n", encoding="utf-8")
    (cfg / "ranking.yaml").write_text("version: 2\n", encoding="utf-8")
    (cfg / "companies.yaml").write_text("version: 1\ncompanies: []\n", encoding="utf-8")


def _seed_ranked_job(
    conn,
    *,
    title: str = "Backend Engineer",
    company: str = "Acme Labs",
    apply_url: str = "https://jobs.lever.co/acme/123",
    score: float = 80.0,
    passed: bool = True,
    description_text: str = "Build Python backend services.",
) -> int:
    source_id = SourceRepo(conn).ensure("manual", "manual")
    now = datetime(2026, 9, 5, 0, 0, tzinfo=timezone.utc)
    job = Job(
        fingerprint=f"queue-{company}-{title}-{score}-{apply_url}",
        content_hash=f"hash-{company}-{score}",
        source="manual",
        source_id=source_id,
        title=title,
        title_normalized=normalize_title(title),
        company_name_raw=company,
        company_normalized=normalize_title(company),
        location_raw="Remote India",
        locations=["India"],
        country="IN",
        remote_type="remote",
        remote_scope="india",
        employment_type="full_time",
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
            json.dumps([] if passed else ["country"]),
            json.dumps({"location": {"eligible": passed}}),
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
            json.dumps({"fit": score - 10, "freshness": score / 10, "skills": 8.0}),
            1,
            json.dumps([]),
            json.dumps(["ranked for test"]),
            json.dumps({"strong": ["python"], "familiar": []}),
            iso(utcnow()),
        ),
    )
    return job_id


def _fake_plan_factory(tmp_path: Path, *, blockers_by_job: dict[int, list[str]] | None = None):
    blockers_by_job = blockers_by_job or {}

    def fake_plan(conn, config, job_id: int) -> dict:
        application_id = ApplicationRepo(conn).ensure_for_plan(job_id)
        job = JobRepo(conn).row(job_id)
        resume_path = tmp_path / "resumes" / f"resume-{job_id}.pdf"
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        resume_path.write_bytes(b"%PDF-1.4\n%stub\n")
        blockers = blockers_by_job.get(job_id, [])
        return {
            "application_id": application_id,
            "job_id": job_id,
            "company": job["company_name_raw"],
            "role": job["title"],
            "application_url": job["apply_url"],
            "resume_id": None,
            "resume_path": str(resume_path.relative_to(tmp_path)),
            "resume_decision": "tailor",
            "resume_page_count": 1,
            "resume_page_validation_status": "valid",
            "candidate_fields": [],
            "known_answers": [],
            "unanswered_fields": [],
            "sensitive_fields": [],
            "blockers": blockers,
            "review_required": False,
            "state": "blocked" if blockers else "ready_for_review",
            "selected_resume_source": "deterministic",
        }

    return fake_plan


def _prepare_one(conn, tmp_path: Path, monkeypatch, *, apply_url: str = "https://jobs.lever.co/acme/123") -> int:
    _seed_ranked_job(conn, company="Queued Co", apply_url=apply_url, score=90)
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))
    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)
    return int(payload["applications"][0]["application_id"])


def _persist_autofill_result(conn, result: dict) -> dict:
    result = dict(result)
    result["autofill_run_id"] = ApplicationAutofillRunRepo(conn).create(result)
    return result


def test_queue_selection_ordering_and_duplicate_prevention(conn, tmp_path, monkeypatch):
    _seed_ranked_job(conn, company="Unsupported Co", apply_url="https://example.com/jobs/1", score=99)
    _seed_ranked_job(conn, company="Lever Co", apply_url="https://jobs.lever.co/lever/1", score=92)
    _seed_ranked_job(conn, company="Greenhouse Co", apply_url="https://job-boards.greenhouse.io/gh/jobs/1", score=81)
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    first = application_queue.prepare_queue(conn, _config(tmp_path), limit=2)
    second = application_queue.prepare_queue(conn, _config(tmp_path), limit=2)
    rows = ApplicationQueueRepo(conn).list(include_final=True)

    assert [row["company"] for row in first["applications"]] == ["Lever Co", "Greenhouse Co"]
    assert any(item["reason"] == "unsupported_ats" for item in first["skipped"])
    assert second["queue_count"] == 2
    assert len(rows) == 2


def test_queue_excludes_blocked_or_poor_fit_plans(conn, tmp_path, monkeypatch):
    blocked_job = _seed_ranked_job(conn, company="Poor Fit Co", apply_url="https://jobs.lever.co/poor/1", score=95)
    _seed_ranked_job(conn, company="Good Co", apply_url="https://jobs.ashbyhq.com/good/1", score=90)
    monkeypatch.setattr(
        application_queue.application_planner,
        "plan_application",
        _fake_plan_factory(tmp_path, blockers_by_job={blocked_job: ["poor_fit_resume_decision"]}),
    )

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=2)

    assert [row["company"] for row in payload["applications"]] == ["Good Co"]
    assert any("poor_fit_resume" in item["reason"] for item in payload["skipped"])


def test_queue_excludes_onboarding_specialist_before_planning(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="Twilio",
        title="Fast Track Onboarding Specialist 2",
        apply_url="https://jobs.lever.co/twilio/onboarding",
        score=95,
    )
    calls: list[int] = []
    monkeypatch.setattr(
        application_queue.application_planner,
        "plan_application",
        lambda conn, config, job_id: calls.append(job_id),
    )

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert payload["applications"] == []
    assert any(item["reason"] == "non_target_role" for item in payload["skipped"])
    assert calls == []


@pytest.mark.parametrize(
    "title",
    ("SDE I", "Backend Engineer", "Fullstack Engineer", "Frontend Engineer"),
)
def test_queue_accepts_target_engineering_role_families(conn, tmp_path, monkeypatch, title):
    _seed_ranked_job(
        conn,
        company=f"{title} Co",
        title=title,
        apply_url=f"https://jobs.lever.co/target/{normalize_title(title)}",
        score=82,
        description_text="You have 0-2 years of software engineering experience.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert payload["applications"][0]["role"] == title
    assert payload["skipped"] == []


@pytest.mark.parametrize(
    "title",
    ("Senior Backend Engineer", "Staff Software Engineer", "Lead Frontend Engineer", "Engineering Manager"),
)
def test_queue_excludes_senior_staff_lead_manager_for_early_career(conn, tmp_path, monkeypatch, title):
    _seed_ranked_job(
        conn,
        company=f"{title} Co",
        title=title,
        apply_url=f"https://jobs.lever.co/senior/{normalize_title(title)}",
        score=94,
        description_text="Build product software with Python.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert payload["applications"] == []
    assert any("seniority_ineligible" in item["reason"] for item in payload["skipped"])


def test_queue_accepts_intermediate_when_jd_yoe_is_acceptable(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="GitLab",
        title="Intermediate Backend Engineer",
        apply_url="https://jobs.lever.co/gitlab/intermediate-ok",
        score=88,
        description_text="Required: 0-3 years of backend software engineering experience.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert payload["applications"][0]["role"] == "Intermediate Backend Engineer"
    admission = payload["applications"][0]["handoff_details"]["admission"]
    assert "intermediate_title_with_explicit_yoe" in admission["warnings"]


def test_queue_excludes_intermediate_with_excessive_required_yoe(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="GitLab",
        title="Intermediate Fullstack Engineer",
        apply_url="https://jobs.lever.co/gitlab/intermediate-high",
        score=88,
        description_text="Minimum 4+ years of full stack software engineering experience required.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert payload["applications"] == []
    assert any("experience_ineligible" in item["reason"] for item in payload["skipped"])


def test_queue_requires_explicit_yoe_evidence_for_intermediate_titles(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="GitLab",
        title="Intermediate Backend Engineer",
        apply_url="https://jobs.lever.co/gitlab/intermediate-unknown",
        score=88,
        description_text="Build backend product features with Ruby and PostgreSQL.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert payload["applications"] == []
    assert any("experience_evidence_required" in item["reason"] for item in payload["skipped"])


def test_queue_excludes_explicit_four_plus_required_yoe(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="High YOE Co",
        title="Backend Engineer",
        apply_url="https://jobs.lever.co/high-yoe/backend",
        score=88,
        description_text="You must have 4+ years of backend engineering experience.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert payload["applications"] == []
    assert any("experience_ineligible" in item["reason"] for item in payload["skipped"])


def test_queue_keeps_unknown_yoe_for_non_intermediate_role_under_existing_policy(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="Unknown YOE Co",
        title="Backend Engineer",
        apply_url="https://jobs.lever.co/unknown-yoe/backend",
        score=88,
        description_text="Build backend product features with Python and PostgreSQL.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert payload["applications"][0]["company"] == "Unknown YOE Co"
    admission = payload["applications"][0]["handoff_details"]["admission"]
    assert "experience_requirement_unknown" in admission["warnings"]


def test_queue_excludes_jobs_below_configured_queue_threshold(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="Weak Co",
        title="Backend Engineer",
        apply_url="https://jobs.lever.co/weak/backend",
        score=53.8,
        description_text="You have 0-2 years of backend engineering experience.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert payload["queue_min_score"] == 60.0
    assert payload["applications"] == []
    assert any(item["reason"] == "below_queue_threshold" for item in payload["skipped"])


def test_queue_threshold_override_can_accept_lower_scored_target_role(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="Override Co",
        title="Backend Engineer",
        apply_url="https://jobs.lever.co/override/backend",
        score=53.8,
        description_text="You have 0-2 years of backend engineering experience.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=1, min_score=50.0)

    assert payload["queue_min_score"] == 50.0
    assert payload["applications"][0]["company"] == "Override Co"


def test_submitted_job_cannot_reenter_queue(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="Hevo Data",
        title="SDE I",
        apply_url="https://jobs.lever.co/hevodata/sde-i",
        score=90,
        description_text="You have 0-2 years of software engineering experience.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))
    prepared = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)
    application_id = int(prepared["applications"][0]["application_id"])

    application_queue.record_queue_result(conn, application_id, "submitted", note="submitted manually")
    refreshed = application_queue.prepare_queue(conn, _config(tmp_path), limit=1)

    assert refreshed["applications"] == []


def test_queue_has_no_company_name_hardcoding(conn, tmp_path, monkeypatch):
    _seed_ranked_job(
        conn,
        company="Twilio",
        title="Backend Engineer",
        apply_url="https://jobs.lever.co/twilio/backend",
        score=85,
        description_text="You have 0-2 years of backend engineering experience.",
    )
    _seed_ranked_job(
        conn,
        company="GitLab",
        title="Fast Track Onboarding Specialist 2",
        apply_url="https://jobs.lever.co/gitlab/onboarding",
        score=95,
        description_text="Coordinate onboarding operations for new customers.",
    )
    monkeypatch.setattr(application_queue.application_planner, "plan_application", _fake_plan_factory(tmp_path))

    payload = application_queue.prepare_queue(conn, _config(tmp_path), limit=2)

    assert [row["company"] for row in payload["applications"]] == ["Twilio"]
    assert any(item["company"] == "GitLab" and item["reason"] == "non_target_role" for item in payload["skipped"])


def test_queue_handoff_and_continue_updates_same_application(conn, tmp_path, monkeypatch):
    application_id = _prepare_one(conn, tmp_path, monkeypatch)
    calls: list[str] = []

    def fake_autofill(conn, config, app_id, **kwargs):
        calls.append("run")
        if len(calls) == 1:
            return _persist_autofill_result(conn, {
                "application_id": app_id,
                "ats": "lever",
                "url": "https://jobs.lever.co/acme/123",
                "status": AUTOFILL_STATUS_HUMAN_INTERVENTION_REQUIRED,
                "fields_detected": [],
                "fields_filled": [],
                "resume_attached": False,
                "unresolved_fields": [],
                "sensitive_fields": [],
                "errors": ["captcha_or_bot_check_detected"],
                "blockers": [],
                "human_intervention_required": True,
                "submitted": False,
            })
        return _persist_autofill_result(conn, {
            "application_id": app_id,
            "ats": "lever",
            "url": "https://jobs.lever.co/acme/123",
            "status": AUTOFILL_STATUS_FILLED_FOR_REVIEW,
            "fields_detected": [{"key": "email"}],
            "fields_filled": ["email"],
            "resume_attached": True,
            "unresolved_fields": [],
            "sensitive_fields": [],
            "errors": [],
            "blockers": [],
            "human_intervention_required": False,
            "submitted": False,
        })

    monkeypatch.setattr(application_queue.application_autofill, "run_attended_autofill", fake_autofill)

    first = application_queue.run_queue(conn, _config(tmp_path), wait_for_review=False)
    second = application_queue.continue_application(conn, _config(tmp_path), application_id, wait_for_review=False)

    assert first["processed"][0]["application"]["status"] == "handoff"
    assert first["processed"][0]["handoff_reason"] == "CAPTCHA or bot-check requires manual action"
    assert second["application"]["status"] == "ready_for_review"
    assert second["application"]["last_autofill_run_id"] == second["autofill"]["autofill_run_id"]


def test_queue_record_submitted_updates_application_ledger(conn, tmp_path, monkeypatch):
    application_id = _prepare_one(conn, tmp_path, monkeypatch)

    payload = application_queue.record_queue_result(conn, application_id, "submitted", note="submitted manually")
    app_row = ApplicationRepo(conn).get(application_id)

    assert payload["status"] == "submitted"
    assert payload["final_status"] == "submitted"
    assert app_row["status"] == "applied"
    assert app_row["applied_at"] is not None


def test_queue_record_skipped_blocked_failed_without_marking_submitted(conn, tmp_path, monkeypatch):
    for final_status in ("skipped", "blocked", "failed"):
        application_id = _prepare_one(
            conn,
            tmp_path,
            monkeypatch,
            apply_url=f"https://jobs.lever.co/{final_status}/123",
        )
        payload = application_queue.record_queue_result(conn, application_id, final_status)
        app_row = ApplicationRepo(conn).get(application_id)
        event = conn.execute(
            "SELECT to_status FROM application_events WHERE application_id=? ORDER BY id DESC LIMIT 1",
            (application_id,),
        ).fetchone()

        assert payload["status"] == final_status
        assert payload["final_status"] == final_status
        assert app_row["status"] == "to_apply"
        assert event["to_status"] == final_status


def test_queue_never_treats_autofill_result_as_submitted(conn, tmp_path, monkeypatch):
    application_id = _prepare_one(conn, tmp_path, monkeypatch)

    def fake_autofill(conn, config, app_id, **kwargs):
        return _persist_autofill_result(conn, {
            "application_id": app_id,
            "ats": "lever",
            "url": "https://jobs.lever.co/acme/123",
            "status": AUTOFILL_STATUS_FILLED_FOR_REVIEW,
            "fields_detected": [],
            "fields_filled": [],
            "resume_attached": True,
            "unresolved_fields": [],
            "sensitive_fields": [],
            "errors": [],
            "blockers": [],
            "human_intervention_required": False,
            "submitted": True,
        })

    monkeypatch.setattr(application_queue.application_autofill, "run_attended_autofill", fake_autofill)

    payload = application_queue.run_queue(conn, _config(tmp_path), wait_for_review=False)
    app_row = ApplicationRepo(conn).get(application_id)

    assert payload["processed"][0]["application"]["status"] == "failed"
    assert payload["processed"][0]["handoff_details"]["submitted"] is False
    assert app_row["status"] == "to_apply"


def test_queue_preserves_verification_failed_without_marking_submitted(conn, tmp_path, monkeypatch):
    application_id = _prepare_one(conn, tmp_path, monkeypatch)
    calls: list[int] = []

    def fake_autofill(conn, config, app_id, **kwargs):
        calls.append(app_id)
        return _persist_autofill_result(conn, {
            "application_id": app_id,
            "ats": "lever",
            "url": "https://jobs.lever.co/acme/123",
            "status": AUTOFILL_STATUS_VERIFICATION_FAILED,
            "fields_detected": [{"key": "email"}],
            "fields_filled": ["email"],
            "resume_attached": True,
            "unresolved_fields": [],
            "sensitive_fields": [],
            "errors": ["Lever verification failed. Application was not submitted."],
            "blockers": ["verification_failed"],
            "human_intervention_required": True,
            "submitted": False,
            "manual_fallback_url": "https://jobs.lever.co/acme/123",
        })

    monkeypatch.setattr(application_queue.application_autofill, "run_attended_autofill", fake_autofill)

    first = application_queue.run_queue(conn, _config(tmp_path), wait_for_review=False)
    second = application_queue.run_queue(conn, _config(tmp_path), wait_for_review=False)
    app_row = ApplicationRepo(conn).get(application_id)
    entry = ApplicationQueueRepo(conn).get_by_application(application_id)

    assert first["processed"][0]["application"]["status"] == "verification_failed"
    assert first["processed"][0]["handoff_reason"] == "Lever verification failed. Application was not submitted."
    assert first["processed"][0]["handoff_details"]["manual_fallback_url"] == "https://jobs.lever.co/acme/123"
    assert first["processed"][0]["handoff_details"]["submitted"] is False
    assert app_row["status"] == "to_apply"
    assert entry.status == "verification_failed"
    assert second["processed_count"] == 0
    assert calls == [application_id]


def test_apply_queue_cli_invokes_service(tmp_path, monkeypatch):
    _write_config(tmp_path)

    def fake_prepare(conn, config, *, limit=8, min_score=0.0):
        return {
            "queue_count": 1,
            "created_or_refreshed": 1,
            "applications": [
                {
                    "application_id": 5,
                    "job_id": 13663,
                    "company": "Hevo Data",
                    "role": "SDE I",
                    "ats": "lever",
                    "status": "ready",
                    "resume_source": "deterministic",
                    "priority_score": 88.0,
                }
            ],
            "skipped": [],
        }

    monkeypatch.setattr(cli_main.application_queue_service, "prepare_queue", fake_prepare)

    result = RUNNER.invoke(
        app,
        ["apply", "queue", "--limit", "1", "--json"],
        env={"JOBSEARCH_ROOT": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["applications"][0]["company"] == "Hevo Data"


def test_apply_open_cli_opens_original_application_url(tmp_path, monkeypatch):
    _write_config(tmp_path)
    conn = connect(tmp_path / "data" / "test.db")
    migrate(conn)
    app_url = "https://jobs.lever.co/hevodata/6cbbe304-e065-4711-bf3e-756795d2bc2a"
    job_id = _seed_ranked_job(conn, company="Hevo Data", title="SDE I", apply_url=app_url)
    application_id = ApplicationRepo(conn).ensure_for_plan(job_id)
    conn.close()
    opened: list[str] = []
    monkeypatch.setattr(cli_main.webbrowser, "open", lambda url: opened.append(url))

    result = RUNNER.invoke(
        app,
        ["apply", "open", str(application_id)],
        env={"JOBSEARCH_ROOT": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert result.exit_code == 0, result.stdout
    assert app_url in result.stdout
    assert opened == [app_url]

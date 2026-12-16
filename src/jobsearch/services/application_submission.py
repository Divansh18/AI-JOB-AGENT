"""Submission attempt recording for autonomous application runs.

Autonomous ATS clicking is intentionally disabled. This service records
preparation/blocked states; the ledger moves to applied only through an
explicit human-recorded outcome.
"""

from __future__ import annotations

from typing import Any

from ..domain.autonomous_application import (
    ApplicationSubmissionAttempt,
    AutonomousSubmissionStatus,
)
from ..domain.application_queue import ApplicationQueueStatus
from ..persistence.repositories import (
    ApplicationQueueRepo,
    ApplicationRepo,
    ApplicationSubmissionAttemptRepo,
)
from . import ledger
from .audit import Audit


class ApplicationSubmissionError(Exception):
    pass


def submit_application(
    conn,
    config,
    plan: dict[str, Any],
    autofill_result: dict[str, Any],
    *,
    decision_id: int | None = None,
    auto_submit_enabled: bool | None = None,
    explicit_human_approval: bool = False,
) -> ApplicationSubmissionAttempt:
    """Record the autonomous submission outcome.

    By default this records a disabled/blocked attempt rather than submitting.
    Submission is not attempted here. A prepared application remains ready for
    explicit human review/recording.
    """

    enabled = (
        bool(auto_submit_enabled)
        if auto_submit_enabled is not None
        else bool(getattr(config.settings.autonomous_apply, "auto_submit_enabled", False))
    )
    application_id = int(plan["application_id"])
    job_id = int(plan["job_id"])
    ats = str(autofill_result.get("ats") or "")
    autofill_run_id = autofill_result.get("autofill_run_id")

    if not enabled:
        return _record_attempt(
            conn,
            ApplicationSubmissionAttempt(
                application_id=application_id,
                job_id=job_id,
                ats=ats,
                status=AutonomousSubmissionStatus.DISABLED.value,
                submitted=False,
                autofill_run_id=autofill_run_id,
                decision_id=decision_id,
                auto_submit_enabled=False,
                failure_reason="auto_submit_disabled",
                result={"autofill_status": autofill_result.get("status")},
            ),
        )

    if not explicit_human_approval:
        return _record_attempt(
            conn,
            ApplicationSubmissionAttempt(
                application_id=application_id,
                job_id=job_id,
                ats=ats,
                status=AutonomousSubmissionStatus.BLOCKED.value,
                submitted=False,
                autofill_run_id=autofill_run_id,
                decision_id=decision_id,
                auto_submit_enabled=False,
                failure_reason="explicit_submission_approval_required",
                result={"autofill_status": autofill_result.get("status")},
            ),
        )

    blockers = submission_blockers(plan, autofill_result)
    if blockers:
        return _record_attempt(
            conn,
            ApplicationSubmissionAttempt(
                application_id=application_id,
                job_id=job_id,
                ats=ats,
                status=AutonomousSubmissionStatus.BLOCKED.value,
                submitted=False,
                autofill_run_id=autofill_run_id,
                decision_id=decision_id,
                auto_submit_enabled=False,
                failure_reason="; ".join(blockers),
                result={"blockers": blockers, "autofill_status": autofill_result.get("status")},
            ),
        )

    return _record_attempt(
        conn,
        ApplicationSubmissionAttempt(
            application_id=application_id,
            job_id=job_id,
            ats=ats,
            status=AutonomousSubmissionStatus.BLOCKED.value,
            submitted=False,
            autofill_run_id=autofill_run_id,
            decision_id=decision_id,
            auto_submit_enabled=False,
            failure_reason="explicit_submission_record_required",
            result={"autofill_status": autofill_result.get("status")},
        ),
    )


def record_observed_submission_success(
    conn,
    *,
    application_id: int,
    job_id: int,
    ats: str,
    autofill_run_id: int | None = None,
    decision_id: int | None = None,
    confirmation: str = "ATS submission success observed",
    result: dict[str, Any] | None = None,
    explicit_human_approval: bool = False,
    reviewer_source: str | None = None,
) -> ApplicationSubmissionAttempt:
    if not explicit_human_approval:
        return _record_attempt(
            conn,
            ApplicationSubmissionAttempt(
                application_id=application_id,
                job_id=job_id,
                ats=ats,
                status=AutonomousSubmissionStatus.BLOCKED.value,
                submitted=False,
                autofill_run_id=autofill_run_id,
                decision_id=decision_id,
                auto_submit_enabled=False,
                failure_reason="explicit_submission_approval_required",
                result=result or {"confirmation": confirmation},
            ),
        )
    attempt = _record_attempt(
        conn,
        ApplicationSubmissionAttempt(
            application_id=application_id,
            job_id=job_id,
            ats=ats,
            status=AutonomousSubmissionStatus.SUBMITTED.value,
            submitted=True,
            autofill_run_id=autofill_run_id,
            decision_id=decision_id,
            auto_submit_enabled=False,
            confirmation=confirmation,
            result={**(result or {"confirmation": confirmation}), "reviewer_source": reviewer_source or "human_cli"},
        ),
    )
    ledger.mark_applied(conn, job_id, channel=ats, notes="submitted after explicit human approval")
    ApplicationQueueRepo(conn).update_status(
        application_id,
        status=ApplicationQueueStatus.SUBMITTED.value,
        last_autofill_run_id=autofill_run_id,
        handoff_reason=None,
        handoff_details={"submission_attempt_id": attempt.attempt_id, "confirmation": confirmation},
        final_status=ApplicationQueueStatus.SUBMITTED.value,
        final_note=confirmation,
        completed=True,
    )
    Audit(conn).entity(
        "autonomous_agent",
        "application_submitted",
        "application",
        application_id,
        job_id=job_id,
        ats=ats,
        submission_attempt_id=attempt.attempt_id,
        reviewer_source=reviewer_source or "human_cli",
    )
    return attempt


def submission_blockers(plan: dict[str, Any], autofill_result: dict[str, Any]) -> list[str]:
    blockers: list[str] = []
    if plan.get("blockers"):
        blockers.extend(f"plan_blocked:{blocker}" for blocker in plan.get("blockers") or [])
    if plan.get("resume_page_validation_status") != "valid" or plan.get("resume_page_count") != 1:
        blockers.append("invalid_resume")
    if not autofill_result.get("resume_attached"):
        blockers.append("resume_not_attached")
    if autofill_result.get("human_intervention_required"):
        blockers.append("human_intervention_required")
    if autofill_result.get("unresolved_fields"):
        blockers.append("unresolved_fields")
    if autofill_result.get("sensitive_fields"):
        blockers.append("sensitive_fields")
    if autofill_result.get("errors"):
        blockers.extend(str(error) for error in autofill_result.get("errors") or [])
    if autofill_result.get("blockers"):
        blockers.extend(str(blocker) for blocker in autofill_result.get("blockers") or [])
    return _dedupe(blockers)


def _record_attempt(conn, attempt: ApplicationSubmissionAttempt) -> ApplicationSubmissionAttempt:
    stored = ApplicationSubmissionAttemptRepo(conn).create(attempt)
    Audit(conn).entity(
        "autonomous_agent",
        "application_submission_attempt",
        "application",
        attempt.application_id,
        job_id=attempt.job_id,
        ats=attempt.ats,
        status=attempt.status,
        submitted=attempt.submitted,
        auto_submit_enabled=attempt.auto_submit_enabled,
        failure_reason=attempt.failure_reason,
    )
    return stored


def _dedupe(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = str(value or "").strip()
        if not item or item in seen:
            continue
        out.append(item)
        seen.add(item)
    return out

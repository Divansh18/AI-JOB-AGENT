"""Autonomous application policy and runner.

This module orchestrates existing Phase 0-2C components. It does not replace
deterministic gates, invent candidate data, or talk to concrete LLM providers.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, time, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

from ..config.loader import AppConfig
from ..domain.application_intelligence import FIT_VERDICTS
from ..domain.application_queue import ApplicationQueueStatus
from ..domain.autonomous_application import (
    AutonomousApplyDecision,
    AutonomousApplyDecisionValue,
    AutonomousSubmissionStatus,
)
from ..domain.models import ApplicationStatus
from ..persistence.repositories import (
    ApplicationQueueRepo,
    ApplicationRepo,
    ApplicationSubmissionAttemptRepo,
    AutonomousApplyDecisionRepo,
    FilterRepo,
    JobRepo,
    LlmCallRepo,
    ScoreRepo,
)
from . import application_planner, application_queue, application_submission, pipeline
from .audit import Audit
from .autofill import (
    AUTOFILL_STATUS_FAILED,
    AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED,
    AUTOFILL_STATUS_VERIFICATION_FAILED,
)


AUTONOMOUS_STATUS_READY_FOR_AUTOFILL = "ready_for_autofill"
AUTONOMOUS_STATUS_READY_FOR_SUBMISSION = "ready_for_submission"
AUTONOMOUS_STATUS_HUMAN_REVIEW_REQUIRED = "human_review_required"
AUTONOMOUS_STATUS_INTELLIGENCE_FAILED = "intelligence_failed"

_LLM_VERDICT_SCORES = {
    "strong_match": 90.0,
    "worth_applying": 75.0,
    "stretch": 60.0,
    "unknown": 0.0,
    "poor_fit": 0.0,
}

_REQUIRED_PERSONAL_FIELD_KEYS = {
    "full_name",
    "first_name",
    "last_name",
    "email",
    "phone",
    "linkedin_url",
    "github_url",
    "current_location",
}


class AutonomousApplicationError(Exception):
    pass


def run_autonomous_apply(
    conn,
    config: AppConfig,
    *,
    skip_discover: bool = False,
    rerun: bool = False,
    limit: int | None = None,
    dry_run: bool = False,
    auto_submit_enabled: bool | None = None,
    headless: bool | None = None,
    timeout_ms: int = 30000,
    analyze_job: Callable[[Any, AppConfig, int], Any] | None = None,
    cached_job_analysis: Callable[[Any, AppConfig, int], Any | None] | None = None,
    draft_answers: Callable[[Any, AppConfig, int], Any] | None = None,
) -> dict[str, Any]:
    """Run the autonomous application workflow with conservative safety gates."""

    policy = _policy(config, auto_submit_enabled=auto_submit_enabled, headless=headless)
    daily_start = _local_day_start_iso(config)
    daily_submitted = ApplicationSubmissionAttemptRepo(conn).count_submitted_since(daily_start)
    remaining_cap = max(0, int(policy["daily_application_cap"]) - daily_submitted)
    requested_limit = int(limit or policy["daily_application_cap"])
    run_limit = max(0, min(requested_limit, remaining_cap))

    discovery_counts = None
    if not dry_run:
        discovery_counts = pipeline.run_all(conn, config, skip_discover=skip_discover, rerun=rerun)

    queue_payload = application_queue.prepare_queue(
        conn,
        config,
        limit=max(requested_limit * 4, int(policy["daily_application_cap"]) * 4, 8),
        min_score=float(policy["min_deterministic_score"]),
    )
    decisions_repo = AutonomousApplyDecisionRepo(conn)
    for skipped in queue_payload.get("skipped") or []:
        _record_prequeue_skip(conn, config, skipped, policy)

    applications: list[dict[str, Any]] = []
    counts = {
        "deep_analyzed": 0,
        "deep_analysis_cache_reused": 0,
        "new_deep_analyses": 0,
        "apply_slots_used": 0,
        "applied": 0,
        "ready_for_autofill": 0,
        "ready_for_submission": 0,
        "human_handoff": 0,
        "skipped_after_analysis": 0,
        "deferred_by_llm_cap": 0,
        "intelligence_failed": 0,
        "failed": 0,
    }

    if run_limit <= 0:
        return _summary(
            conn=conn,
            discovery_counts=discovery_counts,
            deterministic_queue=queue_payload,
            policy=policy,
            daily_submitted=daily_submitted,
            applications=applications,
            counts=counts,
            stopped_reason="daily_application_cap_reached" if remaining_cap <= 0 else "run_limit_zero",
        )

    for entry_payload in queue_payload.get("applications") or []:
        if counts["apply_slots_used"] >= run_limit:
            break
        entry = ApplicationQueueRepo(conn).get_by_application(int(entry_payload["application_id"]))
        if entry is None:
            continue
        decision = decide_application(
            conn,
            config,
            entry.as_dict(),
            policy=policy,
            daily_start=daily_start,
            analyze_job=analyze_job,
            cached_job_analysis=cached_job_analysis,
        )
        _count_llm_report(counts, decision)
        if decision.decision == AutonomousApplyDecisionValue.SKIP.value:
            stored = decisions_repo.create(decision)
            counts["skipped_after_analysis"] += 1
            applications.append({"decision": stored.as_dict(), "status": "skipped"})
            continue
        if decision.decision == AutonomousApplyDecisionValue.DEFERRED.value:
            stored = decisions_repo.create(decision)
            counts["deferred_by_llm_cap"] += 1
            applications.append(
                {
                    "decision": stored.as_dict(),
                    "status": "deferred",
                    "state_reason": "; ".join(stored.reasons[:3]) or "deferred",
                }
            )
            continue
        if decision.decision == AutonomousApplyDecisionValue.HUMAN_REVIEW_REQUIRED.value:
            stored = decisions_repo.create(decision)
            ApplicationQueueRepo(conn).update_status(
                entry.application_id,
                status=ApplicationQueueStatus.HANDOFF.value,
                handoff_reason="; ".join(stored.reasons[:3]) or "human review required",
                handoff_details={"autonomous_decision_id": stored.decision_id, "reasons": stored.reasons},
            )
            counts["human_handoff"] += 1
            applications.append(
                {
                    "decision": stored.as_dict(),
                    "status": AUTONOMOUS_STATUS_HUMAN_REVIEW_REQUIRED,
                    "state_reason": "; ".join(stored.reasons[:3]) or "human review required",
                }
            )
            continue
        if decision.decision == AutonomousApplyDecisionValue.INTELLIGENCE_FAILED.value:
            stored = decisions_repo.create(decision)
            counts["intelligence_failed"] += 1
            applications.append({"decision": stored.as_dict(), "status": AUTONOMOUS_STATUS_INTELLIGENCE_FAILED})
            continue

        stored = decisions_repo.create(decision)
        counts["apply_slots_used"] += 1
        if dry_run:
            counts["ready_for_autofill"] += 1
            applications.append(
                {
                    "decision": stored.as_dict(),
                    "status": AUTONOMOUS_STATUS_READY_FOR_AUTOFILL,
                    "state_reason": "policy approved; autofill/form validation not run",
                }
            )
            continue

        answer_draft_ids, answer_errors = _draft_application_answer_drafts(
            conn,
            config,
            int(entry.application_id),
            enabled=bool(policy["draft_answers"]),
            draft_answers=draft_answers,
        )
        stored = decisions_repo.update_artifacts(
            int(stored.decision_id),
            answer_draft_ids=answer_draft_ids,
            details={"answer_drafting_errors": answer_errors} if answer_errors else {},
        ) or stored

        plan = application_planner.plan_application(conn, config, entry.job_id)
        plan_blockers = _autonomous_plan_blockers(plan)
        if plan_blockers:
            stored = decisions_repo.update_artifacts(
                int(stored.decision_id),
                details={"plan_blockers": plan_blockers},
            ) or stored
            ApplicationQueueRepo(conn).update_status(
                entry.application_id,
                status=ApplicationQueueStatus.HANDOFF.value,
                handoff_reason="; ".join(plan_blockers[:3]),
                handoff_details={"autonomous_decision_id": stored.decision_id, "plan_blockers": plan_blockers},
            )
            counts["human_handoff"] += 1
            applications.append(
                {
                    "decision": stored.as_dict(),
                    "status": AUTONOMOUS_STATUS_HUMAN_REVIEW_REQUIRED,
                    "state_reason": "; ".join(plan_blockers[:3]),
                }
            )
            continue

        processed = application_queue.process_application(
            conn,
            config,
            entry.application_id,
            headless=bool(policy["headless"]),
            wait_for_review=False,
            timeout_ms=timeout_ms,
            auto_submit=False,
        )
        autofill = processed.get("autofill") or {}
        stored = decisions_repo.update_artifacts(
            int(stored.decision_id),
            autofill_run_id=autofill.get("autofill_run_id"),
            details={"autofill_status": autofill.get("status")},
        ) or stored

        if _autofill_requires_handoff(autofill):
            counts["human_handoff"] += 1
            applications.append(
                {
                    "decision": stored.as_dict(),
                    "status": AUTONOMOUS_STATUS_HUMAN_REVIEW_REQUIRED,
                    "state_reason": _runtime_handoff_reason(processed, autofill),
                    "handoff_reason": _runtime_handoff_reason(processed, autofill),
                    "autofill": autofill,
                }
            )
            continue
        if autofill.get("status") == AUTOFILL_STATUS_FAILED:
            counts["failed"] += 1
            applications.append({"decision": stored.as_dict(), "status": "failed", "autofill": autofill})
            continue

        attempt = application_submission.submit_application(
            conn,
            config,
            plan,
            autofill,
            decision_id=stored.decision_id,
            auto_submit_enabled=False,
        )
        stored = decisions_repo.update_artifacts(
            int(stored.decision_id),
            submission_attempt_id=attempt.attempt_id,
            details={"submission_status": attempt.status},
        ) or stored

        if attempt.status == AutonomousSubmissionStatus.SUBMITTED.value and attempt.submitted:
            counts["applied"] += 1
            status = "submitted"
            state_reason = attempt.confirmation or "submission confirmed"
        elif attempt.status in {
            AutonomousSubmissionStatus.BLOCKED.value,
            AutonomousSubmissionStatus.FAILED.value,
        }:
            counts["human_handoff"] += 1
            status = AUTONOMOUS_STATUS_HUMAN_REVIEW_REQUIRED
            state_reason = attempt.failure_reason or "submission blocked"
        else:
            counts["ready_for_submission"] += 1
            status = AUTONOMOUS_STATUS_READY_FOR_SUBMISSION
            state_reason = "explicit_submission_approval_required"
        applications.append(
            {
                "decision": stored.as_dict(),
                "status": status,
                "state_reason": state_reason,
                "autofill": autofill,
                "submission_attempt": attempt.as_dict(),
            }
        )

    return _summary(
        conn=conn,
        discovery_counts=discovery_counts,
        deterministic_queue=queue_payload,
        policy=policy,
        daily_submitted=daily_submitted,
        applications=applications,
        counts=counts,
    )


def decide_application(
    conn,
    config: AppConfig,
    entry: dict[str, Any],
    *,
    policy: dict[str, Any] | None = None,
    daily_start: str | None = None,
    analyze_job: Callable[[Any, AppConfig, int], Any] | None = None,
    cached_job_analysis: Callable[[Any, AppConfig, int], Any | None] | None = None,
) -> AutonomousApplyDecision:
    policy = policy or _policy(config)
    daily_start = daily_start or _local_day_start_iso(config)
    job_id = int(entry["job_id"])
    application_id = int(entry["application_id"]) if entry.get("application_id") is not None else None
    job = JobRepo(conn).row(job_id)
    reasons: list[str] = []
    details: dict[str, Any] = {}

    if job is None:
        return _decision(entry, policy, AutonomousApplyDecisionValue.SKIP.value, ["job_not_found"])

    app = ApplicationRepo(conn).get(application_id) if application_id is not None else None
    if app is not None and app["status"] != ApplicationStatus.TO_APPLY.value:
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.SKIP.value,
            [f"application_history_status:{app['status']}"],
            job=job,
        )

    if entry.get("ats") not in set(policy["allowed_ats"]):
        reasons.append(f"unsupported_ats:{entry.get('ats')}")
    if float(entry.get("priority_score") or 0.0) < float(policy["min_deterministic_score"]):
        reasons.append("below_policy_score")
    employment_reason = _employment_type_rejection_reason(job, policy)
    if employment_reason:
        reasons.append(employment_reason)
    if _job_age_days(job) is not None and _job_age_days(job) > int(policy["freshness_window_days"]):
        reasons.append("outside_freshness_window")
    if ApplicationSubmissionAttemptRepo(conn).count_submitted_for_company_since(
        company_normalized=str(job["company_normalized"] or ""),
        since=daily_start,
    ) >= int(policy["per_company_daily_cap"]):
        reasons.append("company_daily_cap_reached")
    if reasons:
        return _decision(entry, policy, AutonomousApplyDecisionValue.SKIP.value, reasons, job=job)

    if not bool(policy["use_llm_job_intelligence"]):
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.APPLY.value,
            ["deterministic_policy_approved"],
            job=job,
        )

    cached_report = _cached_job_intelligence_report(
        conn,
        config,
        job_id,
        cached_job_analysis=cached_job_analysis,
    )
    if cached_report is not None and getattr(cached_report, "ok", False):
        return _decision_from_llm_report(entry, policy, job, cached_report)

    if LlmCallRepo(conn).count_since(purpose="job_intelligence", since=daily_start) >= int(
        policy["max_deep_analysis_per_day"]
    ):
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.DEFERRED.value,
            ["llm_daily_analysis_cap_reached"],
            job=job,
        )

    try:
        report = (analyze_job or _analyze_job_intelligence)(conn, config, job_id)
    except Exception as exc:
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.INTELLIGENCE_FAILED.value,
            [f"llm_intelligence_unavailable:{type(exc).__name__}: {exc}"],
            job=job,
        )
    details["llm_report"] = _compact_llm_report(report)
    if getattr(report, "ok", False):
        return _decision_from_llm_report(entry, policy, job, report)

    status = str(getattr(report, "status", "failed"))
    errors = list(getattr(report, "errors", []) or [])
    budget_reason = _llm_budget_deferred_reason(errors)
    if budget_reason:
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.DEFERRED.value,
            [budget_reason],
            job=job,
            llm_artifact_id=getattr(report, "artifact_id", None),
            details={"llm_report": _compact_llm_report(report)},
        )
    if status == "blocked" and any("job_did_not_pass_deterministic_filters" in error for error in errors):
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.SKIP.value,
            ["deterministic_filter_blocked"],
            job=job,
            llm_artifact_id=getattr(report, "artifact_id", None),
            details=details,
        )
    if status == "blocked" and any("location_ineligible" in error for error in errors):
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.SKIP.value,
            ["location_ineligible"],
            job=job,
            llm_artifact_id=getattr(report, "artifact_id", None),
            details=details,
        )
    if status == "blocked" and any("poor_fit" in error for error in errors):
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.SKIP.value,
            ["poor_fit_resume"],
            job=job,
            llm_artifact_id=getattr(report, "artifact_id", None),
            details=details,
        )
    if status == "blocked" and any("deterministic_fit_blockers" in error for error in errors):
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.SKIP.value,
            ["deterministic_fit_blockers"],
            job=job,
            llm_artifact_id=getattr(report, "artifact_id", None),
            details=details,
        )
    return _decision(
        entry,
        policy,
        AutonomousApplyDecisionValue.INTELLIGENCE_FAILED.value,
        [f"llm_intelligence_failed:{status}", *errors[:3]],
        job=job,
        llm_artifact_id=getattr(report, "artifact_id", None),
        details=details,
    )


def _draft_application_answer_drafts(
    conn,
    config: AppConfig,
    application_id: int,
    *,
    enabled: bool,
    draft_answers: Callable[[Any, AppConfig, int], Any] | None = None,
) -> tuple[list[int], list[str]]:
    if not enabled:
        return [], []
    try:
        draft_set = (draft_answers or _draft_application_answers)(conn, config, application_id)
    except Exception as exc:
        return [], [f"answer_drafting_failed:{type(exc).__name__}: {exc}"]
    draft_ids: list[int] = []
    errors = list(getattr(draft_set, "errors", []) or [])
    for draft in getattr(draft_set, "drafts", []) or []:
        draft_id = getattr(draft, "draft_id", None)
        if draft_id is not None:
            draft_ids.append(int(draft_id))
    return draft_ids, errors


def _cached_job_intelligence_report(
    conn,
    config: AppConfig,
    job_id: int,
    *,
    cached_job_analysis: Callable[[Any, AppConfig, int], Any | None] | None,
):
    if cached_job_analysis is None:
        return None
    try:
        return cached_job_analysis(conn, config, job_id)
    except Exception:
        return None


def _decision_from_llm_report(entry: dict[str, Any], policy: dict[str, Any], job, report) -> AutonomousApplyDecision:
    details = {"llm_report": _compact_llm_report(report)}
    insight = report.insight
    verdict = insight.fit_verdict if insight else "unknown"
    llm_fit_score = _llm_fit_score(verdict)
    reasons: list[str] = []
    if verdict not in FIT_VERDICTS:
        reasons.append("llm_invalid_fit_verdict")
    if verdict not in set(policy["allowed_llm_fit_verdicts"]):
        reasons.append(f"llm_fit_not_allowed:{verdict}")
    if llm_fit_score < float(policy["min_llm_fit_score"]):
        reasons.append("below_llm_fit_threshold")
    if reasons:
        return _decision(
            entry,
            policy,
            AutonomousApplyDecisionValue.SKIP.value,
            reasons,
            job=job,
            llm_artifact_id=report.artifact_id,
            llm_fit_verdict=verdict,
            llm_fit_score=llm_fit_score,
            evidence_refs=report.insight.candidate_match_evidence_refs if report.insight else [],
            details=details,
        )
    return _decision(
        entry,
        policy,
        AutonomousApplyDecisionValue.APPLY.value,
        ["policy_approved"],
        job=job,
        llm_artifact_id=report.artifact_id,
        llm_fit_verdict=verdict,
        llm_fit_score=llm_fit_score,
        evidence_refs=report.insight.candidate_match_evidence_refs if report.insight else [],
        details=details,
    )


def _llm_budget_deferred_reason(errors: list[str]) -> str | None:
    text = " ".join(str(error) for error in errors).lower()
    if "monthly cap" in text:
        return "llm_monthly_budget_reached"
    if "daily cap" in text:
        return "llm_budget_unavailable"
    if "per-call cap" in text or "budget" in text:
        return "llm_budget_unavailable"
    return None


def _count_llm_report(counts: dict[str, int], decision: AutonomousApplyDecision) -> None:
    report = (decision.details or {}).get("llm_report") or {}
    if not report.get("status"):
        return
    if report.get("from_cache"):
        counts["deep_analysis_cache_reused"] += 1
    elif _llm_report_consumed_new_analysis(report):
        counts["new_deep_analyses"] += 1
    else:
        return
    counts["deep_analyzed"] = counts["deep_analysis_cache_reused"] + counts["new_deep_analyses"]


def _llm_report_consumed_new_analysis(report: dict[str, Any]) -> bool:
    status = str(report.get("status") or "")
    if status in {"valid", "invalid"}:
        return True
    errors = " ".join(str(error) for error in report.get("errors") or [])
    return "LLMParseError" in errors or "LLMInvocationError" in errors


def _autonomous_plan_blockers(plan: dict[str, Any]) -> list[str]:
    blockers = [str(item) for item in plan.get("blockers") or []]
    for field in plan.get("unanswered_fields") or []:
        if field.get("kind") == "candidate_field" and field.get("key") in _REQUIRED_PERSONAL_FIELD_KEYS:
            blockers.append(f"missing_required_personal_fact:{field.get('key')}")
        elif field.get("human_review_required") and _unanswered_field_requires_handoff(field):
            blockers.append(f"human_review_required:{field.get('key')}")
    for field in plan.get("sensitive_fields") or []:
        if _sensitive_field_requires_handoff(field):
            blockers.append(f"sensitive_field_requires_review:{field.get('question_key') or field.get('key')}")
    pending = ((plan.get("answer_drafts") or {}).get("pending") or [])
    for draft in pending:
        if draft.get("validation_status") == "valid" and draft.get("autofill_safe"):
            blockers.append(f"pending_answer_review:{draft.get('draft_id')}")
    return _dedupe(blockers)


def _autofill_requires_handoff(result: dict[str, Any]) -> bool:
    if result.get("status") == AUTOFILL_STATUS_VERIFICATION_FAILED:
        return True
    if result.get("status") == AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED:
        return True
    return bool(
        result.get("human_intervention_required")
        or result.get("unresolved_fields")
        or result.get("sensitive_fields")
        or result.get("blockers")
    )


def _runtime_handoff_reason(processed: dict[str, Any], autofill: dict[str, Any]) -> str:
    if processed.get("handoff_reason"):
        return str(processed["handoff_reason"])
    reasons: list[str] = []
    errors = [str(item) for item in autofill.get("errors") or []]
    blockers = [str(item) for item in autofill.get("blockers") or []]
    lowered = " ".join([*errors, *blockers]).lower()
    if "captcha" in lowered or "bot" in lowered:
        reasons.append("captcha_required")
    if "mfa" in lowered or "login" in lowered or "sign in" in lowered:
        reasons.append("login_required")
    if "verification" in lowered:
        reasons.append("verification_failed")
    if autofill.get("status") == AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED:
        reasons.append("submission_success_observed_record_manually")
    if autofill.get("sensitive_fields"):
        reasons.append("sensitive_answer_required")
    if autofill.get("unresolved_fields"):
        reasons.append("unsupported_required_field")
    reasons.extend(errors)
    reasons.extend(blockers)
    return "; ".join(_dedupe(reasons[:5])) or "human review required"


def _unanswered_field_requires_handoff(field: dict[str, Any]) -> bool:
    if field.get("required") is True or field.get("is_required") is True:
        return True
    source = str(field.get("source") or field.get("detected_from") or "").strip().lower()
    return source in {"autofill", "ats", "ats_form", "detected_form", "browser"}


def _record_prequeue_skip(conn, config: AppConfig, skipped: dict[str, Any], policy: dict[str, Any]) -> None:
    job_id = skipped.get("job_id")
    if job_id is None:
        return
    latest = AutonomousApplyDecisionRepo(conn).latest_for_job(int(job_id))
    if latest is not None and latest.reasons == [f"deterministic_gate:{skipped.get('reason')}"]:
        return
    AutonomousApplyDecisionRepo(conn).create(
        AutonomousApplyDecision(
            job_id=int(job_id),
            decision=AutonomousApplyDecisionValue.SKIP.value,
            reasons=[f"deterministic_gate:{skipped.get('reason')}"],
            ats=None,
            deterministic_score=float(skipped.get("score") or 0.0),
            policy_snapshot=policy,
            details={"queue_skip": skipped},
        )
    )
    Audit(conn).entity(
        "autonomous_agent",
        "autonomous_application_skipped",
        "job",
        int(job_id),
        reason=skipped.get("reason"),
    )


def _decision(
    entry: dict[str, Any],
    policy: dict[str, Any],
    decision: str,
    reasons: list[str],
    *,
    job=None,
    llm_artifact_id: int | None = None,
    llm_fit_verdict: str | None = None,
    llm_fit_score: float | None = None,
    evidence_refs: list[str] | None = None,
    details: dict[str, Any] | None = None,
) -> AutonomousApplyDecision:
    enriched_details = dict(details or {})
    if job is not None:
        enriched_details.setdefault("company", job["company_name_raw"])
        enriched_details.setdefault("role", job["title"])
    return AutonomousApplyDecision(
        job_id=int(entry["job_id"]),
        application_id=int(entry["application_id"]) if entry.get("application_id") is not None else None,
        queue_id=int(entry["queue_id"]) if entry.get("queue_id") is not None else None,
        decision=decision,
        reasons=_dedupe(reasons),
        ats=entry.get("ats"),
        deterministic_score=float(entry.get("priority_score") or 0.0),
        llm_artifact_id=llm_artifact_id,
        llm_fit_verdict=llm_fit_verdict,
        llm_fit_score=llm_fit_score,
        resume_variant_id=entry.get("resume_variant_id"),
        resume_source=entry.get("resume_source"),
        policy_snapshot=policy,
        evidence_refs=_dedupe(evidence_refs or []),
        details=enriched_details,
    )


def _compact_llm_report(report) -> dict[str, Any]:
    payload = report.as_dict() if hasattr(report, "as_dict") else _safe_dict(report)
    insight = payload.get("insight") or {}
    return {
        "artifact_id": payload.get("artifact_id"),
        "status": payload.get("status"),
        "provider": payload.get("provider"),
        "model": payload.get("model"),
        "from_cache": payload.get("from_cache"),
        "cost_inr": payload.get("cost_inr"),
        "fit_verdict": insight.get("fit_verdict"),
        "gaps": insight.get("gaps") or [],
        "errors": payload.get("errors") or [],
        "validation_errors": payload.get("validation_errors") or [],
    }


def _summary(
    *,
    conn,
    discovery_counts,
    deterministic_queue: dict[str, Any],
    policy: dict[str, Any],
    daily_submitted: int,
    applications: list[dict[str, Any]],
    counts: dict[str, int],
    stopped_reason: str | None = None,
) -> dict[str, Any]:
    discovery = discovery_counts.as_dict() if hasattr(discovery_counts, "as_dict") else None
    deterministic_totals = _deterministic_totals(conn)
    return {
        "discovery": discovery,
        "funnel": {
            "discovered": deterministic_totals["discovered"],
            "eligible_after_hard_filters": deterministic_totals["eligible_after_hard_filters"],
            "ranked": deterministic_totals["ranked"],
            "queue_actionable_candidates": deterministic_queue.get("queue_count", 0),
            "deep_analyzed": counts["deep_analyzed"],
            "deep_analysis_cache_reused": counts["deep_analysis_cache_reused"],
            "new_deep_analyses": counts["new_deep_analyses"],
            "policy_apply": counts.get("apply_slots_used", 0),
            "policy_skip": counts["skipped_after_analysis"],
            "ready_for_autofill": counts["ready_for_autofill"],
            "ready_for_submission": counts["ready_for_submission"],
            "human_handoff": counts["human_handoff"],
            "submitted": counts["applied"],
            "deferred_by_llm_cap": counts["deferred_by_llm_cap"],
            "intelligence_failed": counts["intelligence_failed"],
            "failed": counts["failed"],
        },
        "deterministic_queue_count": deterministic_queue.get("queue_count", 0),
        "deterministic_queue_created_or_refreshed": deterministic_queue.get("created_or_refreshed", 0),
        "deterministic_skipped": deterministic_queue.get("skipped") or [],
        "deep_analyzed": counts["deep_analyzed"],
        "deep_analysis_cache_reused": counts["deep_analysis_cache_reused"],
        "new_deep_analyses": counts["new_deep_analyses"],
        "apply_slots_used": counts.get("apply_slots_used", 0),
        "applied": counts["applied"],
        "ready_for_autofill": counts["ready_for_autofill"],
        "ready_for_submission": counts["ready_for_submission"],
        "ready_for_review": counts["ready_for_submission"],
        "human_handoff": counts["human_handoff"],
        "skipped_after_analysis": counts["skipped_after_analysis"],
        "deferred_by_llm_cap": counts["deferred_by_llm_cap"],
        "intelligence_failed": counts["intelligence_failed"],
        "failed": counts["failed"],
        "daily_submitted_before_run": daily_submitted,
        "daily_application_cap": policy["daily_application_cap"],
        "auto_submit_enabled": policy["auto_submit_enabled"],
        "submission_approval_required": policy.get("require_submission_approval", True),
        "auto_approve_answer_drafts": policy.get("auto_approve_answer_drafts", False),
        "applications": applications,
        "stopped_reason": stopped_reason,
    }


def _policy(
    config: AppConfig,
    *,
    auto_submit_enabled: bool | None = None,
    headless: bool | None = None,
) -> dict[str, Any]:
    settings = config.settings.autonomous_apply
    payload = settings.model_dump()
    if auto_submit_enabled is not None:
        payload["auto_submit_enabled"] = bool(auto_submit_enabled)
    if headless is not None:
        payload["headless"] = bool(headless)
    if payload.get("require_submission_approval", True):
        payload["auto_submit_enabled"] = False
        payload["auto_approve_answer_drafts"] = False
    payload["allowed_llm_fit_verdicts"] = [
        str(item) for item in payload.get("allowed_llm_fit_verdicts", []) if str(item) in FIT_VERDICTS
    ]
    payload["allowed_employment_types"] = [
        _normalize_employment_type(item) for item in payload.get("allowed_employment_types", [])
    ]
    payload["excluded_employment_types"] = [
        _normalize_employment_type(item) for item in payload.get("excluded_employment_types", [])
    ]
    return payload


def _employment_type_rejection_reason(job, policy: dict[str, Any]) -> str | None:
    employment_type = _normalize_employment_type(job["employment_type"])
    if employment_type in set(policy.get("excluded_employment_types") or []):
        return f"employment_type_not_allowed:{employment_type}"
    allowed = set(policy.get("allowed_employment_types") or [])
    if employment_type in allowed:
        return None
    if employment_type == "unknown":
        return None
    return f"employment_type_not_allowed:{employment_type}"


def _normalize_employment_type(value: Any) -> str:
    item = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if item in {"", "none", "null", "-", "n/a", "na"}:
        return "unknown"
    equivalents = {
        "fulltime": "full_time",
        "full_time": "full_time",
        "full-time": "full_time",
        "full": "full_time",
        "permanent": "permanent",
        "regular": "permanent",
        "contractor": "contract",
        "freelance": "freelance",
        "temporary": "temporary",
        "temp": "temporary",
        "parttime": "part_time",
        "part_time": "part_time",
        "intern": "internship",
        "internship": "internship",
    }
    return equivalents.get(item, item)


def _sensitive_field_requires_handoff(field: dict[str, Any]) -> bool:
    if field.get("required") is True or field.get("is_required") is True:
        return True
    source = str(field.get("source") or field.get("detected_from") or "").strip().lower()
    if source in {"autofill", "ats", "ats_form", "detected_form", "browser"}:
        return True
    status = str(field.get("status") or "").strip().lower()
    return status in {"required", "required_review", "unresolved_required", "unresolved_required_review"}


def _deterministic_totals(conn) -> dict[str, int]:
    return {
        "discovered": int(JobRepo(conn).count()),
        "eligible_after_hard_filters": len(FilterRepo(conn).passed_job_ids()),
        "ranked": ScoreRepo(conn).count(stage="rank"),
    }


def _llm_fit_score(verdict: str | None) -> float:
    return _LLM_VERDICT_SCORES.get(str(verdict or "unknown"), 0.0)


def _job_age_days(job) -> int | None:
    created = job["first_seen_at"]
    if not created:
        return None
    try:
        seen = datetime.fromisoformat(str(created))
    except ValueError:
        return None
    if seen.tzinfo is None:
        seen = seen.replace(tzinfo=timezone.utc)
    return max(0, (datetime.now(timezone.utc) - seen.astimezone(timezone.utc)).days)


def _local_day_start_iso(config: AppConfig) -> str:
    try:
        tz = ZoneInfo(config.settings.timezone)
    except Exception:
        tz = timezone.utc
    today = datetime.now(tz).date()
    return datetime.combine(today, time.min, tzinfo=tz).astimezone(timezone.utc).isoformat()


def _analyze_job_intelligence(conn, config, job_id: int):
    raise AutonomousApplicationError("llm_orchestrator_not_configured")


def _draft_application_answers(conn, config, application_id: int):
    raise AutonomousApplicationError("answer_drafting_orchestrator_not_configured")


def _safe_dict(value: Any) -> dict[str, Any]:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return value
    return {}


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

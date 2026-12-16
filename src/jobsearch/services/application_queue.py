"""Application queue and human handoff workflow."""

from __future__ import annotations

import json
import re
from typing import Any

from ..config.loader import AppConfig
from ..domain.application_queue import (
    ApplicationQueueEntry,
    ApplicationQueueStatus,
    QUEUE_FINAL_STATUSES,
)
from ..domain.extract import YoeAnalysis, YoeVerdict, extract_yoe
from ..domain.models import ApplicationStatus
from ..domain.normalize import normalize_title
from ..persistence.repositories import (
    ApplicationQueueRepo,
    ApplicationRepo,
)
from ..domain.taxonomy import TitleAnalysis, TitleTier, classify_title
from . import application_autofill, application_planner, ledger
from .audit import Audit
from .autofill import (
    ATS_ASHBY,
    ATS_GREENHOUSE,
    ATS_LEVER,
    ATS_UNSUPPORTED,
    AUTOFILL_STATUS_FAILED,
    AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED,
    AUTOFILL_STATUS_UNSUPPORTED_ATS,
    AUTOFILL_STATUS_VERIFICATION_FAILED,
    detect_ats,
)


SUPPORTED_QUEUE_ATS = {ATS_GREENHOUSE, ATS_LEVER, ATS_ASHBY}
QUEUE_RESULT_STATUSES = {"submitted", "skipped", "blocked", "failed"}
QUEUE_TARGET_TITLE_TIERS = {
    TitleTier.CORE_SWE.value,
    TitleTier.STACK.value,
    TitleTier.AI.value,
}
QUEUE_ADJACENT_ENGINEERING_TIERS = {TitleTier.ADJACENT.value}
QUEUE_NON_TARGET_ROLE_PATTERNS = [
    r"\bonboarding specialist\b",
    r"\bcustomer success\b",
    r"\bcustomer support\b",
    r"\bcustomer operations\b",
    r"\bsupport engineer\b",
    r"\btechnical support\b",
    r"\bsolutions? consultant\b",
    r"\bsolutions? specialist\b",
    r"\bsales engineer\b",
    r"\bsales development\b",
    r"\brecruit(?:er|ing)\b",
    r"\btalent acquisition\b",
    r"\bsourcer\b",
    r"\bmarketing\b",
    r"\bproduct management\b",
    r"\bproduct manager\b",
    r"\boperations\b",
    r"\badmin(?:istration)?\b",
    r"\bfinance\b",
    r"\baccounting\b",
]
QUEUE_GENERIC_NON_ENGINEERING_PATTERNS = [
    r"\banalyst\b",
    r"\bspecialist\b",
    r"\bcoordinator\b",
    r"\bassociate\b",
    r"\brepresentative\b",
]
QUEUE_ENGINEERING_ANCHOR_RE = re.compile(
    r"\b(engineer|developer|software|sde|backend|back end|frontend|front end|full stack|sdk|platform|infrastructure|ml|ai|llm)\b",
    re.I,
)
INTERMEDIATE_TITLE_RE = re.compile(r"\bintermediate\b", re.I)


class ApplicationQueueError(Exception):
    pass


def prepare_queue(
    conn,
    config: AppConfig,
    *,
    limit: int = 8,
    min_score: float | None = None,
) -> dict[str, Any]:
    """Create or refresh queue entries from existing deterministic ranking."""
    repo = ApplicationQueueRepo(conn)
    queue_min_score = _queue_min_score(config, min_score)
    candidates = repo.candidate_jobs(limit=max(limit * 10, limit + 20, 50), min_score=0.0)
    enqueued: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for row in candidates:
        if len(enqueued) >= limit:
            break
        job_id = int(row["job_id"])
        ats = detect_ats(row["apply_url"] or "")
        pre_plan_blockers, admission = _queue_admission_blockers(row, config, ats, queue_min_score)
        if pre_plan_blockers:
            reason = "; ".join(pre_plan_blockers)
            repo.mark_not_actionable(job_id, reason=reason, details={"admission": admission})
            skipped.append(_skip(row, reason))
            continue
        try:
            plan = application_planner.plan_application(conn, config, job_id)
        except application_planner.ApplicationPlannerError as exc:
            skipped.append(_skip(row, f"plan_failed:{exc}"))
            continue
        blockers = _queue_actionability_blockers(plan, ats)
        if blockers:
            reason = "; ".join(blockers)
            repo.mark_not_actionable(job_id, reason=reason, details={"admission": admission})
            skipped.append(_skip(row, reason))
            continue
        components = _loads(row["components"], {})
        entry = ApplicationQueueEntry(
            application_id=int(plan["application_id"]),
            job_id=job_id,
            ats=ats,
            status=ApplicationQueueStatus.READY.value,
            priority_score=float(row["score"] or 0),
            rank_score=float(row["score"] or 0),
            fit_score=_component_score(components, "fit", "semantic", "skills"),
            freshness_score=_component_score(components, "freshness"),
            company=str(row["company_name_raw"] or plan.get("company") or ""),
            role=str(row["title"] or plan.get("role") or ""),
            application_url=str(row["apply_url"] or plan.get("application_url") or ""),
            resume_variant_id=plan.get("resume_id"),
            resume_source=str(plan.get("selected_resume_source") or "deterministic"),
            resume_path=plan.get("resume_path"),
            handoff_details={
                "plan_review_required": bool(plan.get("review_required")),
                "unanswered_count": len(plan.get("unanswered_fields") or []),
                "sensitive_count": len(plan.get("sensitive_fields") or []),
                "admission": admission,
            },
        )
        stored = repo.upsert_ready(entry)
        if stored is not None:
            enqueued.append(stored.as_dict())

    queue = list_queue(conn, limit=max(limit, len(enqueued), 1))
    payload = {
        "queue_count": len(queue["applications"]),
        "created_or_refreshed": len(enqueued),
        "queue_min_score": queue_min_score,
        "applications": queue["applications"],
        "skipped": skipped,
    }
    Audit(conn).human(
        "application_queue_prepared",
        "application_queue",
        None,
        queued=len(enqueued),
        skipped=len(skipped),
        limit=limit,
        min_score=min_score,
        queue_min_score=queue_min_score,
    )
    return payload


def list_queue(
    conn,
    *,
    status: str | None = None,
    include_final: bool = False,
    limit: int = 50,
) -> dict[str, Any]:
    entries = ApplicationQueueRepo(conn).list(status=status, include_final=include_final, limit=limit)
    return {
        "queue_count": len(entries),
        "applications": [entry.as_dict() for entry in entries],
    }


def run_queue(
    conn,
    config: AppConfig,
    *,
    max_applications: int = 1,
    headless: bool = False,
    wait_for_review: bool = True,
    timeout_ms: int = 30000,
    auto_submit: bool = False,
) -> dict[str, Any]:
    repo = ApplicationQueueRepo(conn)
    processed: list[dict[str, Any]] = []
    for _ in range(max(1, max_applications)):
        entry = repo.next_ready()
        if entry is None:
            break
        processed.append(
            process_application(
                conn,
                config,
                entry.application_id,
                headless=headless,
                wait_for_review=wait_for_review,
                timeout_ms=timeout_ms,
                auto_submit=auto_submit,
            )
        )
        if wait_for_review:
            break
    return {
        "processed_count": len(processed),
        "processed": processed,
        "remaining": list_queue(conn, limit=50)["applications"],
    }


def process_application(
    conn,
    config: AppConfig,
    application_id: int,
    *,
    headless: bool = False,
    wait_for_review: bool = True,
    timeout_ms: int = 30000,
    auto_submit: bool = False,
) -> dict[str, Any]:
    repo = ApplicationQueueRepo(conn)
    entry = repo.get_by_application(application_id)
    if entry is None:
        entry = _queue_existing_plan(conn, application_id)
    if entry.status in QUEUE_FINAL_STATUSES:
        raise ApplicationQueueError(f"application {application_id} is already final: {entry.status}")

    repo.update_status(application_id, status=ApplicationQueueStatus.RUNNING.value)
    result = application_autofill.run_attended_autofill(
        conn,
        config,
        application_id,
        headless=headless,
        wait_for_review=wait_for_review,
        timeout_ms=timeout_ms,
        auto_submit=False,
    )
    status, handoff_reason, handoff_details = _status_from_autofill(result)
    updated = repo.update_status(
        application_id,
        status=status,
        last_autofill_run_id=result.get("autofill_run_id"),
        handoff_reason=handoff_reason,
        handoff_details=handoff_details,
    )
    Audit(conn).human(
        "application_queue_processed",
        "application",
        application_id,
        job_id=entry.job_id,
        ats=entry.ats,
        queue_status=status,
        handoff_reason=handoff_reason,
        autofill_run_id=result.get("autofill_run_id"),
        submitted=False,
    )
    return {
        "application": updated.as_dict() if updated else None,
        "autofill": result,
        "handoff_required": status == ApplicationQueueStatus.HANDOFF.value,
        "handoff_reason": handoff_reason,
        "handoff_details": handoff_details,
    }


def continue_application(
    conn,
    config: AppConfig,
    application_id: int,
    *,
    headless: bool = False,
    wait_for_review: bool = True,
    timeout_ms: int = 30000,
    auto_submit: bool = False,
) -> dict[str, Any]:
    entry = ApplicationQueueRepo(conn).get_by_application(application_id)
    if entry is None:
        raise ApplicationQueueError(f"application {application_id} is not in the queue")
    return process_application(
        conn,
        config,
        application_id,
        headless=headless,
        wait_for_review=wait_for_review,
        timeout_ms=timeout_ms,
        auto_submit=auto_submit,
    )


def record_queue_result(
    conn,
    application_id: int,
    final_status: str,
    *,
    note: str | None = None,
) -> dict[str, Any]:
    final_status = (final_status or "").strip().lower()
    if final_status not in QUEUE_RESULT_STATUSES:
        raise ApplicationQueueError(
            f"final status must be one of {sorted(QUEUE_RESULT_STATUSES)}"
        )
    repo = ApplicationQueueRepo(conn)
    entry = repo.get_by_application(application_id)
    if entry is None:
        raise ApplicationQueueError(f"application {application_id} is not in the queue")

    if final_status == ApplicationQueueStatus.SUBMITTED.value:
        _record_human_submitted(conn, entry, note=note)
    _record_queue_event(conn, application_id, final_status, note=note)

    updated = repo.update_status(
        application_id,
        status=final_status,
        handoff_reason=None,
        handoff_details={},
        final_status=final_status,
        final_note=note,
        completed=True,
    )
    Audit(conn).human(
        "application_queue_final_status",
        "application",
        application_id,
        job_id=entry.job_id,
        ats=entry.ats,
        final_status=final_status,
        note=note,
        submitted=(final_status == ApplicationQueueStatus.SUBMITTED.value),
    )
    return updated.as_dict() if updated else {}


def _queue_existing_plan(conn, application_id: int) -> ApplicationQueueEntry:
    plan = application_planner.get_application_plan(conn, application_id)
    ats = detect_ats(plan.get("application_url") or "")
    blockers = _queue_actionability_blockers(plan, ats)
    if blockers:
        raise ApplicationQueueError("; ".join(blockers))
    entry = ApplicationQueueEntry(
        application_id=int(application_id),
        job_id=int(plan["job_id"]),
        ats=ats,
        status=ApplicationQueueStatus.READY.value,
        priority_score=0.0,
        rank_score=0.0,
        fit_score=None,
        freshness_score=None,
        company=str(plan.get("company") or ""),
        role=str(plan.get("role") or ""),
        application_url=str(plan.get("application_url") or ""),
        resume_variant_id=plan.get("resume_id"),
        resume_source=str(plan.get("selected_resume_source") or "deterministic"),
        resume_path=plan.get("resume_path"),
    )
    stored = ApplicationQueueRepo(conn).upsert_ready(entry)
    if stored is None:
        raise ApplicationQueueError(f"could not queue application {application_id}")
    return stored


def _queue_actionability_blockers(plan: dict[str, Any], ats: str) -> list[str]:
    blockers = [_plan_blocker_code(str(item)) for item in (plan.get("blockers") or []) if item]
    if not plan.get("application_url"):
        blockers.append("missing_application_url")
    if ats == ATS_UNSUPPORTED or ats not in SUPPORTED_QUEUE_ATS:
        blockers.append(f"unsupported_ats:{ats}")
    if plan.get("resume_page_validation_status") != "valid":
        blockers.append(f"invalid_resume: page_validation_status={plan.get('resume_page_validation_status')}")
    if plan.get("resume_page_count") != 1:
        blockers.append(f"invalid_resume: expected page_count=1, got {plan.get('resume_page_count')}")
    if not plan.get("resume_path"):
        blockers.append("invalid_resume: missing resume_path")
    return _dedupe(blockers)


def _queue_min_score(config: AppConfig, override: float | None) -> float:
    if override is not None:
        return float(override)
    return float(getattr(config.settings.application_queue, "min_score", 60.0))


def _queue_admission_blockers(
    row,
    config: AppConfig,
    ats: str,
    queue_min_score: float,
) -> tuple[list[str], dict[str, Any]]:
    title_analysis = classify_title(normalize_title(row["title"] or ""))
    yoe_analysis = extract_yoe(row["description_text"] or "")
    blockers: list[str] = []
    warnings: list[str] = []

    score = float(row["score"] or 0)
    if score < queue_min_score:
        blockers.append("below_queue_threshold")

    if ats == ATS_UNSUPPORTED or ats not in SUPPORTED_QUEUE_ATS:
        blockers.append("unsupported_ats")

    role_blocker = _queue_role_blocker(str(row["title"] or ""), title_analysis, config)
    if role_blocker:
        blockers.append(role_blocker)

    experience_blockers, experience_warnings = _queue_experience_gate(
        str(row["title"] or ""),
        title_analysis,
        yoe_analysis,
        config,
    )
    blockers.extend(experience_blockers)
    warnings.extend(experience_warnings)

    admission = _admission_signal(
        row,
        ats,
        queue_min_score,
        title_analysis,
        yoe_analysis,
        blockers,
        warnings,
    )
    return _dedupe(blockers), admission


def _queue_role_blocker(title: str, title_analysis: TitleAnalysis, config: AppConfig) -> str | None:
    normalized = normalize_title(title)
    if _explicitly_allowed_non_target_role(normalized, config):
        return None
    if title_analysis.tier == TitleTier.EXCLUDED:
        return "non_target_role"
    if _matches_non_target_queue_role(normalized):
        return "non_target_role"
    allowed = set(QUEUE_TARGET_TITLE_TIERS)
    if config.settings.application_queue.allow_adjacent_engineering_roles:
        allowed.update(QUEUE_ADJACENT_ENGINEERING_TIERS)
    if title_analysis.tier.value not in allowed:
        return "non_target_role"
    return None


def _queue_experience_gate(
    title: str,
    title_analysis: TitleAnalysis,
    yoe_analysis: YoeAnalysis,
    config: AppConfig,
) -> tuple[list[str], list[str]]:
    if config.profile.experience_stage != "early_career":
        return [], []
    blockers: list[str] = []
    warnings: list[str] = []
    if title_analysis.is_senior:
        blockers.append("seniority_ineligible")
    if yoe_analysis.verdict == YoeVerdict.HARD_HIGH:
        blockers.append("experience_ineligible")
    if INTERMEDIATE_TITLE_RE.search(title or ""):
        if yoe_analysis.verdict == YoeVerdict.UNKNOWN:
            blockers.append("experience_evidence_required")
        else:
            warnings.append("intermediate_title_with_explicit_yoe")
    if yoe_analysis.verdict == YoeVerdict.PENALTY:
        warnings.append("stretch_experience_requirement")
    elif yoe_analysis.verdict == YoeVerdict.UNKNOWN:
        warnings.append("experience_requirement_unknown")
    return _dedupe(blockers), _dedupe(warnings)


def _explicitly_allowed_non_target_role(normalized_title: str, config: AppConfig) -> bool:
    for pattern in config.profile.allow_non_target_queue_role_patterns:
        if pattern and re.search(pattern, normalized_title, re.I):
            return True
    return False


def _matches_non_target_queue_role(normalized_title: str) -> bool:
    if any(re.search(pattern, normalized_title, re.I) for pattern in QUEUE_NON_TARGET_ROLE_PATTERNS):
        return True
    if QUEUE_ENGINEERING_ANCHOR_RE.search(normalized_title):
        return False
    return any(re.search(pattern, normalized_title, re.I) for pattern in QUEUE_GENERIC_NON_ENGINEERING_PATTERNS)


def _admission_signal(
    row,
    ats: str,
    queue_min_score: float,
    title_analysis: TitleAnalysis,
    yoe_analysis: YoeAnalysis,
    blockers: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    return {
        "queue_min_score": queue_min_score,
        "score": float(row["score"] or 0),
        "ats": ats,
        "title_tier": title_analysis.tier.value,
        "title_pattern": title_analysis.matched_pattern,
        "seniority_token": title_analysis.seniority_token,
        "level_token": title_analysis.level_token,
        "yoe": yoe_analysis.as_signal(),
        "blockers": _dedupe(blockers),
        "warnings": _dedupe(warnings),
    }


def _plan_blocker_code(blocker: str) -> str:
    text = blocker.lower()
    if "poor_fit_resume_decision" in text:
        return "poor_fit_resume"
    if "application_already_recorded" in text:
        return "application_already_recorded"
    if "missing_application_url" in text:
        return "missing_application_url"
    if "invalid_resume" in text:
        return "invalid_resume"
    if "resume_unavailable" in text:
        return "resume_unavailable"
    return blocker


def _status_from_autofill(result: dict[str, Any]) -> tuple[str, str | None, dict[str, Any]]:
    details = {
        "errors": result.get("errors") or [],
        "blockers": result.get("blockers") or [],
        "unresolved_fields": result.get("unresolved_fields") or [],
        "sensitive_fields": result.get("sensitive_fields") or [],
        "autofill_status": result.get("status"),
        "submitted": False,
    }
    if result.get("submitted"):
        details["errors"].append("autofill_submit_violation")
        return ApplicationQueueStatus.FAILED.value, "autofill attempted to report submission", details
    reason = _handoff_reason(details)
    if result.get("status") == AUTOFILL_STATUS_UNSUPPORTED_ATS:
        return ApplicationQueueStatus.BLOCKED.value, reason or "unsupported ATS", details
    if result.get("status") == AUTOFILL_STATUS_VERIFICATION_FAILED:
        details["manual_fallback_url"] = result.get("manual_fallback_url") or result.get("url")
        return (
            ApplicationQueueStatus.VERIFICATION_FAILED.value,
            "Lever verification failed. Application was not submitted.",
            details,
        )
    if result.get("status") == AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED:
        return (
            ApplicationQueueStatus.READY_FOR_REVIEW.value,
            "submission success observed; record submitted manually",
            details,
        )
    if result.get("status") == AUTOFILL_STATUS_FAILED:
        return ApplicationQueueStatus.FAILED.value, reason or "autofill failed", details
    if result.get("human_intervention_required") or reason:
        return ApplicationQueueStatus.HANDOFF.value, reason or "human review required", details
    return ApplicationQueueStatus.READY_FOR_REVIEW.value, "final human review before submission", details


def _handoff_reason(details: dict[str, Any]) -> str | None:
    errors = [str(item) for item in details.get("errors") or []]
    blockers = [str(item) for item in details.get("blockers") or []]
    lowered = " ".join([*errors, *blockers]).lower()
    if "captcha" in lowered or "bot" in lowered:
        return "CAPTCHA or bot-check requires manual action"
    if "verification_failed" in lowered or "error verifying your application" in lowered:
        return "Lever verification failed. Application was not submitted."
    if "mfa" in lowered or "multi-factor" in lowered or "login" in lowered or "sign in" in lowered:
        return "login or MFA requires manual action"
    if details.get("sensitive_fields"):
        return "sensitive or legal fields require human review"
    if details.get("unresolved_fields"):
        return "unsupported or unanswered fields require human input"
    if errors or blockers:
        return "; ".join([*errors, *blockers])[:300]
    return None


def _record_human_submitted(conn, entry: ApplicationQueueEntry, *, note: str | None) -> None:
    app = ApplicationRepo(conn).get(entry.application_id)
    if app is not None and app["status"] == ApplicationStatus.APPLIED.value:
        return
    if app is not None and app["status"] != ApplicationStatus.TO_APPLY.value:
        raise ApplicationQueueError(f"application is not submit-ready: status={app['status']}")
    ledger.mark_applied(conn, entry.job_id, channel=entry.ats, notes=note or "submitted from application queue")


def _record_queue_event(conn, application_id: int, final_status: str, *, note: str | None) -> None:
    app_repo = ApplicationRepo(conn)
    app = app_repo.get(application_id)
    app_repo.add_event(
        application_id,
        app["status"] if app is not None else None,
        final_status,
        note or "application queue final status",
    )


def _skip(row, reason: str) -> dict[str, Any]:
    return {
        "job_id": int(row["job_id"]),
        "company": row["company_name_raw"],
        "role": row["title"],
        "application_url": row["apply_url"],
        "score": float(row["score"] or 0),
        "reason": reason,
    }


def _loads(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return fallback


def _component_score(components: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = components.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _dedupe(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value or value in seen:
            continue
        out.append(value)
        seen.add(value)
    return out

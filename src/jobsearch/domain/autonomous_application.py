"""Autonomous application policy domain primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class AutonomousApplyDecisionValue(str, Enum):
    APPLY = "apply"
    SKIP = "skip"
    HUMAN_REVIEW_REQUIRED = "human_review_required"
    INTELLIGENCE_FAILED = "intelligence_failed"
    DEFERRED = "deferred"


class AutonomousSubmissionStatus(str, Enum):
    NOT_ATTEMPTED = "not_attempted"
    DISABLED = "disabled"
    SUBMITTED = "submitted"
    BLOCKED = "blocked"
    FAILED = "failed"


@dataclass(frozen=True)
class AutonomousApplyDecision:
    job_id: int
    decision: str
    reasons: list[str] = field(default_factory=list)
    application_id: int | None = None
    queue_id: int | None = None
    ats: str | None = None
    deterministic_score: float | None = None
    llm_artifact_id: int | None = None
    llm_fit_verdict: str | None = None
    llm_fit_score: float | None = None
    resume_variant_id: int | None = None
    resume_source: str | None = None
    answer_draft_ids: list[int] = field(default_factory=list)
    autofill_run_id: int | None = None
    submission_attempt_id: int | None = None
    policy_snapshot: dict[str, Any] = field(default_factory=dict)
    evidence_refs: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    decision_id: int | None = None

    @property
    def ok_to_apply(self) -> bool:
        return self.decision == AutonomousApplyDecisionValue.APPLY.value

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "job_id": self.job_id,
            "application_id": self.application_id,
            "queue_id": self.queue_id,
            "decision": self.decision,
            "reasons": self.reasons,
            "ats": self.ats,
            "deterministic_score": round(self.deterministic_score, 3)
            if self.deterministic_score is not None
            else None,
            "llm_artifact_id": self.llm_artifact_id,
            "llm_fit_verdict": self.llm_fit_verdict,
            "llm_fit_score": round(self.llm_fit_score, 3) if self.llm_fit_score is not None else None,
            "resume_variant_id": self.resume_variant_id,
            "resume_source": self.resume_source,
            "answer_draft_ids": self.answer_draft_ids,
            "autofill_run_id": self.autofill_run_id,
            "submission_attempt_id": self.submission_attempt_id,
            "policy_snapshot": self.policy_snapshot,
            "evidence_refs": self.evidence_refs,
            "details": self.details,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "ok_to_apply": self.ok_to_apply,
        }


@dataclass(frozen=True)
class ApplicationSubmissionAttempt:
    application_id: int
    job_id: int
    ats: str
    status: str
    submitted: bool = False
    autofill_run_id: int | None = None
    decision_id: int | None = None
    auto_submit_enabled: bool = False
    confirmation: str | None = None
    failure_reason: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    attempt_id: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "application_id": self.application_id,
            "job_id": self.job_id,
            "ats": self.ats,
            "status": self.status,
            "submitted": self.submitted,
            "autofill_run_id": self.autofill_run_id,
            "decision_id": self.decision_id,
            "auto_submit_enabled": self.auto_submit_enabled,
            "confirmation": self.confirmation,
            "failure_reason": self.failure_reason,
            "result": self.result,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

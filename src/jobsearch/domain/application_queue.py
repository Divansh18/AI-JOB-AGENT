"""Application queue domain primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class ApplicationQueueStatus(str, Enum):
    READY = "ready"
    RUNNING = "running"
    HANDOFF = "handoff"
    READY_FOR_REVIEW = "ready_for_review"
    VERIFICATION_FAILED = "verification_failed"
    NOT_ACTIONABLE = "not_actionable"
    SUBMITTED = "submitted"
    SKIPPED = "skipped"
    BLOCKED = "blocked"
    FAILED = "failed"


QUEUE_FINAL_STATUSES = {
    ApplicationQueueStatus.SUBMITTED.value,
    ApplicationQueueStatus.SKIPPED.value,
    ApplicationQueueStatus.BLOCKED.value,
    ApplicationQueueStatus.FAILED.value,
}

QUEUE_HIDDEN_STATUSES = {
    *QUEUE_FINAL_STATUSES,
    ApplicationQueueStatus.NOT_ACTIONABLE.value,
}


@dataclass(frozen=True)
class ApplicationQueueEntry:
    application_id: int
    job_id: int
    ats: str
    status: str
    priority_score: float
    rank_score: float
    company: str
    role: str
    application_url: str
    fit_score: float | None = None
    freshness_score: float | None = None
    resume_variant_id: int | None = None
    resume_source: str = "deterministic"
    resume_path: str | None = None
    last_autofill_run_id: int | None = None
    handoff_reason: str | None = None
    handoff_details: dict[str, Any] = field(default_factory=dict)
    final_status: str | None = None
    final_note: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    completed_at: datetime | None = None
    queue_id: int | None = None

    @property
    def complete(self) -> bool:
        return self.status in QUEUE_FINAL_STATUSES

    def as_dict(self) -> dict[str, Any]:
        return {
            "queue_id": self.queue_id,
            "application_id": self.application_id,
            "job_id": self.job_id,
            "ats": self.ats,
            "status": self.status,
            "priority_score": round(self.priority_score, 3),
            "rank_score": round(self.rank_score, 3),
            "fit_score": round(self.fit_score, 3) if self.fit_score is not None else None,
            "freshness_score": round(self.freshness_score, 3) if self.freshness_score is not None else None,
            "company": self.company,
            "role": self.role,
            "application_url": self.application_url,
            "resume_variant_id": self.resume_variant_id,
            "resume_source": self.resume_source,
            "resume_path": self.resume_path,
            "last_autofill_run_id": self.last_autofill_run_id,
            "handoff_reason": self.handoff_reason,
            "handoff_details": self.handoff_details,
            "final_status": self.final_status,
            "final_note": self.final_note,
            "complete": self.complete,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }

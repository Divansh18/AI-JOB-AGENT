"""Command-line interface.

The CLI is a thin adapter: it parses arguments, calls a service, and formats
the result. It contains no business logic, which is what allows a web
dashboard to be added later against the same service layer.
"""

from __future__ import annotations

import json
import sys
import webbrowser
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from ..config.loader import load_config, project_root
from ..persistence.db import connect, migrate
from ..persistence.repositories import (
    ApplicationRepo,
    CandidateAnswerRepo,
    CandidateFactRepo,
    CompanyRepo,
    EventRepo,
    FilterRepo,
    JobRepo,
    ScoreRepo,
)
from ..services import application_planner as application_planner_service
from ..services import application_autofill as application_autofill_service
from ..services import application_queue as application_queue_service
from ..services import autonomous_application as autonomous_application_service
from ..services import candidate as candidate_service
from ..services import digest as digest_service
from ..services import health as health_service
from ..services import ledger as ledger_service
from ..services import master_resume as master_resume_service
from ..services import pipeline as pipeline_service
from ..services import resume_intelligence as resume_service
from ..services.autofill import AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED, AUTOFILL_STATUS_VERIFICATION_FAILED
from ..services import resume_output as resume_output_service

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Personal job discovery, ranking and application ledger.")
companies_app = typer.Typer(no_args_is_help=True, help="Manage the target company list.")
jobs_app = typer.Typer(no_args_is_help=True, help="Browse and manage jobs.")
db_app = typer.Typer(no_args_is_help=True, help="Database maintenance.")
candidate_app = typer.Typer(no_args_is_help=True, help="Manage the verified candidate truth store.")
answers_app = typer.Typer(no_args_is_help=True, help="Manage reusable verified application answers.")
resume_app = typer.Typer(no_args_is_help=True, help="Analyze fit and manage tailored resume variants.")
resume_master_app = typer.Typer(no_args_is_help=True, help="Register and ingest the canonical master resume.")
apply_app = typer.Typer(no_args_is_help=True, help="Plan and track attended applications.")
intelligence_app = typer.Typer(no_args_is_help=True, help="Run optional grounded LLM job intelligence.")
app.add_typer(companies_app, name="companies")
app.add_typer(jobs_app, name="jobs")
app.add_typer(db_app, name="db")
app.add_typer(candidate_app, name="candidate")
app.add_typer(answers_app, name="answers")
app.add_typer(resume_app, name="resume")
app.add_typer(apply_app, name="apply")
app.add_typer(intelligence_app, name="intelligence")
resume_app.add_typer(resume_master_app, name="master")

console = Console()


def _ctx():
    config = load_config()
    conn = connect(config.db_path)
    migrate(conn)
    return config, conn


def _emit(payload: dict, as_json: bool) -> bool:
    if as_json:
        console.print_json(json.dumps(payload, default=str))
        return True
    return False


def _parse_value(raw: str, json_value: bool):
    if not json_value:
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        console.print(f"[red]invalid JSON value[/] {exc}")
        raise typer.Exit(1) from exc


def _candidate_payload(conn) -> dict:
    facts = [fact.as_dict() for fact in CandidateFactRepo(conn).list()]
    answers = [answer.as_dict() for answer in CandidateAnswerRepo(conn).list()]
    report = candidate_service.validate(conn)
    return {
        "profile": report.profile.as_dict(),
        "facts": facts,
        "answers": answers,
        "validation": report.as_dict(),
    }


def _render_resume_preview(content: dict) -> None:
    resume = content.get("resume") or content.get("tailored_resume") or content
    recommendation = resume.get("recommendation") or {}
    decision = recommendation.get("decision", "unknown")
    reasons = recommendation.get("reasons") or []
    changes = resume.get("changes") or []
    master_resume = resume.get("master_resume") or {}
    template = resume.get("template") or {}
    page_limit = resume.get("page_limit")
    page_status = resume.get("page_validation_status")
    output_pdf_path = resume.get("output_pdf_path")
    page_count = resume.get("page_count")

    console.print(f"decision: {decision}")
    if reasons:
        for reason in reasons:
            console.print(f"- {reason}")
    if master_resume or template:
        console.print(
            "resume metadata: "
            f"master={master_resume.get('identity', '-')}@{master_resume.get('version', '-')}, "
            f"template={template.get('identity', '-')}, "
            f"page_limit={page_limit or '-'}, "
            f"page_status={page_status or '-'}"
        )
    if output_pdf_path:
        console.print(f"output: {output_pdf_path}  pages={page_count or '-'}")
    if decision == "use_base":
        console.print("resume action: keep the canonical master resume unchanged.")
        return
    if decision == "poor_fit":
        console.print("resume action: do not tailor or manufacture unsupported claims.")
        return
    if changes:
        console.print("\n[bold]planned changes[/]")
        for change in changes:
            console.print(f"- {change['section']}: {change['action']} {change['text']}")

    preview = resume.get("preview") or {}
    summary = preview.get("summary")
    if summary:
        console.print(f"\n[bold]summary[/]\n{summary['text']}")

    skills = preview.get("skills") or []
    if skills:
        console.print(f"\n[bold]skills[/]\n{', '.join(item['skill'] for item in skills[:20])}")

    experience = preview.get("experience") or []
    if experience:
        console.print("\n[bold]experience[/]")
        for entry in experience[:4]:
            dates = " - ".join(part for part in [entry.get("start_date"), entry.get("end_date")] if part) or "-"
            console.print(f"- {entry['title']} @ {entry['company']} ({dates})")
            if entry.get("summary"):
                console.print(f"    {entry['summary']['text']}")
            for bullet in entry.get("bullets", [])[:3]:
                console.print(f"    • {bullet['text']}")

    projects = preview.get("projects") or []
    if projects:
        console.print("\n[bold]projects[/]")
        for entry in projects[:3]:
            console.print(f"- {entry['name']}" + (f" ({entry['role']})" if entry.get("role") else ""))
            if entry.get("summary"):
                console.print(f"    {entry['summary']['text']}")
            for bullet in entry.get("bullets", [])[:2]:
                console.print(f"    • {bullet['text']}")


def _render_master_resume(record_payload: dict) -> None:
    master = record_payload["master_resume"]
    console.print(
        f"[bold]{master['identity']}[/] v{master['version']}  "
        f"active={'yes' if master['active'] else 'no'}  "
        f"page_limit={master['page_limit']}"
    )
    console.print(f"path: {master['file_path']}")
    if master.get("last_ingested_at"):
        console.print(f"last ingested: {master['last_ingested_at']}")
    sections = record_payload.get("detected_sections") or master.get("sections", {}).get("sections_detected") or []
    counts = record_payload.get("section_counts") or {}
    if not counts:
        sections_payload = master.get("sections") or {}
        counts = sections_payload.get("section_counts") or {}
    if sections:
        console.print("detected sections: " + ", ".join(sections))
    if counts:
        console.print(
            "section counts: "
            + ", ".join(f"{name}={count}" for name, count in counts.items() if count)
        )


def _render_application_plan(payload: dict) -> None:
    console.print(
        f"[bold]application #{payload['application_id']}[/]  "
        f"job={payload['job_id']}  state={payload['state']}  "
        f"review={'yes' if payload['review_required'] else 'no'}"
    )
    console.print(f"{payload['company']} - {payload['role']}")
    console.print(f"url: {payload['application_url'] or '-'}")
    console.print(
        "resume: "
        f"{payload.get('resume_path') or '-'}  "
        f"id={payload.get('resume_id') or '-'}  "
        f"source={payload.get('selected_resume_source') or 'deterministic'}  "
        f"decision={payload.get('resume_decision') or '-'}  "
        f"pages={payload.get('resume_page_count') or '-'}  "
        f"status={payload.get('resume_page_validation_status') or '-'}"
    )
    deterministic = payload.get("deterministic_resume") or {}
    if deterministic:
        console.print(
            "deterministic resume: "
            f"id={deterministic.get('resume_id') or '-'}  "
            f"path={deterministic.get('resume_path') or '-'}  "
            f"decision={deterministic.get('resume_decision') or '-'}"
        )
    approved_resume = payload.get("approved_llm_resume") or {}
    if approved_resume:
        console.print(
            "approved LLM resume: "
            f"artifact={approved_resume.get('artifact_id') or '-'}  "
            f"id={approved_resume.get('resume_id') or '-'}  "
            f"path={approved_resume.get('resume_path') or '-'}  "
            f"usable={'yes' if approved_resume.get('usable') else 'no'}"
        )

    blockers = payload.get("blockers") or []
    if blockers:
        console.print("\n[bold red]blockers[/]")
        for item in blockers:
            console.print(f"- {item}")

    fields = payload.get("candidate_fields") or []
    if fields:
        console.print("\n[bold]auto-fillable fields[/]")
        for field in fields:
            console.print(f"- {field['label']}: {field['value']}")

    answers = payload.get("known_answers") or []
    if answers:
        console.print("\n[bold]known answers[/]")
        for answer in answers:
            suffix = " [review]" if answer.get("human_review_required") else ""
            source = f" source={answer.get('source')}" if answer.get("source") else ""
            draft = f" draft={answer.get('draft_id')}" if answer.get("draft_id") else ""
            console.print(f"- {answer['question_key']}: {answer['answer_text']}{suffix}{source}{draft}")

    drafts = payload.get("answer_drafts") or {}
    if drafts:
        console.print(
            "\n[bold]answer drafts[/] "
            f"pending={drafts.get('pending_count', 0)}  "
            f"approved={drafts.get('approved_count', 0)}  "
            f"rejected={drafts.get('rejected_count', 0)}"
        )

    unresolved = payload.get("unanswered_fields") or []
    if unresolved:
        console.print("\n[bold yellow]unresolved fields[/]")
        for field in unresolved:
            console.print(f"- {field['label']}: {field['reason']}")

    sensitive = payload.get("sensitive_fields") or []
    if sensitive:
        console.print("\n[bold]human-review fields[/]")
        for field in sensitive:
            console.print(f"- {field['label']}: {field['status']}")


def _render_autofill_result(payload: dict) -> None:
    console.print(
        f"[bold]autofill run #{payload.get('autofill_run_id', '-')}[/]  "
        f"application={payload['application_id']}  ats={payload['ats']}  "
        f"status={payload['status']}"
    )
    console.print(f"url: {payload['url']}")
    console.print(
        f"detected={len(payload.get('fields_detected') or [])}  "
        f"filled={len(payload.get('fields_filled') or [])}  "
        f"resume={'attached' if payload.get('resume_attached') else 'not attached'}  "
        f"submitted={'yes' if payload.get('submitted') else 'no'}"
    )
    if payload.get("fields_filled"):
        console.print("\n[bold]filled fields[/]")
        for field in payload["fields_filled"]:
            console.print(f"- {field}")
    if payload.get("unresolved_fields"):
        console.print("\n[bold yellow]unresolved fields[/]")
        for field in payload["unresolved_fields"]:
            label = field.get("label") or field.get("name") or field.get("key") or "-"
            console.print(f"- {label}: {field.get('reason')}")
    if payload.get("sensitive_fields"):
        console.print("\n[bold]human-review fields[/]")
        for field in payload["sensitive_fields"]:
            label = field.get("label") or field.get("name") or field.get("key") or "-"
            console.print(f"- {label}: {field.get('reason')}")
    if payload.get("errors"):
        console.print("\n[bold red]errors[/]")
        for error in payload["errors"]:
            console.print(f"- {error}")
    if payload.get("status") == AUTOFILL_STATUS_VERIFICATION_FAILED:
        fallback_url = payload.get("manual_fallback_url") or payload.get("url")
        console.print("\n[bold red]Lever verification failed. Application was not submitted.[/]")
        if fallback_url:
            console.print(f"Manual fallback URL: {fallback_url}")
            console.print(f"Open in normal browser: jobsearch apply open {payload['application_id']}")
    elif payload.get("status") == AUTOFILL_STATUS_SUBMISSION_SUCCESS_OBSERVED:
        console.print("\n[yellow]Submission success was observed. Record it with apply queue-record submitted.[/]")
    if payload.get("human_intervention_required"):
        console.print("\n[yellow]human review required before any submission[/]")


def _render_application_queue(payload: dict) -> None:
    rows = payload.get("applications") or []
    console.print(f"[bold]Queue: {len(rows)} application{'s' if len(rows) != 1 else ''}[/]")
    if payload.get("queue_min_score") is not None:
        console.print(f"minimum queue score: {float(payload['queue_min_score']):.1f}")
    if not rows:
        return
    table = Table(show_lines=False)
    for col in ("#", "app", "job", "company", "role", "resume", "ATS", "status", "score"):
        table.add_column(col)
    for index, row in enumerate(rows, 1):
        table.add_row(
            str(index),
            str(row["application_id"]),
            str(row["job_id"]),
            str(row["company"])[:24],
            str(row["role"])[:36],
            str(row.get("resume_source") or "-"),
            str(row["ats"]),
            str(row["status"]),
            f"{float(row.get('priority_score') or 0):.1f}",
        )
    console.print(table)
    handoffs = [row for row in rows if row.get("handoff_reason")]
    if handoffs:
        console.print("\n[bold yellow]handoffs[/]")
        for row in handoffs:
            console.print(f"- application {row['application_id']}: {row['handoff_reason']}")
    skipped = payload.get("skipped") or []
    if skipped:
        console.print(f"\n[dim]skipped {len(skipped)} non-actionable candidate(s)[/]")
        for row in skipped[:8]:
            console.print(f"- job {row['job_id']} {row['company']} - {row['role']}: {row['reason']}")


def _render_queue_run(payload: dict) -> None:
    processed = payload.get("processed") or []
    if not processed:
        console.print("[yellow]no ready queued applications[/]")
        return
    for item in processed:
        application = item.get("application") or {}
        console.print(
            f"[bold]application {application.get('application_id')}[/] "
            f"{application.get('company')} - {application.get('role')}"
        )
        console.print(
            f"queue_status={application.get('status')}  "
            f"ats={application.get('ats')}  "
            f"resume={application.get('resume_source')}  "
            f"submitted=no"
        )
        _render_autofill_result(item.get("autofill") or {})
        if application.get("status") == AUTOFILL_STATUS_VERIFICATION_FAILED:
            console.print("\n[bold red]Lever verification failed. Application was not submitted.[/]")
            fallback_url = (item.get("handoff_details") or {}).get("manual_fallback_url") or application.get("application_url")
            if fallback_url:
                console.print(f"Complete manually in your normal browser: {fallback_url}")
                console.print(f"Open in normal browser: jobsearch apply open {application.get('application_id')}")
        elif item.get("handoff_required"):
            console.print("\n[bold yellow]manual action needed[/]")
            console.print(f"- {item.get('handoff_reason') or 'human review required'}")
        else:
            console.print("\n[yellow]Final submission remains manual. After submitting, record it with apply queue-record.[/]")


def _render_autonomous_apply(payload: dict) -> None:
    funnel = payload.get("funnel") or {}
    if funnel:
        console.print(
            f"Discovered: {funnel.get('discovered', 0)}  "
            f"Eligible after hard filters: {funnel.get('eligible_after_hard_filters', 0)}  "
            f"Ranked: {funnel.get('ranked', 0)}  "
            f"Queue/actionable candidates: {funnel.get('queue_actionable_candidates', 0)}"
        )
    console.print(
        f"Deep analyzed: {payload.get('deep_analyzed', 0)}  "
        f"Deep analysis cache reused: {payload.get('deep_analysis_cache_reused', 0)}  "
        f"New deep analyses: {payload.get('new_deep_analyses', 0)}  "
        f"Policy apply: {funnel.get('policy_apply', payload.get('apply_slots_used', 0))}  "
        f"Policy skip: {funnel.get('policy_skip', payload.get('skipped_after_analysis', 0))}  "
        f"Ready for autofill: {payload.get('ready_for_autofill', 0)}  "
        f"Ready for submission: {payload.get('ready_for_submission', payload.get('ready_for_review', 0))}  "
        f"Human handoff: {payload.get('human_handoff', 0)}  "
        f"Submitted: {payload.get('applied', 0)}  "
        f"Deferred by LLM cap: {payload.get('deferred_by_llm_cap', 0)}  "
        f"Intelligence failed: {payload.get('intelligence_failed', 0)}  "
        f"Failed: {payload.get('failed', 0)}"
    )
    console.print(
        f"Daily cap: {payload.get('daily_submitted_before_run', 0)}/"
        f"{payload.get('daily_application_cap', 0)} before run  "
        f"auto_submit=disabled  "
        f"approval_required={'yes' if payload.get('submission_approval_required', True) else 'no'}"
    )
    if payload.get("stopped_reason"):
        console.print(f"[yellow]stopped: {payload['stopped_reason']}[/]")
    rows = payload.get("applications") or []
    if not rows:
        skipped = payload.get("deterministic_skipped") or []
        if skipped:
            console.print(f"[dim]deterministic skips: {len(skipped)}[/]")
        return
    table = Table(title="autonomous applications", show_lines=False)
    for col in ("#", "job", "application", "company", "role", "decision", "status", "reason"):
        table.add_column(col)
    for index, item in enumerate(rows, 1):
        decision = item.get("decision") or {}
        table.add_row(
            str(index),
            str(decision.get("job_id") or "-"),
            str(decision.get("application_id") or "-"),
            str((decision.get("details") or {}).get("company") or item.get("company") or "-")[:24],
            str((decision.get("details") or {}).get("role") or item.get("role") or "-")[:34],
            str(decision.get("decision") or "-"),
            str(item.get("status") or "-"),
            str(
                item.get("state_reason")
                or item.get("handoff_reason")
                or "; ".join(str(reason) for reason in (decision.get("reasons") or [])[:2])
                or "-"
            )[:80],
        )
    console.print(table)


def _render_intelligence_report(payload: dict) -> None:
    console.print(
        f"[bold]intelligence artifact #{payload.get('artifact_id') or '-'}[/]  "
        f"job={payload['job_id']}  status={payload['status']}  "
        f"provider={payload.get('provider') or '-'}  model={payload.get('model') or '-'}"
    )
    console.print(
        f"prompt={payload.get('prompt_version') or '-'}  "
        f"fit={payload.get('deterministic_fit_score') if payload.get('deterministic_fit_score') is not None else '-'}  "
        f"resume={payload.get('deterministic_resume_decision') or '-'}  "
        f"cache={'yes' if payload.get('from_cache') else 'no'}  "
        f"cost=INR {float(payload.get('cost_inr') or 0):.4f}"
    )
    if payload.get("errors"):
        console.print("\n[bold red]errors[/]")
        for error in payload["errors"]:
            console.print(f"- {error}")
    if payload.get("validation_errors"):
        console.print("\n[bold red]validation errors[/]")
        for issue in payload["validation_errors"]:
            console.print(f"- {issue.get('code')}: {issue.get('message')}")

    insight = payload.get("insight") or payload.get("output_json") or {}
    if not insight:
        return
    console.print(f"\n[bold]role summary[/]\n{insight.get('role_summary') or '-'}")
    console.print(f"\n[bold]fit[/]\n{insight.get('fit_verdict') or 'unknown'}: {insight.get('grounded_fit_assessment') or '-'}")
    if insight.get("role_priorities"):
        console.print("\n[bold]role priorities[/]")
        for item in insight["role_priorities"]:
            console.print(f"- {item}")
    for label, key in (("must-have requirements", "must_have_requirements"), ("preferred requirements", "preferred_requirements")):
        if insight.get(key):
            console.print(f"\n[bold]{label}[/]")
            for item in insight[key]:
                refs = ", ".join(item.get("evidence_refs") or [])
                suffix = f" refs={refs}" if refs else ""
                console.print(f"- {item.get('text')} [{item.get('candidate_match', 'unknown')}]{suffix}")
    if insight.get("uncertainties"):
        console.print("\n[bold yellow]uncertainties[/]")
        for item in insight["uncertainties"]:
            console.print(f"- {item}")
    if insight.get("gaps"):
        console.print("\n[bold yellow]gaps[/]")
        for item in insight["gaps"]:
            console.print(f"- {item}")


def _render_answer_draft_set(payload: dict) -> None:
    console.print(
        f"[bold]answer drafts[/]  application={payload['application_id']}  "
        f"job={payload['job_id']}  status={payload['status']}  "
        f"provider={payload.get('provider') or '-'}  model={payload.get('model') or '-'}"
    )
    console.print(
        f"prompt={payload.get('prompt_version') or '-'}  "
        f"questions={len(payload.get('questions') or [])}  "
        f"drafts={len(payload.get('drafts') or [])}  "
        f"blocked={len(payload.get('blocked_questions') or [])}  "
        f"cache={'yes' if payload.get('from_cache') else 'no'}  "
        f"cost=INR {float(payload.get('cost_inr') or 0):.4f}"
    )
    if payload.get("errors"):
        console.print("\n[bold red]errors[/]")
        for error in payload["errors"]:
            console.print(f"- {error}")
    drafts = payload.get("drafts") or []
    if drafts:
        console.print("\n[bold]drafts[/]")
        for draft in drafts:
            _render_answer_draft_summary(draft)
    blocked = [q for q in payload.get("blocked_questions") or [] if q.get("classification") != "safe_free_text"]
    if blocked:
        console.print("\n[bold]blocked questions[/]")
        for question in blocked:
            console.print(f"- {question['classification']}: {question['text']}")


def _render_answer_draft(payload: dict) -> None:
    _render_answer_draft_summary(payload)
    if payload.get("answer_text"):
        console.print(f"\n[bold]answer[/]\n{payload['answer_text']}")
    if payload.get("validation_errors"):
        console.print("\n[bold red]validation errors[/]")
        for issue in payload["validation_errors"]:
            console.print(f"- {issue.get('code')}: {issue.get('message')}")


def _render_answer_draft_summary(payload: dict) -> None:
    refs = ", ".join(payload.get("evidence_refs") or []) or "-"
    console.print(
        f"- #{payload.get('draft_id') or '-'} {payload.get('question_key')}: "
        f"{payload.get('validation_status')}  "
        f"review_status={payload.get('review_status') or '-'}  "
        f"review={'yes' if payload.get('review_required') else 'no'}  "
        f"confidence={payload.get('confidence')}  refs={refs}"
    )
    console.print(f"  {payload.get('question_text') or '-'}")


def _render_resume_wording_artifact(payload: dict) -> None:
    console.print(
        f"[bold]resume wording artifact #{payload.get('artifact_id') or '-'}[/]  "
        f"job={payload['job_id']}  status={payload['status']}  "
        f"variant={payload.get('resume_variant_id') or '-'}"
    )
    console.print(
        f"provider={payload.get('provider') or '-'}  model={payload.get('model') or '-'}  "
        f"prompt={payload.get('prompt_version') or '-'}  "
        f"review={payload.get('review_status') or '-'}  "
        f"cache={'yes' if payload.get('from_cache') else 'no'}  "
        f"cost=INR {float(payload.get('cost_inr') or 0):.4f}"
    )
    if payload.get("reviewer_source") or payload.get("reviewed_at"):
        console.print(
            f"reviewer={payload.get('reviewer_source') or '-'}  "
            f"reviewed_at={payload.get('reviewed_at') or '-'}"
        )
    if payload.get("errors"):
        console.print("\n[bold red]errors[/]")
        for error in payload["errors"]:
            console.print(f"- {error}")
    if payload.get("validation_errors"):
        console.print("\n[bold red]validation errors[/]")
        for issue in payload["validation_errors"]:
            console.print(f"- {issue.get('code')}: {issue.get('message')}")
    suggestions = payload.get("suggestions") or []
    if suggestions:
        console.print("\n[bold]suggestions[/]")
        for suggestion in suggestions:
            refs = ", ".join(suggestion.get("evidence_refs") or []) or "-"
            console.print(
                f"- {suggestion.get('section')} {suggestion.get('item_key') or '-'}  "
                f"{suggestion.get('action')}  {suggestion.get('validation_status')}  refs={refs}"
            )
            console.print(f"  from: {suggestion.get('original_text') or '-'}")
            console.print(f"  to:   {suggestion.get('suggested_text') or '-'}")


# --- setup -----------------------------------------------------------------


@app.command()
def init() -> None:
    """Create the database and apply migrations."""
    config = load_config()
    conn = connect(config.db_path)
    applied = migrate(conn)
    console.print(f"[green]ok[/] database at {config.db_path}")
    console.print(f"    migrations applied: {applied or 'none pending'}")
    console.print(f"    companies in config: {len(config.companies.companies)}")


@app.command()
def doctor(json_out: bool = typer.Option(False, "--json")) -> None:
    """Validate configuration and report system health."""
    config, conn = _ctx()
    checks = health_service.doctor(conn, config)
    if _emit({"checks": [{"level": l, "check": c, "detail": d} for l, c, d in checks]}, json_out):
        return
    table = Table(title="doctor", show_lines=False)
    table.add_column(""); table.add_column("check"); table.add_column("detail")
    marks = {"ok": "[green]OK[/]", "warn": "[yellow]WARN[/]", "fail": "[red]FAIL[/]"}
    for level, check, detail in checks:
        table.add_row(marks.get(level, level), check, str(detail))
    console.print(table)
    if any(l == "fail" for l, _, _ in checks):
        raise typer.Exit(1)


# --- candidate truth store -------------------------------------------------


@candidate_app.command("show")
def candidate_show(json_out: bool = typer.Option(False, "--json")) -> None:
    """Show the verified application profile and stored candidate facts."""
    _, conn = _ctx()
    payload = _candidate_payload(conn)
    if _emit(payload, json_out):
        return

    profile = payload["profile"]
    table = Table(title="application profile")
    table.add_column("field")
    table.add_column("value")
    for field, value in profile.items():
        if field == "provenance":
            continue
        rendered = "unset" if value is None else (
            json.dumps(value) if isinstance(value, (list, dict)) else str(value)
        )
        table.add_row(field, rendered)
    console.print(table)

    facts = payload["facts"]
    answers = payload["answers"]
    validation = payload["validation"]
    console.print(
        f"\nfacts: {len(facts)} total, {validation['verified_fact_count']} verified"
        f"\nanswers: {len(answers)} total, {validation['verified_answer_count']} verified"
    )
    if validation["issues"]:
        issue_table = Table(title="validation issues")
        issue_table.add_column("level")
        issue_table.add_column("code")
        issue_table.add_column("message")
        for issue in validation["issues"]:
            issue_table.add_row(issue["level"], issue["code"], issue["message"])
        console.print(issue_table)
    else:
        console.print("\n[green]candidate truth store valid[/]")


@candidate_app.command("add")
def candidate_add(
    category: str,
    key: str,
    value: str,
    json_value: bool = typer.Option(False, "--json-value", help="Parse value as JSON"),
    source: str = typer.Option("manual", "--source"),
    verified: bool = typer.Option(False, "--verified/--unverified"),
    confidence: float | None = typer.Option(None, "--confidence"),
) -> None:
    """Add or update one candidate fact."""
    _, conn = _ctx()
    try:
        saved = candidate_service.add_fact(
            conn,
            category=category,
            key=key,
            value=_parse_value(value, json_value),
            source=source,
            verified=verified,
            confidence=confidence,
        )
    except candidate_service.CandidateError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    console.print(
        f"[green]saved[/] fact {saved.id}: {saved.category}:{saved.key} "
        f"({'verified' if saved.verified else 'unverified'})"
    )


@candidate_app.command("import-json")
def candidate_import_json(path: Path = typer.Argument(..., exists=True)) -> None:
    """Import versioned candidate facts and answers from JSON."""
    _, conn = _ctx()
    try:
        result = candidate_service.import_json(conn, path)
    except (candidate_service.CandidateError, json.JSONDecodeError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    console.print(
        f"[green]imported[/] facts={result.facts_upserted} answers={result.answers_upserted}"
    )
    console.print(
        f"    verified facts={result.report.verified_fact_count} "
        f"verified answers={result.report.verified_answer_count}"
    )


@candidate_app.command("validate")
def candidate_validate(json_out: bool = typer.Option(False, "--json")) -> None:
    """Validate truth-store contents and the derived application profile."""
    _, conn = _ctx()
    report = candidate_service.validate(conn)
    if _emit(report.as_dict(), json_out):
        if not report.ok:
            raise typer.Exit(1)
        return
    if report.ok:
        console.print(
            f"[green]valid[/] facts={report.fact_count} verified={report.verified_fact_count} "
            f"answers={report.answer_count} verified_answers={report.verified_answer_count}"
        )
        return
    table = Table(title="candidate validation")
    table.add_column("level")
    table.add_column("code")
    table.add_column("message")
    for issue in report.issues:
        table.add_row(issue.level, issue.code, issue.message)
    console.print(table)
    raise typer.Exit(1)


# --- answers ---------------------------------------------------------------


@answers_app.command("list")
def answers_list(
    question_key: str = typer.Option(None, "--question-key"),
    verified_only: bool = typer.Option(False, "--verified-only"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List stored reusable application answers."""
    _, conn = _ctx()
    answers = candidate_service.list_answers(conn, question_key=question_key, verified_only=verified_only)
    payload = {"answers": [answer.as_dict() for answer in answers]}
    if _emit(payload, json_out):
        return
    table = Table(title=f"answers ({len(answers)})")
    table.add_column("id")
    table.add_column("question")
    table.add_column("category")
    table.add_column("verified")
    table.add_column("review")
    table.add_column("refs")
    for answer in answers:
        table.add_row(
            str(answer.id or "-"),
            answer.question_key,
            answer.category,
            "yes" if answer.verified else "no",
            "yes" if answer.human_review_required else "no",
            ", ".join(answer.evidence_refs) or "-",
        )
    console.print(table)


@answers_app.command("add")
def answers_add(
    question_key: str,
    answer_text: str,
    category: str = typer.Option("general", "--category"),
    source: str = typer.Option("manual", "--source"),
    evidence_refs: list[str] = typer.Option(None, "--evidence-ref"),
    verified: bool = typer.Option(False, "--verified/--unverified"),
    human_review_required: bool = typer.Option(False, "--human-review/--no-human-review"),
) -> None:
    """Add or update one reusable answer."""
    _, conn = _ctx()
    try:
        saved = candidate_service.add_answer(
            conn,
            question_key=question_key,
            answer_text=answer_text,
            category=category,
            source=source,
            evidence_refs=evidence_refs,
            verified=verified,
            human_review_required=human_review_required,
        )
    except candidate_service.CandidateError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    console.print(
        f"[green]saved[/] answer {saved.id}: {saved.question_key} "
        f"({'verified' if saved.verified else 'unverified'}, "
        f"review={'yes' if saved.human_review_required else 'no'})"
    )


# --- companies -------------------------------------------------------------


@companies_app.command("discover")
def companies_discover(
    names_file: Path = typer.Option(..., "--names-file", exists=True),
    ats: str = typer.Option("greenhouse,lever,ashby", "--ats"),
    limit: int = typer.Option(0, "--limit", help="0 = no limit"),
    out: Path = typer.Option(Path("config/companies.candidates.yaml"), "--out"),
) -> None:
    """Probe company names against public ATS boards and record verified hits."""
    from ..config.schemas import CompaniesFile
    from ..services.companies import (
        load_companies_file,
        merge_entries,
        probe_company,
        write_companies_file,
    )
    from ..sources.http import HttpClient

    config, conn = _ctx()
    names = [l.strip() for l in names_file.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    if limit:
        names = names[:limit]
    ats_types = [a.strip() for a in ats.split(",") if a.strip()]

    known = {(c.ats, c.token) for c in config.companies.companies}
    candidates_path = config.root / out
    existing_candidates = load_companies_file(candidates_path)
    known |= {(c.ats, c.token) for c in existing_candidates.companies}

    http = HttpClient(user_agent=config.settings.http.user_agent,
                      timeout=config.settings.http.timeout_seconds,
                      max_retries=2,
                      requests_per_second=config.settings.http.requests_per_second)
    hits, checked = [], 0
    try:
        with console.status("probing...") as status:
            for name in names:
                checked += 1
                status.update(f"[{checked}/{len(names)}] {name} — {len(hits)} verified")
                hit = probe_company(http, name, ats_types)
                if hit and (hit.ats, hit.token) not in known:
                    hits.append(hit)
                    known.add((hit.ats, hit.token))
    except KeyboardInterrupt:
        console.print("[yellow]interrupted - saving what was verified so far[/]")
    finally:
        http.close()

    entries = [h.to_entry() for h in hits]
    merged, added = merge_entries(existing_candidates, entries)
    write_companies_file(candidates_path, merged)
    EventRepo(conn).log("system", "companies_discovered", payload={
        "checked": checked, "verified": len(hits), "added": added})
    console.print(f"[green]done[/] probed {checked} names, verified {len(hits)}, "
                  f"added {added} new candidates")
    console.print(f"    -> {candidates_path}")
    console.print("    review with: [bold]jobsearch companies review[/]")


@companies_app.command("review")
def companies_review(
    candidates: Path = typer.Option(Path("config/companies.candidates.yaml"), "--candidates"),
    accept_all: bool = typer.Option(False, "--accept-all",
                                    help="Accept every verified candidate without prompting"),
) -> None:
    """Accept or reject discovered candidates into companies.yaml."""
    from ..services.companies import (
        load_companies_file,
        merge_entries,
        write_companies_file,
    )

    config, conn = _ctx()
    cand_path = config.root / candidates
    main_path = config.root / "config" / "companies.yaml"
    cand = load_companies_file(cand_path)
    if not cand.companies:
        console.print("[yellow]no candidates to review[/]")
        return

    main = load_companies_file(main_path)
    known = {(c.ats, c.token) for c in main.companies}
    pending = [c for c in cand.companies if (c.ats, c.token) not in known]
    console.print(f"{len(pending)} candidates pending review\n")

    accepted, rejected = [], []
    for i, entry in enumerate(pending, 1):
        if accept_all:
            accepted.append(entry)
            continue
        console.print(f"[bold]{i}/{len(pending)}[/] {entry.name}  "
                      f"[dim]{entry.ats}/{entry.token}[/]")
        console.print(f"    {entry.notes or ''}")
        choice = typer.prompt("  [y]es / [n]o / [h]igh priority / [q]uit", default="y")
        c = choice.strip().lower()[:1]
        if c == "q":
            break
        if c == "n":
            rejected.append(entry)
        elif c == "h":
            entry.priority = "high"
            accepted.append(entry)
        else:
            accepted.append(entry)

    merged, added = merge_entries(main, accepted)
    write_companies_file(main_path, merged)
    remaining = [c for c in cand.companies
                 if (c.ats, c.token) not in {(a.ats, a.token) for a in accepted}
                 and (c.ats, c.token) not in {(r.ats, r.token) for r in rejected}]
    cand.companies = remaining
    write_companies_file(cand_path, cand)
    EventRepo(conn).log("human", "companies_reviewed", payload={
        "accepted": len(accepted), "rejected": len(rejected)})
    console.print(f"\n[green]accepted {added}[/], rejected {len(rejected)}, "
                  f"{len(remaining)} left pending")
    console.print("    run [bold]jobsearch companies sync[/] to load them")


@companies_app.command("sync")
def companies_sync() -> None:
    """Reconcile companies.yaml into the database."""
    from ..services.companies import sync_to_db

    config, conn = _ctx()
    result = sync_to_db(conn, config.companies)
    console.print(f"[green]synced[/] {result['synced']} companies "
                  f"({result['deactivated']} deactivated)")


@companies_app.command("add")
def companies_add(name: str, ats: str = typer.Option(...), token: str = typer.Option(...),
                  priority: str = typer.Option("normal"),
                  verify: bool = typer.Option(True, "--verify/--no-verify")) -> None:
    """Add a single company, verifying its board by default."""
    from ..config.schemas import CompanyEntry
    from ..services.companies import (
        load_companies_file,
        merge_entries,
        write_companies_file,
    )
    from ..sources.http import HttpClient
    from ..sources.registry import PROBE_ENDPOINTS, extract_probe_result

    config, _ = _ctx()
    if verify:
        http = HttpClient(user_agent=config.settings.http.user_agent)
        payload, status = http.get_json(PROBE_ENDPOINTS[ats].format(token=token))
        http.close()
        count, titles = extract_probe_result(ats, payload)
        if count < 1:
            console.print(f"[red]could not verify[/] {ats}/{token} (HTTP {status}, {count} jobs)")
            raise typer.Exit(1)
        console.print(f"[green]verified[/] {count} live postings, e.g. {titles[0][:60]!r}")

    path = config.root / "config" / "companies.yaml"
    main = load_companies_file(path)
    merged, added = merge_entries(
        main, [CompanyEntry(name=name, ats=ats, token=token, priority=priority)])
    write_companies_file(path, merged)
    console.print(f"[green]added[/] {name}" if added else "[yellow]already present[/]")


@companies_app.command("list")
def companies_list(failing: bool = typer.Option(False, "--failing"),
                   json_out: bool = typer.Option(False, "--json")) -> None:
    """List tracked companies."""
    config, conn = _ctx()
    repo = CompanyRepo(conn)
    rows = repo.failing() if failing else repo.all()
    if _emit({"companies": [dict(r) for r in rows]}, json_out):
        return
    table = Table(title=f"companies ({len(rows)})")
    for col in ("name", "ats", "token", "prio", "active", "fails", "last ok"):
        table.add_column(col)
    for r in rows:
        table.add_row(r["name"], r["ats_type"], r["ats_token"], r["priority"],
                      "yes" if r["active"] else "no", str(r["consecutive_failures"]),
                      (r["last_ok_at"] or "-")[:10])
    console.print(table)


@companies_app.command("suggest")
def companies_suggest(min_count: int = typer.Option(2, "--min-count")) -> None:
    """Suggest untracked companies seen repeatedly in ingested jobs."""
    config, conn = _ctx()
    rows = conn.execute(
        """SELECT company_name_raw, COUNT(*) c FROM jobs
           WHERE company_id IS NULL AND status != 'filtered_out'
           GROUP BY company_normalized HAVING c >= ?
           ORDER BY c DESC LIMIT 60""", (min_count,)).fetchall()
    if not rows:
        console.print("[yellow]no suggestions yet[/]")
        return
    table = Table(title="companies worth tracking")
    table.add_column("company"); table.add_column("relevant postings")
    for r in rows:
        table.add_row(r["company_name_raw"], str(r["c"]))
    console.print(table)
    console.print("\nAdd the ones you want, then verify:\n"
                  "  [bold]jobsearch companies discover --names-file <file>[/]")


# --- pipeline --------------------------------------------------------------


@app.command()
def discover(source: str = typer.Option(None, "--source"),
             limit_per_company: int = typer.Option(0, "--limit-per-company")) -> None:
    """Fetch postings from all enabled sources."""
    config, conn = _ctx()
    counts = pipeline_service.discover(
        conn, config, only_source=source,
        limit_per_company=limit_per_company or None)
    console.print(f"[green]fetched[/] {counts.fetched}  "
                  f"new={counts.new_jobs}  updated={counts.updated_jobs}  "
                  f"closed={counts.closed_jobs}  errors={counts.errors}")
    for name, info in counts.per_source.items():
        console.print(f"    {name}: {info}")


@app.command("pipeline")
def pipeline_cmd(
    action: str = typer.Argument("run"),
    skip_discover: bool = typer.Option(False, "--skip-discover"),
    rerun: bool = typer.Option(False, "--rerun", help="Recompute filters and scores"),
    limit_per_company: int = typer.Option(0, "--limit-per-company"),
    no_aggregators: bool = typer.Option(False, "--no-aggregators"),
    max_age_hours: int | None = typer.Option(
        None, "--max-age-hours", min=1,
        help="Only rank and digest jobs with posted_at within this many hours.",
    ),
) -> None:
    """Run the full pipeline: discover -> dedupe -> filter -> rank."""
    if action != "run":
        console.print(f"[red]unknown action {action!r}[/]")
        raise typer.Exit(1)
    config, conn = _ctx()
    import time

    started = time.monotonic()
    counts = pipeline_service.run_all(
        conn, config, skip_discover=skip_discover, rerun=rerun,
        limit_per_company=limit_per_company or None,
        include_aggregators=not no_aggregators,
        max_age_hours=max_age_hours)
    elapsed = time.monotonic() - started
    console.print(
        f"[green]pipeline complete[/] in {elapsed:.1f}s\n"
        f"    fetched={counts.fetched} new={counts.new_jobs} updated={counts.updated_jobs} "
        f"closed={counts.closed_jobs}\n"
        f"    duplicates={counts.duplicates} filtered_out={counts.filtered_out} "
        f"passed={counts.passed_filters} ranked={counts.ranked} "
        f"freshness_excluded={counts.freshness_excluded} "
        f"relevance_excluded={counts.relevance_excluded} "
        f"score_excluded={counts.score_excluded} errors={counts.errors}")
    if counts.filter_histogram:
        top = list(counts.filter_histogram.items())[:6]
        console.print("    filter hits: " + ", ".join(f"{k}={v}" for k, v in top))
    if counts.rank_histogram:
        top = list(counts.rank_histogram.items())[:8]
        console.print("    rank gate hits: " + ", ".join(f"{k}={v}" for k, v in top))
    if max_age_hours is not None:
        from ..render.digest import write_digest
        from ..persistence.repositories import DigestRepo

        data = digest_service.build(conn, config, max_age_hours=max_age_hours)
        path = write_digest(data, config.digest_dir)
        DigestRepo(conn).save(data.digest_date, str(path), data.counts)
        console.print(
            f"    digest={path} shown={data.counts['shown']} "
            f"min_score={config.settings.digest.min_score:.1f}"
        )


@app.command("filter")
def filter_cmd(rerun: bool = typer.Option(False, "--rerun"),
               explain: int = typer.Option(0, "--explain", help="Explain one job id")) -> None:
    """Apply hard filters, or explain one job's filter outcome."""
    config, conn = _ctx()
    if explain:
        from ..domain.filters import RULE_DESCRIPTIONS

        row = FilterRepo(conn).get(explain)
        job = JobRepo(conn).row(explain)
        if job is None:
            console.print(f"[red]job {explain} not found[/]")
            raise typer.Exit(1)
        console.print(f"[bold]{job['title']}[/] — {job['company_name_raw']}")
        if row is None:
            console.print("[yellow]not yet evaluated[/]")
            return
        passed = bool(row["passed"])
        console.print(f"verdict: {'[green]PASSED[/]' if passed else '[red]EXCLUDED[/]'}")
        for rid in json.loads(row["rules_failed"]):
            console.print(f"  [red]x[/] {rid}: {RULE_DESCRIPTIONS.get(rid, '?')}")
        for note in json.loads(row["notes"]):
            console.print(f"  [dim]- {note}[/]")
        console.print("\nsignals:")
        console.print_json(row["signals"])
        return
    counts = pipeline_service.apply_filters(conn, config, rerun=rerun)
    console.print(f"[green]passed[/] {counts.passed_filters}  "
                  f"[dim]filtered_out[/] {counts.filtered_out}")
    for rule, n in list(counts.filter_histogram.items())[:10]:
        console.print(f"    {rule}: {n}")


@app.command("rank")
def rank_cmd(rerun: bool = typer.Option(False, "--rerun")) -> None:
    """Score jobs that passed the filters."""
    config, conn = _ctx()
    counts = pipeline_service.rank(conn, config, rerun=rerun)
    console.print(f"[green]ranked[/] {counts.ranked} jobs")


@app.command("dedupe")
def dedupe_cmd() -> None:
    """Link duplicate postings to a canonical record."""
    _, conn = _ctx()
    console.print(f"[green]linked[/] {pipeline_service.dedupe(conn)} duplicates")


# --- jobs ------------------------------------------------------------------


@jobs_app.command("list")
def jobs_list(status: str = typer.Option(None, "--status"),
              min_score: float = typer.Option(0.0, "--min-score"),
              limit: int = typer.Option(20, "--limit"),
              json_out: bool = typer.Option(False, "--json")) -> None:
    """List ranked jobs."""
    config, conn = _ctx()
    rows = ScoreRepo(conn).top(limit, min_score=min_score, exclude_applied=False)
    if status:
        rows = [r for r in rows if r["status"] == status]
    if _emit({"jobs": [{"id": r["id"], "title": r["title"],
                        "company": r["company_name_raw"], "score": r["score"],
                        "url": r["apply_url"]} for r in rows]}, json_out):
        return
    table = Table(title=f"jobs ({len(rows)})")
    for col in ("id", "score", "title", "company", "location", "age", "src"):
        table.add_column(col)
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    for r in rows:
        try:
            seen = datetime.fromisoformat(r["first_seen_at"])
            age = f"{(now - seen).total_seconds() / 3600:.0f}h"
        except (ValueError, TypeError):
            age = "-"
        table.add_row(str(r["id"]), f"{r['score']:.0f}", r["title"][:44],
                      r["company_name_raw"][:22], (r["location_raw"] or "-")[:22],
                      age, r["source_name"])
    console.print(table)


@jobs_app.command("show")
def jobs_show(job_id: int) -> None:
    """Show a job with its score breakdown and filter signals."""
    config, conn = _ctx()
    job = JobRepo(conn).row(job_id)
    if job is None:
        console.print(f"[red]job {job_id} not found[/]")
        raise typer.Exit(1)
    console.print(f"\n[bold]{job['title']}[/]")
    console.print(f"{job['company_name_raw']} — {job['location_raw'] or '-'} "
                  f"({job['remote_type']}, {job['employment_type']})")
    console.print(f"[dim]{job['apply_url']}[/]")
    console.print(f"[dim]source={job['source_name']}  first_seen={job['first_seen_at'][:16]}  "
                  f"status={job['status']}[/]\n")

    score = ScoreRepo(conn).get(job_id)
    if score:
        console.print(f"score [bold]{score['score']:.1f}[/]")
        for k, v in json.loads(score["components"]).items():
            if v:
                console.print(f"    {k:12} {v:6.2f}")
        matched = json.loads(score["matched"] or "{}")
        if matched.get("strong"):
            console.print(f"    [green]core skills[/]: {', '.join(matched['strong'])}")
        if matched.get("familiar"):
            console.print(f"    [yellow]developing[/]: {', '.join(matched['familiar'])}")
        for f in json.loads(score["flags"] or "[]"):
            console.print(f"    [yellow]flag[/] {f}")

    triage = ScoreRepo(conn).get(job_id, stage="triage")
    if triage:
        console.print(f"\n[bold]LLM triage[/] ({triage['model']}): {triage['score']:.0f}")
        console.print(f"    {triage['rationale']}")

    fr = FilterRepo(conn).get(job_id)
    if fr:
        console.print(f"\nfilters: {'[green]passed[/]' if fr['passed'] else '[red]excluded[/]'}")
        for rid in json.loads(fr["rules_failed"]):
            console.print(f"    [red]x[/] {rid}")
    console.print(f"\n[dim]{(job['description_text'] or '')[:1200]}...[/]")


@jobs_app.command("analyze")
def jobs_analyze(job_id: int, json_out: bool = typer.Option(False, "--json")) -> None:
    """Analyze one existing job into a structured Phase 1B requirement profile."""
    config, conn = _ctx()
    try:
        analysis = resume_service.deterministic_job_analysis(conn, config, job_id)
    except resume_service.ResumeIntelligenceError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    payload = {"analysis": analysis.as_dict()}
    if _emit(payload, json_out):
        return

    console.print(f"[bold]{analysis.role_title}[/]  source={analysis.source}")
    console.print(f"seniority: {analysis.seniority}")
    location = analysis.location_remote_eligibility or {}
    console.print(
        f"location: {location.get('status', 'unknown')} / {location.get('bucket', 'unknown')} "
        f"- {location.get('reason', 'unknown')}"
    )
    if analysis.required_skills:
        console.print("required skills: " + ", ".join(analysis.required_skills))
    if analysis.preferred_skills:
        console.print("preferred skills: " + ", ".join(analysis.preferred_skills))
    if analysis.minimum_experience_years is not None:
        console.print(f"minimum experience: {analysis.minimum_experience_years:g}+ years")
    if analysis.preferred_experience_years is not None:
        console.print(f"preferred experience: {analysis.preferred_experience_years:g}+ years")
    if analysis.education_requirements:
        console.print("education: " + " | ".join(analysis.education_requirements[:3]))
    if analysis.domain_signals:
        console.print("domain signals: " + ", ".join(analysis.domain_signals))
    if analysis.hard_blockers:
        console.print("hard blockers: " + " | ".join(analysis.hard_blockers))
    if analysis.notes:
        console.print("notes: " + " | ".join(analysis.notes))


@jobs_app.command("fit")
def jobs_fit(job_id: int, json_out: bool = typer.Option(False, "--json")) -> None:
    """Match one job against verified candidate evidence and score supportability."""
    config, conn = _ctx()
    try:
        analysis = resume_service.deterministic_job_analysis(conn, config, job_id)
        bundle = resume_service.fit_job(conn, config, job_id, analysis=analysis)
    except resume_service.ResumeIntelligenceError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    payload = bundle.as_dict()
    if _emit(payload, json_out):
        return

    fit = bundle.fit_report
    console.print(f"[bold]{analysis.role_title}[/]")
    console.print(f"fit score: [bold]{fit.overall_fit_score}[/]  source={analysis.source}")
    if fit.hard_blockers:
        console.print("hard blockers: " + " | ".join(fit.hard_blockers))
    if fit.strongest_matches:
        console.print("\nstrongest matches:")
        for match in fit.strongest_matches[:6]:
            console.print(f"- {match.text} [{match.category}] ({match.explanation})")
    if fit.partial_matches:
        console.print("\npartials:")
        for match in fit.partial_matches[:5]:
            console.print(f"- {match.text} ({match.explanation})")
    if fit.missing_requirements:
        console.print("\nmissing:")
        for match in fit.missing_requirements[:6]:
            console.print(f"- {match.text} ({match.explanation})")
    if fit.tailoring_recommendations:
        console.print("\nrecommendations:")
        for item in fit.tailoring_recommendations:
            console.print(f"- {item}")


@jobs_app.command("add")
def jobs_add(url: str, company: str = typer.Option(None, "--company"),
             title: str = typer.Option(None, "--title"),
             location: str = typer.Option(None, "--location")) -> None:
    """Manually ingest a job posting by URL."""
    from ..services.normalization import normalize_posting
    from ..sources.http import HttpClient
    from ..sources.manual import build_posting

    config, conn = _ctx()
    http = HttpClient(user_agent=config.settings.http.user_agent)
    resp = http.get(url)
    http.close()
    if resp is None or resp.status_code != 200:
        console.print(f"[red]could not fetch[/] (HTTP {getattr(resp, 'status_code', 'n/a')}). "
                      "Pass --title/--company to add it manually.")
        raise typer.Exit(1)
    posting = build_posting(url, resp.text, company=company, title=title, location=location)
    job = normalize_posting(posting)
    from ..persistence.repositories import SourceRepo

    job.source_id = SourceRepo(conn).ensure("manual", "manual")
    job_id, is_new = JobRepo(conn).upsert(job)
    EventRepo(conn).log("human", "job_added_manually", "job", job_id, {"url": url})
    console.print(f"[green]{'added' if is_new else 'updated'}[/] job {job_id}: {job.title}")
    console.print("    run [bold]jobsearch pipeline run --skip-discover[/] to score it")


@jobs_app.command("dismiss")
def jobs_dismiss(job_id: int, reason: str = typer.Option(..., "--reason")) -> None:
    """Dismiss a job so it stops appearing in digests."""
    _, conn = _ctx()
    try:
        ledger_service.dismiss(conn, job_id, reason)
    except ledger_service.LedgerError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    console.print(f"[green]dismissed[/] job {job_id}")


@jobs_app.command("open")
def jobs_open(job_id: int) -> None:
    """Open a job's apply URL in the browser."""
    _, conn = _ctx()
    job = JobRepo(conn).row(job_id)
    if job is None:
        console.print(f"[red]job {job_id} not found[/]")
        raise typer.Exit(1)
    console.print(job["apply_url"])
    webbrowser.open(job["apply_url"])


# --- resume ---------------------------------------------------------------


@resume_app.command("tailor")
def resume_tailor(job_id: int, json_out: bool = typer.Option(False, "--json")) -> None:
    """Build and store one tailored resume preview from verified evidence only."""
    config, conn = _ctx()
    try:
        analysis = resume_service.deterministic_job_analysis(conn, config, job_id)
        result = resume_service.create_resume_variant(
            conn,
            config,
            job_id,
            analysis=analysis,
        )
    except resume_service.ResumeIntelligenceError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    payload = result.as_dict()
    if _emit(payload, json_out):
        if not result.validation.ok:
            raise typer.Exit(1)
        return

    console.print(
        f"[green]saved[/] resume variant {result.resume_id}  "
        f"fit={result.fit_report.overall_fit_score}  validation={result.validation.status}"
    )
    if result.validation.issues:
        for issue in result.validation.issues:
            console.print(f"    [red]{issue.code}[/] {issue.message}")
    _render_resume_preview(result.as_dict())
    if not result.validation.ok:
        raise typer.Exit(1)


@resume_app.command("show")
def resume_show(resume_id: int, json_out: bool = typer.Option(False, "--json")) -> None:
    """Show one stored resume variant."""
    _, conn = _ctx()
    try:
        payload = resume_service.get_resume_variant(conn, resume_id)
    except resume_service.ResumeIntelligenceError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    if _emit(payload, json_out):
        return

    console.print(
        f"[bold]resume variant {payload['id']}[/]  job={payload['job_id']}  "
        f"fit={payload['fit_score']:.0f}  validation={payload['validation_status']}  "
        f"decision={payload['tailoring_decision']}"
    )
    if payload["validation_errors"]:
        for issue in payload["validation_errors"]:
            console.print(f"    [red]{issue['code']}[/] {issue['message']}")
    _render_resume_preview(payload["content_json"])


@resume_app.command("build")
def resume_build(
    job_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Build the actual resume artifact for a shortlisted job."""
    config, conn = _ctx()
    try:
        payload = resume_output_service.build_resume_output(conn, config, job_id)
    except resume_output_service.ResumeOutputError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    if _emit(payload, json_out):
        if not payload["validation"]["ok"]:
            raise typer.Exit(1)
        return

    console.print(
        f"[green]built[/] resume variant {payload['resume_id']}  "
        f"fit={payload['fit_report'].get('overall_fit_score', 0)}  "
        f"validation={payload['validation']['status']}  "
        f"reused={'yes' if payload.get('reused_existing') else 'no'}"
    )
    for issue in payload["validation"]["issues"]:
        console.print(f"    [red]{issue['code']}[/] {issue['message']}")
    _render_resume_preview(payload)
    if not payload["validation"]["ok"]:
        raise typer.Exit(1)


@resume_app.command("validate")
def resume_validate(
    resume_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Recount rendered pages and revalidate a stored resume variant."""
    config, conn = _ctx()
    try:
        payload = resume_output_service.validate_resume_output(conn, config, resume_id)
    except resume_output_service.ResumeOutputError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    if _emit(payload, json_out):
        if not payload["validation"]["ok"]:
            raise typer.Exit(1)
        return

    console.print(
        f"[green]validated[/] resume variant {payload['resume_id']}  "
        f"validation={payload['validation']['status']}"
    )
    for issue in payload["validation"]["issues"]:
        console.print(f"    [red]{issue['code']}[/] {issue['message']}")
    _render_resume_preview(payload)
    if not payload["validation"]["ok"]:
        raise typer.Exit(1)


@resume_app.command("list")
def resume_list(
    job_id: int | None = typer.Option(None, "--job-id"),
    limit: int = typer.Option(20, "--limit"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List stored resume variants."""
    _, conn = _ctx()
    rows = resume_service.list_resume_variants(conn, job_id=job_id, limit=limit)
    if _emit({"resume_variants": rows}, json_out):
        return

    table = Table(title=f"resume variants ({len(rows)})")
    for col in ("id", "job", "company", "fit", "decision", "validation", "page", "created"):
        table.add_column(col)
    for row in rows:
        table.add_row(
            str(row["id"]),
            str(row["job_id"]),
            (row.get("company_name_raw") or "-")[:24],
            f"{row['fit_score']:.0f}",
            row["tailoring_decision"],
            row["validation_status"],
            row.get("page_validation_status") or "-",
            (row["created_at"] or "")[:16],
        )
    console.print(table)


@resume_master_app.command("register")
def resume_master_register(
    path: str,
    identity: str = typer.Option(master_resume_service.DEFAULT_MASTER_IDENTITY, "--identity"),
    version: int = typer.Option(master_resume_service.DEFAULT_MASTER_VERSION, "--version"),
    page_limit: int = typer.Option(master_resume_service.DEFAULT_PAGE_LIMIT, "--page-limit"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Register the canonical master resume PDF without modifying the original file."""
    config, conn = _ctx()
    try:
        record = master_resume_service.register_master_resume(
            conn,
            config,
            file_path=path,
            identity=identity,
            version=version,
            page_limit=page_limit,
            active=True,
        )
    except master_resume_service.MasterResumeError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    payload = {
        "master_resume": record.as_dict(),
        "detected_sections": record.sections.get("sections_detected", []),
        "section_counts": record.sections.get("section_counts", {}),
    }
    if _emit(payload, json_out):
        return
    console.print("[green]registered[/] master resume")
    _render_master_resume(payload)


@resume_master_app.command("show")
def resume_master_show(json_out: bool = typer.Option(False, "--json")) -> None:
    """Show the active canonical master resume and any stored extracted sections."""
    _, conn = _ctx()
    try:
        record = master_resume_service.show_active_master_resume(conn)
    except master_resume_service.MasterResumeError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    payload = {
        "master_resume": record.as_dict(),
        "detected_sections": record.sections.get("sections_detected", []),
        "section_counts": record.sections.get("section_counts", {}),
    }
    if _emit(payload, json_out):
        return
    _render_master_resume(payload)


@resume_master_app.command("ingest")
def resume_master_ingest(json_out: bool = typer.Option(False, "--json")) -> None:
    """Extract and import the active master resume into the truth store deterministically."""
    config, conn = _ctx()
    try:
        result = master_resume_service.ingest_active_master_resume(conn, config)
    except master_resume_service.MasterResumeError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    payload = result.as_dict()
    if _emit(payload, json_out):
        if payload["validation_errors"] or not payload["candidate_validation"]["ok"]:
            raise typer.Exit(1)
        return

    console.print("[green]ingested[/] master resume")
    _render_master_resume(payload)
    console.print(
        f"imported={payload['imported_count']}  deleted={payload['deleted_count']}  "
        f"created={payload['created_count']}  "
        f"updated={payload['updated_count']}  unchanged={payload['unchanged_count']}"
    )
    if payload["conflicts"]:
        console.print("\n[bold]conflicts[/]")
        for conflict in payload["conflicts"]:
            console.print(
                f"- {conflict['category']}:{conflict['key']} "
                f"({conflict['reason']}; existing source={conflict['existing_source']})"
            )
    if payload["validation_errors"]:
        console.print("\n[bold red]validation errors[/]")
        for error in payload["validation_errors"]:
            console.print(f"- {error}")
    validation = payload["candidate_validation"]
    console.print(
        f"\ncandidate validation: {'[green]ok[/]' if validation['ok'] else '[red]errors[/]'} "
        f"facts={validation['fact_count']} verified={validation['verified_fact_count']}"
    )
    if validation["issues"]:
        for issue in validation["issues"]:
            console.print(f"- {issue['level']} {issue['code']}: {issue['message']}")
    if payload["validation_errors"] or not validation["ok"]:
        raise typer.Exit(1)


# --- digest ----------------------------------------------------------------


@app.command()
def digest(top: int = typer.Option(0, "--top"),
           open_browser: bool = typer.Option(False, "--open"),
           date_str: str = typer.Option(None, "--date")) -> None:
    """Generate the daily HTML digest."""
    from ..render.digest import write_digest
    from ..persistence.repositories import DigestRepo

    config, conn = _ctx()
    data = digest_service.build(conn, config, top_n=top or None, for_date=date_str)
    path = write_digest(data, config.digest_dir)
    DigestRepo(conn).save(data.digest_date, str(path), data.counts)
    console.print(f"[green]digest[/] {path}")
    console.print(f"    {data.counts['shown']} shown, {data.counts['passed_filters']} passed "
                  f"filters, {data.counts['seen_last_24h']} new in 24h")
    if open_browser:
        webbrowser.open(f"file://{path}")


# --- ledger ----------------------------------------------------------------


@apply_app.command("record")
def apply_record(job_id: int, channel: str = typer.Option(None, "--channel"),
                 note: str = typer.Option(None, "--note")) -> None:
    """Record that you applied to a job."""
    _, conn = _ctx()
    try:
        app_id = ledger_service.mark_applied(conn, job_id, channel=channel, notes=note)
    except ledger_service.LedgerError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    console.print(f"[green]recorded[/] application #{app_id} for job {job_id}")


@apply_app.command("plan")
def apply_plan(
    job_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Create or refresh an attended application plan for a job."""
    config, conn = _ctx()
    try:
        payload = application_planner_service.plan_application(conn, config, job_id)
    except application_planner_service.ApplicationPlannerError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    if _emit(payload, json_out):
        return
    _render_application_plan(payload)


@apply_app.command("show")
def apply_show(
    application_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Show a stored application plan."""
    _, conn = _ctx()
    try:
        payload = application_planner_service.get_application_plan(conn, application_id)
    except application_planner_service.ApplicationPlannerError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    if _emit(payload, json_out):
        return
    _render_application_plan(payload)


@apply_app.command("list")
def apply_list(
    state: str | None = typer.Option(None, "--state"),
    limit: int = typer.Option(50, "--limit"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List stored application plans."""
    _, conn = _ctx()
    rows = application_planner_service.list_application_plans(conn, state=state, limit=limit)
    if _emit({"applications": rows}, json_out):
        return
    table = Table(title=f"application plans ({len(rows)})")
    for col in ("app", "job", "role", "company", "plan", "review", "unresolved", "blockers", "updated"):
        table.add_column(col)
    for row in rows:
        table.add_row(
            str(row["application_id"]),
            str(row["job_id"]),
            row["role"][:34],
            row["company"][:22],
            row["state"],
            "yes" if row["review_required"] else "no",
            str(row["unanswered_count"]),
            str(len(row["blockers"])),
            (row["updated_at"] or "")[:16],
        )
    console.print(table)


@apply_app.command("open")
def apply_open(application_id: int) -> None:
    """Open an application's original apply URL in the normal browser."""
    _, conn = _ctx()
    application = ApplicationRepo(conn).get(application_id)
    if application is None:
        console.print(f"[red]application {application_id} not found[/]")
        raise typer.Exit(1)
    job = JobRepo(conn).row(int(application["job_id"]))
    if job is None or not job["apply_url"]:
        console.print(f"[red]application {application_id} has no apply URL[/]")
        raise typer.Exit(1)
    console.print(job["apply_url"])
    webbrowser.open(job["apply_url"])


@apply_app.command("queue")
def apply_queue(
    limit: int = typer.Option(8, "--limit"),
    min_score: float | None = typer.Option(None, "--min-score"),
    no_refresh: bool = typer.Option(False, "--no-refresh", help="List the current queue without preparing new items."),
    status: str | None = typer.Option(None, "--status"),
    include_final: bool = typer.Option(False, "--include-final"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Prepare and show the actionable application queue."""
    config, conn = _ctx()
    if no_refresh:
        payload = application_queue_service.list_queue(
            conn,
            status=status,
            include_final=include_final,
            limit=limit,
        )
    else:
        payload = application_queue_service.prepare_queue(
            conn,
            config,
            limit=limit,
            min_score=min_score,
        )
        if status or include_final:
            payload = application_queue_service.list_queue(
                conn,
                status=status,
                include_final=include_final,
                limit=limit,
            )
    if _emit(payload, json_out):
        return
    _render_application_queue(payload)


@apply_app.command("run-queue")
def apply_run_queue(
    max_applications: int = typer.Option(1, "--max-applications"),
    headless: bool = typer.Option(False, "--headless", help="Run without a visible browser for diagnostics."),
    no_wait: bool = typer.Option(False, "--no-wait", help="Close the browser immediately after autofill."),
    timeout_ms: int = typer.Option(30000, "--timeout-ms"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Process the highest-priority queued application."""
    config, conn = _ctx()
    try:
        payload = application_queue_service.run_queue(
            conn,
            config,
            max_applications=max_applications,
            headless=headless,
            wait_for_review=not no_wait,
            timeout_ms=timeout_ms,
        )
    except application_queue_service.ApplicationQueueError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    if _emit(payload, json_out):
        return
    _render_queue_run(payload)


@apply_app.command("continue")
def apply_continue(
    application_id: int,
    headless: bool = typer.Option(False, "--headless", help="Run without a visible browser for diagnostics."),
    no_wait: bool = typer.Option(False, "--no-wait", help="Close the browser immediately after autofill."),
    timeout_ms: int = typer.Option(30000, "--timeout-ms"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Resume a queued application after manual intervention."""
    config, conn = _ctx()
    try:
        payload = application_queue_service.continue_application(
            conn,
            config,
            application_id,
            headless=headless,
            wait_for_review=not no_wait,
            timeout_ms=timeout_ms,
        )
    except application_queue_service.ApplicationQueueError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    if _emit(payload, json_out):
        return
    _render_queue_run({"processed": [payload]})


@apply_app.command("queue-record")
def apply_queue_record(
    application_id: int,
    final_status: str,
    note: str | None = typer.Option(None, "--note"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Record a human final outcome: submitted, skipped, blocked, or failed."""
    _, conn = _ctx()
    try:
        payload = application_queue_service.record_queue_result(
            conn,
            application_id,
            final_status,
            note=note,
        )
    except (application_queue_service.ApplicationQueueError, ledger_service.LedgerError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    if _emit(payload, json_out):
        return
    console.print(
        f"[green]recorded[/] application {payload.get('application_id')} -> "
        f"{payload.get('final_status') or payload.get('status')}"
    )


@apply_app.command("auto")
def apply_auto(
    limit: int | None = typer.Option(None, "--limit"),
    skip_discover: bool = typer.Option(False, "--skip-discover", help="Reuse existing DB without rediscovery."),
    rerun: bool = typer.Option(False, "--rerun", help="Rerun deterministic filter/rank stages."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Plan decisions without opening ATS forms."),
    submit: bool = typer.Option(False, "--submit", help="Accepted for compatibility; final submission still requires explicit human approval."),
    no_submit: bool = typer.Option(False, "--no-submit", help="Override config to disable automatic final submission."),
    headless: bool = typer.Option(False, "--headless", help="Run browser sessions without a visible window."),
    timeout_ms: int = typer.Option(30000, "--timeout-ms"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run autonomous application policy over the actionable queue."""
    from ..llm.application_answers import draft_application_answers
    from ..llm.application_intelligence import analyze_job_intelligence, cached_job_intelligence_report

    config, conn = _ctx()
    auto_submit = False if (submit or no_submit) else None
    try:
        payload = autonomous_application_service.run_autonomous_apply(
            conn,
            config,
            skip_discover=skip_discover,
            rerun=rerun,
            limit=limit,
            dry_run=dry_run,
            auto_submit_enabled=auto_submit,
            headless=headless,
            timeout_ms=timeout_ms,
            analyze_job=analyze_job_intelligence,
            cached_job_analysis=cached_job_intelligence_report,
            draft_answers=draft_application_answers,
        )
    except autonomous_application_service.AutonomousApplicationError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    if _emit(payload, json_out):
        return
    _render_autonomous_apply(payload)


@apply_app.command("autofill")
def apply_autofill(
    application_id: int,
    headless: bool = typer.Option(False, "--headless", help="Run without a visible browser for diagnostics."),
    no_wait: bool = typer.Option(False, "--no-wait", help="Close the browser immediately after autofill."),
    timeout_ms: int = typer.Option(30000, "--timeout-ms"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Open a supported ATS form, fill safe fields, attach resume, and stop."""
    config, conn = _ctx()
    payload = application_autofill_service.run_attended_autofill(
        conn,
        config,
        application_id,
        headless=headless,
        wait_for_review=not no_wait,
        timeout_ms=timeout_ms,
    )
    if _emit(payload, json_out):
        return
    _render_autofill_result(payload)


# --- optional grounded LLM application intelligence ------------------------


@intelligence_app.command("analyze")
def intelligence_analyze(
    job_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run optional grounded LLM JD intelligence for one existing job."""
    from ..llm.application_intelligence import analyze_job_intelligence

    config, conn = _ctx()
    report = analyze_job_intelligence(conn, config, job_id)
    payload = report.as_dict()
    if _emit(payload, json_out):
        return
    _render_intelligence_report(payload)


@intelligence_app.command("show")
def intelligence_show(
    artifact_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Show one persisted application-intelligence artifact."""
    from ..llm.application_intelligence import ApplicationIntelligenceError, get_artifact

    _, conn = _ctx()
    try:
        payload = get_artifact(conn, artifact_id)
    except ApplicationIntelligenceError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if _emit(payload, json_out):
        return
    _render_intelligence_report(payload)


@intelligence_app.command("list")
def intelligence_list(
    job_id: int | None = typer.Option(None, "--job-id"),
    limit: int = typer.Option(20, "--limit"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List persisted application-intelligence artifacts."""
    from ..llm.application_intelligence import list_artifacts

    _, conn = _ctx()
    rows = list_artifacts(conn, job_id=job_id, limit=limit)
    if _emit({"artifacts": rows}, json_out):
        return
    table = Table(title="application intelligence", show_lines=False)
    for col in ("id", "job", "company", "status", "provider", "model", "updated"):
        table.add_column(col)
    for row in rows:
        table.add_row(
            str(row["id"]),
            f"{row['job_id']} {row.get('title') or ''}".strip(),
            str(row.get("company_name_raw") or "-"),
            str(row["status"]),
            str(row["provider"]),
            str(row["model"]),
            str(row["updated_at"]),
        )
    console.print(table)


@intelligence_app.command("draft-answers")
def intelligence_draft_answers(
    application_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Draft grounded free-text answers for one existing application plan."""
    from ..llm.application_answers import draft_application_answers

    config, conn = _ctx()
    payload = draft_application_answers(conn, config, application_id).as_dict()
    if _emit(payload, json_out):
        return
    _render_answer_draft_set(payload)


@intelligence_app.command("answers")
def intelligence_answers(
    application_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List persisted grounded answer drafts for one application."""
    from ..llm.application_answers import list_answer_drafts

    _, conn = _ctx()
    drafts = list_answer_drafts(conn, application_id)
    payload = {"application_id": application_id, "drafts": drafts}
    if _emit(payload, json_out):
        return
    if not drafts:
        console.print("no answer drafts")
        return
    table = Table(title=f"answer drafts for application {application_id}", show_lines=False)
    for col in ("id", "question", "status", "review_state", "review", "confidence", "updated"):
        table.add_column(col)
    for draft in drafts:
        table.add_row(
            str(draft.get("draft_id") or "-"),
            str(draft.get("question_key") or "-"),
            str(draft.get("validation_status") or "-"),
            str(draft.get("review_status") or "-"),
            "yes" if draft.get("review_required") else "no",
            str(draft.get("confidence")),
            str(draft.get("created_at") or "-"),
        )
    console.print(table)


@intelligence_app.command("answer-show")
def intelligence_answer_show(
    draft_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Show one persisted grounded answer draft."""
    from ..llm.application_answers import ApplicationAnswerDraftingError, get_answer_draft

    _, conn = _ctx()
    try:
        payload = get_answer_draft(conn, draft_id)
    except ApplicationAnswerDraftingError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if _emit(payload, json_out):
        return
    _render_answer_draft(payload)


@intelligence_app.command("resume-wording")
def intelligence_resume_wording(
    job_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Suggest grounded wording changes for one deterministic tailor resume."""
    from ..llm.resume_wording import improve_resume_wording

    config, conn = _ctx()
    payload = improve_resume_wording(conn, config, job_id).as_dict()
    if _emit(payload, json_out):
        return
    _render_resume_wording_artifact(payload)


@intelligence_app.command("resume-wording-show")
def intelligence_resume_wording_show(
    artifact_id: int,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Show one persisted resume-wording artifact."""
    from ..llm.resume_wording import ResumeWordingError, get_resume_wording_artifact

    _, conn = _ctx()
    try:
        payload = get_resume_wording_artifact(conn, artifact_id)
    except ResumeWordingError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if _emit(payload, json_out):
        return
    _render_resume_wording_artifact(payload)


@intelligence_app.command("resume-wording-approve")
def intelligence_resume_wording_approve(
    artifact_id: int,
    note: str | None = typer.Option(None, "--note"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Approve a valid one-page LLM wording artifact for its application."""
    from ..services.application_intelligence_review import (
        ApplicationIntelligenceReviewError,
        approve_resume_wording_artifact,
    )

    config, conn = _ctx()
    try:
        payload = approve_resume_wording_artifact(conn, config, artifact_id, note=note)
    except ApplicationIntelligenceReviewError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if _emit(payload, json_out):
        return
    console.print(f"[green]approved[/] resume wording artifact #{artifact_id}")
    _render_application_plan(payload["application_plan"])


@intelligence_app.command("resume-wording-reject")
def intelligence_resume_wording_reject(
    artifact_id: int,
    note: str | None = typer.Option(None, "--note"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Reject an LLM wording artifact and retain the deterministic resume."""
    from ..services.application_intelligence_review import (
        ApplicationIntelligenceReviewError,
        reject_resume_wording_artifact,
    )

    config, conn = _ctx()
    try:
        payload = reject_resume_wording_artifact(conn, config, artifact_id, note=note)
    except ApplicationIntelligenceReviewError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if _emit(payload, json_out):
        return
    console.print(f"[yellow]rejected[/] resume wording artifact #{artifact_id}")
    _render_application_plan(payload["application_plan"])


@intelligence_app.command("answer-approve")
def intelligence_answer_approve(
    draft_id: int,
    note: str | None = typer.Option(None, "--note"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Approve a valid safe grounded answer draft for autofill use."""
    from ..services.application_intelligence_review import (
        ApplicationIntelligenceReviewError,
        approve_answer_draft,
    )

    config, conn = _ctx()
    try:
        payload = approve_answer_draft(conn, config, draft_id, note=note)
    except ApplicationIntelligenceReviewError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if _emit(payload, json_out):
        return
    console.print(f"[green]approved[/] answer draft #{draft_id}")
    _render_application_plan(payload["application_plan"])


@intelligence_app.command("answer-reject")
def intelligence_answer_reject(
    draft_id: int,
    note: str | None = typer.Option(None, "--note"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Reject an answer draft so it cannot be used by autofill."""
    from ..services.application_intelligence_review import (
        ApplicationIntelligenceReviewError,
        reject_answer_draft,
    )

    config, conn = _ctx()
    try:
        payload = reject_answer_draft(conn, config, draft_id, note=note)
    except ApplicationIntelligenceReviewError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if _emit(payload, json_out):
        return
    console.print(f"[yellow]rejected[/] answer draft #{draft_id}")
    _render_application_plan(payload["application_plan"])


@intelligence_app.command("answers-pending")
def intelligence_answers_pending(
    application_id: int | None = typer.Option(None, "--application-id"),
    limit: int = typer.Option(50, "--limit"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List pending LLM answer drafts that need human review."""
    from ..services.application_intelligence_review import list_pending_answer_drafts

    _, conn = _ctx()
    drafts = list_pending_answer_drafts(conn, application_id=application_id, limit=limit)
    payload = {"application_id": application_id, "drafts": drafts}
    if _emit(payload, json_out):
        return
    if not drafts:
        console.print("no pending answer drafts")
        return
    table = Table(title="pending answer drafts", show_lines=False)
    for col in ("id", "application", "question", "validation", "provider", "model"):
        table.add_column(col)
    for draft in drafts:
        table.add_row(
            str(draft.get("draft_id") or "-"),
            str(draft.get("application_id") or "-"),
            str(draft.get("question_key") or "-"),
            str(draft.get("validation_status") or "-"),
            str(draft.get("provider") or "-"),
            str(draft.get("model") or "-"),
        )
    console.print(table)


@app.command()
def status(identifier: int, new_status: str, note: str = typer.Option(None, "--note")) -> None:
    """Update an application's status (accepts a job id or an application id)."""
    _, conn = _ctx()
    try:
        app_id = ledger_service.resolve_application_id(conn, identifier)
        ledger_service.update_status(conn, app_id, new_status, note)
    except ledger_service.LedgerError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    console.print(f"[green]updated[/] application #{app_id} -> {new_status}")


@app.command()
def ledger(status_filter: str = typer.Option(None, "--status"),
           needs_followup: bool = typer.Option(False, "--needs-followup"),
           json_out: bool = typer.Option(False, "--json")) -> None:
    """List tracked applications."""
    config, conn = _ctx()
    repo = ApplicationRepo(conn)
    rows = (repo.needing_followup(config.settings.digest.followup_days)
            if needs_followup else repo.list(status_filter))
    if _emit({"applications": [dict(r) for r in rows]}, json_out):
        return
    table = Table(title=f"applications ({len(rows)})")
    for col in ("app", "job", "title", "company", "status", "updated"):
        table.add_column(col)
    for r in rows:
        table.add_row(str(r["id"]), str(r["job_id"]), r["title"][:40],
                      r["company_name_raw"][:22], r["status"], (r["updated_at"] or "")[:10])
    console.print(table)


@app.command()
def stats(json_out: bool = typer.Option(False, "--json")) -> None:
    """Funnel counts, response rate and spend."""
    from statistics import median

    from ..persistence.repositories import LlmCallRepo

    config, conn = _ctx()
    funnel = ledger_service.funnel_stats(conn)
    tta = ledger_service.time_to_apply_hours(conn)
    job_repo = JobRepo(conn)
    payload = {
        "jobs_tracked": job_repo.count(),
        "duplicates_merged": job_repo.duplicate_count(),
        "passed_filters": len(FilterRepo(conn).passed_job_ids()),
        "filtered_out": job_repo.count("status='filtered_out'"),
        **funnel,
        "median_time_to_apply_hours": round(median(tta), 1) if tta else None,
        "llm_spend_inr": round(LlmCallRepo(conn).spend_inr(), 2),
    }
    if _emit(payload, json_out):
        return
    table = Table(title="stats")
    table.add_column("metric"); table.add_column("value", justify="right")
    for k, v in payload.items():
        if k == "by_status":
            continue
        table.add_row(k, str(v))
    console.print(table)
    if funnel["by_status"]:
        console.print("\nby status: " + ", ".join(f"{k}={v}" for k, v in funnel["by_status"].items()))


# --- optional LLM triage ---------------------------------------------------


@app.command()
def triage(top: int = typer.Option(25, "--top"),
           dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Optional LLM second opinion on top-ranked jobs. Disabled by default."""
    from ..llm.triage import run_triage

    config, conn = _ctx()
    report = run_triage(conn, config, top_n=top, dry_run=dry_run)
    if report.skipped_reason:
        console.print(f"[yellow]skipped[/] {report.skipped_reason}")
        console.print("    enable with llm.enabled: true in config/settings.yaml")
        return
    console.print(f"[green]triage[/] provider={report.provider} "
                  f"succeeded={report.succeeded} failed={report.failed} "
                  f"cached={report.from_cache} cost=INR {report.cost_inr:.2f}")
    for err in report.errors[:5]:
        console.print(f"    [red]{err}[/]")


# --- audit -----------------------------------------------------------------


@app.command()
def audit(n: int = typer.Option(30, "-n")) -> None:
    """Show the tail of the audit log."""
    _, conn = _ctx()
    table = Table(title="audit log")
    for col in ("ts", "actor", "action", "entity", "payload"):
        table.add_column(col)
    for r in EventRepo(conn).tail(n):
        table.add_row(r["ts"][:19], r["actor"], r["action"],
                      f"{r['entity_type'] or ''}:{r['entity_id'] or ''}".strip(":"),
                      (r["payload"] or "")[:60])
    console.print(table)


@db_app.command("migrate")
def db_migrate() -> None:
    """Apply pending migrations."""
    config = load_config()
    conn = connect(config.db_path)
    console.print(f"applied: {migrate(conn) or 'none pending'}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

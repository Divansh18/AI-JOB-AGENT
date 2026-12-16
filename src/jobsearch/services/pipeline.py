"""Pipeline orchestration.

Each stage is idempotent and independently re-runnable, reading and writing
state in SQLite. Re-running the whole pipeline must never create duplicates
or reset first_seen_at.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from ..config.loader import AppConfig
from ..domain import filters as filter_engine
from ..domain.dedupe import find_duplicates
from ..domain.extract import extract_yoe
from ..domain.ranking import percentile_normalize, score_job
from ..domain.taxonomy import (
    classify_title,
    is_mid_level_title,
    primary_role_exclusion_reason,
    strict_target_role_match,
)
from ..embeddings.encoder import cosine, from_blob, get_encoder, to_blob
from ..persistence.repositories import (
    CompanyRepo,
    EmbeddingRepo,
    FilterRepo,
    JobRepo,
    ScoreRepo,
    SourceRepo,
)
from ..sources.base import FetchContext, FetchReport
from ..sources.http import HttpClient
from ..sources.registry import build_adapters
from .audit import Audit
from .normalization import normalize_posting

JD_EMBED_CHARS = 3000


@dataclass
class StageCounts:
    fetched: int = 0
    new_jobs: int = 0
    updated_jobs: int = 0
    closed_jobs: int = 0
    duplicates: int = 0
    filtered_out: int = 0
    passed_filters: int = 0
    ranked: int = 0
    freshness_excluded: int = 0
    relevance_excluded: int = 0
    score_excluded: int = 0
    errors: int = 0
    per_source: dict = field(default_factory=dict)
    filter_histogram: dict = field(default_factory=dict)
    rank_histogram: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "fetched": self.fetched, "new_jobs": self.new_jobs,
            "updated_jobs": self.updated_jobs, "closed_jobs": self.closed_jobs,
            "duplicates": self.duplicates,
            "filtered_out": self.filtered_out, "passed_filters": self.passed_filters,
            "ranked": self.ranked, "freshness_excluded": self.freshness_excluded,
            "relevance_excluded": self.relevance_excluded,
            "score_excluded": self.score_excluded,
            "errors": self.errors,
            "per_source": self.per_source, "filter_histogram": self.filter_histogram,
            "rank_histogram": self.rank_histogram,
        }


def discover(conn, config: AppConfig, *, only_source: str | None = None,
             limit_per_company: int | None = None,
             include_aggregators: bool = True) -> StageCounts:
    """Fetch from all enabled sources and persist normalized jobs."""
    counts = StageCounts()
    audit = Audit(conn)
    job_repo, company_repo, source_repo = JobRepo(conn), CompanyRepo(conn), SourceRepo(conn)

    companies = [dict(r) for r in company_repo.active()]
    http = HttpClient(
        user_agent=config.settings.http.user_agent,
        timeout=config.settings.http.timeout_seconds,
        max_retries=config.settings.http.max_retries,
        requests_per_second=config.settings.http.requests_per_second,
    )
    try:
        for adapter in build_adapters(http, include_aggregators=include_aggregators):
            if only_source and adapter.name != only_source:
                continue
            ok, reason = adapter.available()
            if not ok:
                counts.per_source[adapter.name] = {"skipped": reason}
                audit.system("source_skipped", source=adapter.name, reason=reason)
                continue

            source_id = source_repo.ensure(adapter.name, adapter.kind)
            run_id = source_repo.start_run(adapter.name)
            report = FetchReport(source=adapter.name)
            new_here = 0
            seen: dict[int, set[int]] = {}
            ctx = FetchContext(companies=companies, settings=config.settings,
                               limit_per_company=limit_per_company)
            try:
                for posting in adapter.fetch(ctx, report):
                    job = normalize_posting(posting)
                    job.source_id = source_id
                    if job.company_id is None:
                        job.company_id = posting.company_id
                    job_id, is_new = job_repo.upsert(job)
                    if job.company_id is not None:
                        seen.setdefault(job.company_id, set()).add(job_id)
                    if is_new:
                        new_here += 1
                        counts.new_jobs += 1
                    else:
                        counts.updated_jobs += 1
                status = "ok" if report.errors == 0 else "partial"
            except Exception as exc:  # one bad adapter must not kill the run
                report.errors += 1
                report.error_detail.append(f"{type(exc).__name__}: {exc}")
                status = "error"

            # A job that vanished from a fully fetched board has been closed.
            # Decided per company: only boards whose own fetch succeeded
            # (company["_ok"] is True) can close jobs, so one 404 never blocks
            # the others and a failed board never closes anything. An adapter
            # crash ("error") leaves the board being read half-seen, and a
            # per-company limit never sees the whole board, so neither closes.
            if status != "error" and not limit_per_company and adapter.kind == "ats":
                closed_here = 0
                for company in companies:
                    if (company.get("ats_type") == adapter.name
                            and company.get("_ok") is True):
                        closed_here += job_repo.close_missing(
                            adapter.name, company["id"], seen.get(company["id"], set()))
                counts.closed_jobs += closed_here
                if closed_here:
                    audit.system("jobs_closed", source=adapter.name, count=closed_here)

            counts.fetched += report.fetched
            counts.errors += report.errors
            counts.per_source[adapter.name] = {
                "fetched": report.fetched, "new": new_here, "errors": report.errors,
                "detail": report.error_detail[:5],
            }
            source_repo.finish_run(run_id, status=status, fetched=report.fetched,
                                   new_jobs=new_here, errors=report.errors,
                                   error_detail="; ".join(report.error_detail[:10]) or None)

        # Record per-company fetch outcomes for health reporting.
        for company in companies:
            if "_ok" in company:
                company_repo.record_fetch(company["id"], bool(company["_ok"]))
    finally:
        http.close()

    audit.system("discover_complete", **{k: v for k, v in counts.as_dict().items()
                                         if k != "per_source"})
    return counts


def dedupe(conn) -> int:
    """Link duplicate jobs to a canonical record. Idempotent."""
    job_repo = JobRepo(conn)
    jobs = job_repo.all_active(exclude_duplicates=False)
    links = find_duplicates(jobs)
    by_fp = {j.fingerprint: j.id for j in jobs}
    n = 0
    for link in links:
        canonical_id = by_fp.get(link.canonical_fingerprint)
        duplicate_id = by_fp.get(link.duplicate_fingerprint)
        if canonical_id and duplicate_id and canonical_id != duplicate_id:
            job_repo.add_duplicate(canonical_id, duplicate_id, link.method, link.similarity)
            n += 1
    Audit(conn).system("dedupe_complete", links=n)
    return n


def apply_filters(conn, config: AppConfig, *, rerun: bool = False) -> StageCounts:
    """Evaluate hard filters over all non-duplicate active jobs."""
    counts = StageCounts()
    job_repo, filter_repo = JobRepo(conn), FilterRepo(conn)
    if rerun:
        filter_repo.clear()

    now = datetime.now(timezone.utc)
    # A job you have an application for, or have applied to / dismissed, keeps
    # its status no matter how a filter rerun re-evaluates it.
    pinned = {r["job_id"] for r in conn.execute("SELECT job_id FROM applications")}
    for job in job_repo.all_active(exclude_duplicates=True):
        if not rerun and filter_repo.get(job.id) is not None:
            continue
        result = filter_engine.evaluate(job, config.filters, now=now)
        filter_repo.save(job.id, result, config.filters.version)
        current = job_repo.row(job.id)["status"]
        keep_status = job.id in pinned or current in ("applied", "dismissed")
        if result.passed:
            counts.passed_filters += 1
            if not keep_status and current in ("new", "filtered_out"):
                job_repo.set_status(job.id, "passed_filters")
        else:
            counts.filtered_out += 1
            if not keep_status:
                job_repo.set_status(job.id, "filtered_out")
    counts.filter_histogram = filter_repo.rule_histogram()
    Audit(conn).system("filter_complete", passed=counts.passed_filters,
                       filtered_out=counts.filtered_out)
    return counts


def _embed_missing(conn, config: AppConfig, jobs) -> dict[int, np.ndarray]:
    """Ensure every job has an embedding; return id -> vector."""
    emb_repo = EmbeddingRepo(conn)
    encoder = get_encoder()
    ids = [j.id for j in jobs]
    missing_ids = set(emb_repo.missing(ids))

    if missing_ids:
        to_encode = [j for j in jobs if j.id in missing_ids]
        texts = [f"{j.title}. {j.description_text[:JD_EMBED_CHARS]}" for j in to_encode]
        for start in range(0, len(texts), 64):
            batch = to_encode[start : start + 64]
            vectors = encoder.encode(texts[start : start + 64])
            for job, vec in zip(batch, vectors):
                emb_repo.save(job.id, encoder.model_name, to_blob(vec), encoder.dim)

    blobs = emb_repo.get_many(ids)
    return {jid: from_blob(blob, encoder.dim) for jid, blob in blobs.items()}


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _freshness_exclusion_reason(
    job,
    *,
    now: datetime,
    max_age_hours: int | None,
) -> str | None:
    """Return a per-run freshness exclusion reason without mutating hard filters."""
    if max_age_hours is None:
        return None
    posted_at = _as_utc(job.posted_at)
    if posted_at is None:
        return "freshness_unknown"
    cutoff = now - timedelta(hours=max_age_hours)
    if posted_at < cutoff:
        return "stale"
    return None


def _strict_relevance_exclusion_reason(job, signals: dict | None = None) -> str | None:
    title = job.title_normalized or ""
    title_analysis = classify_title(title)
    if title_analysis.tier.value == "excluded":
        return "title_role"
    if title_analysis.is_senior:
        return "title_seniority"
    yoe_verdict = ((signals or {}).get("yoe") or {}).get("verdict")
    if is_mid_level_title(title) and yoe_verdict == "unknown":
        return "title_seniority"
    primary_reason = primary_role_exclusion_reason(title, job.description_text)
    if primary_reason:
        return primary_reason
    if not strict_target_role_match(title, job.description_text):
        return "non_target_role"
    return None


def rank(conn, config: AppConfig, *, rerun: bool = False,
         max_age_hours: int | None = None) -> StageCounts:
    """Score every job that passed the filters."""
    counts = StageCounts()
    job_repo, filter_repo = JobRepo(conn), FilterRepo(conn)
    score_repo, company_repo = ScoreRepo(conn), CompanyRepo(conn)
    score_repo.clear("rank")

    passed_ids = set(filter_repo.passed_job_ids())
    now = datetime.now(timezone.utc)
    exclusion_histogram: dict[str, int] = {}
    jobs = []
    for job in job_repo.all_active(exclude_duplicates=True):
        if job.id not in passed_ids:
            continue
        row = filter_repo.get(job.id)
        signals = json.loads(row["signals"]) if row else {}
        reason = _freshness_exclusion_reason(job, now=now, max_age_hours=max_age_hours)
        if reason:
            counts.freshness_excluded += 1
            exclusion_histogram[reason] = exclusion_histogram.get(reason, 0) + 1
            continue
        reason = _strict_relevance_exclusion_reason(job, signals)
        if reason:
            counts.relevance_excluded += 1
            exclusion_histogram[reason] = exclusion_histogram.get(reason, 0) + 1
            continue
        jobs.append(job)
    counts.filter_histogram = exclusion_histogram
    counts.rank_histogram = exclusion_histogram.copy()
    if not jobs:
        return counts

    vectors = _embed_missing(conn, config, jobs)
    encoder = get_encoder()
    profile_vec = encoder.encode([config.profile.matching_text()])[0]

    ordered = [j for j in jobs if j.id in vectors]
    matrix = np.vstack([vectors[j.id] for j in ordered]) if ordered else np.zeros((0, encoder.dim))
    sims = cosine(matrix, profile_vec).tolist()
    norms = (percentile_normalize(sims) if config.ranking.semantic_percentile_normalize
             else [max(0.0, min(1.0, s)) for s in sims])

    priorities = company_repo.priority_map()
    for job, norm in zip(ordered, norms):
        row = filter_repo.get(job.id)
        signals = json.loads(row["signals"]) if row else {}
        ranked = score_job(
            job, profile=config.profile, config=config.ranking,
            semantic_norm=norm, signals=signals,
            company_priority=priorities.get(job.company_id, "normal"), now=now,
        )
        if ranked.score < config.settings.digest.min_score:
            counts.score_excluded += 1
            counts.filter_histogram["below_min_fit_score"] = (
                counts.filter_histogram.get("below_min_fit_score", 0) + 1
            )
            counts.rank_histogram["below_min_fit_score"] = (
                counts.rank_histogram.get("below_min_fit_score", 0) + 1
            )
        score_repo.save_rank(job.id, ranked, config.ranking.version)
        counts.ranked += 1

    Audit(conn).system("rank_complete", ranked=counts.ranked,
                       freshness_excluded=counts.freshness_excluded,
                       relevance_excluded=counts.relevance_excluded,
                       score_excluded=counts.score_excluded,
                       digest_min_score=config.settings.digest.min_score,
                       max_age_hours=max_age_hours,
                       encoder=encoder.model_name)
    return counts


def run_all(conn, config: AppConfig, *, skip_discover: bool = False,
            rerun: bool = False, limit_per_company: int | None = None,
            include_aggregators: bool = True,
            max_age_hours: int | None = None) -> StageCounts:
    total = StageCounts()
    if not skip_discover:
        d = discover(conn, config, limit_per_company=limit_per_company,
                     include_aggregators=include_aggregators)
        total.fetched, total.new_jobs = d.fetched, d.new_jobs
        total.updated_jobs, total.errors = d.updated_jobs, d.errors
        total.closed_jobs = d.closed_jobs
        total.per_source = d.per_source
    total.duplicates = dedupe(conn)
    f = apply_filters(conn, config, rerun=rerun)
    filter_repo = FilterRepo(conn)
    job_repo = JobRepo(conn)
    total.filtered_out = job_repo.count("status='filtered_out'")
    total.passed_filters = len(filter_repo.passed_job_ids())
    total.filter_histogram = f.filter_histogram
    r = rank(conn, config, rerun=rerun, max_age_hours=max_age_hours)
    total.ranked = r.ranked
    total.freshness_excluded = r.freshness_excluded
    total.relevance_excluded = r.relevance_excluded
    total.score_excluded = r.score_excluded
    total.rank_histogram = r.rank_histogram
    for rule, count in r.filter_histogram.items():
        total.filter_histogram[rule] = total.filter_histogram.get(rule, 0) + count
    return total

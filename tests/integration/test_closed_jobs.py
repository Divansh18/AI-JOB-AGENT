"""A job that disappears from a company's board is marked closed.

No network: a fake adapter stands in for an ATS and its board can be changed
between runs.
"""

from datetime import datetime, timezone

import pytest

from jobsearch.config.loader import AppConfig
from jobsearch.config.schemas import (
    CompaniesFile, Filters, Profile, RankingConfig, Settings, SkillSet,
)
from jobsearch.domain.models import RawPosting
from jobsearch.persistence.repositories import CompanyRepo, JobRepo
from jobsearch.services import pipeline as pipeline_service

NOW = datetime.now(timezone.utc)
JD = "Build REST APIs with Python and FastAPI. 0-2 years of experience. " * 5


@pytest.fixture
def config(tmp_path) -> AppConfig:
    return AppConfig(
        root=tmp_path,
        settings=Settings(db_path="test.db", digest_dir="digests"),
        profile=Profile(
            experience_stage="early_career",
            target_roles=["Software Engineer"],
            skills=SkillSet(strong=["python", "fastapi"], familiar=[]),
            preferred_locations=["Bengaluru"],
            summary_for_matching="Early-career backend engineer.",
        ),
        filters=Filters(),
        ranking=RankingConfig(),
        companies=CompaniesFile(),
    )


class FakeBoard:
    """Stands in for one ATS. `board` maps company id -> external ids listed."""

    name = "greenhouse"
    kind = "ats"

    def __init__(self, board, fail=False, fail_ids=()):
        self.board, self.fail, self.fail_ids = board, fail, set(fail_ids)

    def available(self):
        return True, "fake"

    def fetch(self, ctx, report):
        for company in ctx.companies:
            if company["ats_type"] != self.name:
                continue
            if self.fail or company["id"] in self.fail_ids:
                company["_ok"] = False
                report.errors += 1
                continue
            company["_ok"] = True
            for ext in self.board.get(company["id"], []):
                report.fetched += 1
                yield RawPosting(
                    source="greenhouse", external_id=ext, title=f"Software Engineer {ext}",
                    company_name=company["name"], company_id=company["id"],
                    location_raw="Bengaluru, India", description_text=JD,
                    apply_url=f"https://acme.example/jobs/{ext}",
                    canonical_url=f"https://acme.example/jobs/{ext}", posted_at=NOW,
                )


@pytest.fixture
def company_id(conn):
    return CompanyRepo(conn).upsert(name="Acme", name_normalized="acme",
                                    ats_type="greenhouse", ats_token="acme")


def _run(conn, config, monkeypatch, adapter, **kw):
    monkeypatch.setattr(pipeline_service, "build_adapters",
                        lambda http, include_aggregators=True: [adapter])
    return pipeline_service.discover(conn, config, **kw)


def _active_ids(conn):
    return sorted(j.external_id for j in JobRepo(conn).all_active(exclude_duplicates=False))


def test_job_removed_from_board_is_closed(conn, config, monkeypatch, company_id):
    _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1", "gh:2"]}))
    counts = _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1"]}))
    assert counts.closed_jobs == 1
    assert _active_ids(conn) == ["gh:1"]


def test_failed_fetch_never_closes_jobs(conn, config, monkeypatch, company_id):
    _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1", "gh:2"]}))
    counts = _run(conn, config, monkeypatch, FakeBoard({}, fail=True))
    assert counts.closed_jobs == 0
    assert _active_ids(conn) == ["gh:1", "gh:2"]


def test_partial_fetch_with_limit_never_closes_jobs(conn, config, monkeypatch, company_id):
    _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1", "gh:2"]}))
    counts = _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1"]}),
                  limit_per_company=1)
    assert counts.closed_jobs == 0
    assert _active_ids(conn) == ["gh:1", "gh:2"]


def test_reposted_job_comes_back(conn, config, monkeypatch, company_id):
    _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1", "gh:2"]}))
    _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1"]}))
    _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1", "gh:2"]}))
    assert _active_ids(conn) == ["gh:1", "gh:2"]


def test_one_failing_board_does_not_block_closing_for_other_companies(conn, config, monkeypatch, company_id):
    other_id = CompanyRepo(conn).upsert(name="Beta", name_normalized="beta",
                                        ats_type="greenhouse", ats_token="beta")
    _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1", "gh:2"], other_id: ["gh:3", "gh:4"]}))

    # Acme's board 404s; Beta's board dropped gh:4.
    counts = _run(conn, config, monkeypatch,
                  FakeBoard({other_id: ["gh:3"]}, fail_ids=[company_id]))

    assert counts.errors == 1
    assert counts.closed_jobs == 1
    assert _active_ids(conn) == ["gh:1", "gh:2", "gh:3"]  # Acme untouched, gh:4 closed


def test_failed_board_itself_never_closes_anything_in_a_mixed_run(conn, config, monkeypatch, company_id):
    other_id = CompanyRepo(conn).upsert(name="Beta", name_normalized="beta",
                                        ats_type="greenhouse", ats_token="beta")
    _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1", "gh:2"], other_id: ["gh:3"]}))

    counts = _run(conn, config, monkeypatch,
                  FakeBoard({other_id: ["gh:3"]}, fail_ids=[company_id]))

    assert counts.closed_jobs == 0
    assert _active_ids(conn) == ["gh:1", "gh:2", "gh:3"]


def test_adapter_crash_mid_run_closes_nothing(conn, config, monkeypatch, company_id):
    """An exception while consuming a board leaves that board half-seen."""
    _run(conn, config, monkeypatch, FakeBoard({company_id: ["gh:1", "gh:2"]}))

    class Crashing(FakeBoard):
        def fetch(self, ctx, report):
            for posting in super().fetch(ctx, report):
                yield posting
                raise RuntimeError("boom")

    counts = _run(conn, config, monkeypatch, Crashing({company_id: ["gh:1", "gh:2"]}))

    assert counts.closed_jobs == 0
    assert _active_ids(conn) == ["gh:1", "gh:2"]

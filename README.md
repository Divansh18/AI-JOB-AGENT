# AI Job Search and Application Agent

Personal job discovery, ranking, resume intelligence, application planning, attended ATS autofill, and application queue tracking.

## Current Scope

Implemented stages:

- Phase 0: discover jobs, normalize, dedupe, hard-filter, rank, and generate HTML digests. A job that passes the hard filters gets status `passed_filters`; only jobs that are also fresh and relevant at rank time get a row in `job_scores` (the rank stage rewrites scores on every run).
  Jobs that disappear from a fully fetched company board are marked closed and leave the digest; failed or limited fetches never close jobs.
- Phase 1A-1D: verified Candidate Truth Store, application profile, answer bank, MasterResume ingestion, ResumeVariant persistence, PDF output, and actual one-page PDF page-count validation.
- Phase 2A-2B: application planner, application queue, human handoff state, and attended Greenhouse/Lever/Ashby autofill with resume upload.
- Phase 2C: optional grounded LLM job intelligence, answer drafting, resume wording suggestions, review/promotion persistence, provider cache, and cost controls.

- Phase 2D (work in progress): `jobsearch apply auto` runs an autonomous apply policy over the application queue. It decides apply / skip / defer per job, optionally runs LLM job analysis and answer drafting, and prepares the application with attended autofill. It never submits. See "Autonomous Apply" below.

Not implemented:

- Contact discovery or outreach.
- Automatic outreach sending.
- Final application submission of any kind. Auto-submit is blocked in code, not just off by default.
- CAPTCHA, MFA, login, or anti-bot bypass.
- Generic arbitrary-site autofill outside supported ATS adapters.

## Safety Boundary

The agent may prepare an application, fill verified safe fields, attach the selected one-page resume, and pause for review. Final submission is explicit human action only.

Required approvals:

- Application submission: the browser stops before final submit, `--submit` cannot change that, and the ledger is updated only after `jobsearch apply queue-record <application_id> submitted`.
- LLM answer drafts: drafts are never promoted into verified candidate facts and are not auto-approved.
- LLM resume wording: suggestions require explicit promotion and never mutate the MasterResume.
- Outreach: no contact discovery or sending exists yet.

Never inferred or invented:

- Experience, years of experience, skills, metrics, dates, education, work authorization, sponsorship, salary, notice period, relocation, legal answers, or demographic/self-ID answers.

## Autonomous Apply

```bash
.venv/bin/jobsearch apply auto --skip-discover --dry-run   # decisions only, no browser
.venv/bin/jobsearch apply auto --skip-discover --limit 3   # prepare up to 3 applications
```

For each queued job the policy checks the deterministic score, employment type, supported ATS (Greenhouse, Lever, Ashby), job freshness, daily and per-company caps, and (when enabled) an LLM fit verdict. Jobs that pass are prepared with attended autofill and left as `ready_for_submission`. Jobs that hit a CAPTCHA, a sensitive or unanswered question, or a login wall become human handoffs.

Settings live under `autonomous_apply` in `config/settings.yaml`: `daily_application_cap`, `per_company_daily_cap`, `max_deep_analysis_per_day`, `min_deterministic_score`, `min_llm_fit_score`, `allowed_llm_fit_verdicts`, `allowed_employment_types` / `excluded_employment_types`, `allowed_ats`, `freshness_window_days`, `draft_answers`, `use_llm_job_intelligence`, `use_llm_resume_wording`, `headless`, plus the submission switches below.

Auto-submit is blocked at three layers:

1. `require_submission_approval: true` (the default) makes the policy force `auto_submit_enabled` and `auto_approve_answer_drafts` to false, whatever else is set.
2. The autofill runner hardcodes `auto_submit = False` and never clicks a final submit button.
3. `submit_application()` only records a `disabled` or `blocked` attempt in `application_submission_attempts`. It never submits.

`--submit` does nothing: it is accepted for compatibility and still forces auto-submit off, the same as `--no-submit`. Only you mark an application submitted, with `jobsearch apply queue-record <application_id> submitted`, after you click submit in the browser yourself.

## Daily Commands

```bash
.venv/bin/jobsearch init
.venv/bin/jobsearch doctor
.venv/bin/jobsearch pipeline --max-age-hours 72
.venv/bin/jobsearch digest --open
.venv/bin/jobsearch apply queue
.venv/bin/jobsearch apply run-queue
.venv/bin/jobsearch apply auto --dry-run
.venv/bin/jobsearch apply queue-record <application_id> submitted
```

Useful inspection commands:

```bash
.venv/bin/jobsearch jobs show <job_id>
.venv/bin/jobsearch jobs analyze <job_id>
.venv/bin/jobsearch candidate validate
.venv/bin/jobsearch resume master show
.venv/bin/jobsearch resume build <job_id>
.venv/bin/jobsearch apply plan <job_id>
.venv/bin/jobsearch intelligence analyze <job_id>
.venv/bin/jobsearch intelligence draft-answers <application_id>
```

## Architecture

```text
cli/render      thin adapters: parse args and display service output
services        use cases and orchestration
persistence     SQLite repositories and migrations
domain          pure deterministic rules and data models
sources         ATS/public job-source adapters
llm             optional provider abstraction, cache, cost controls
```

Import boundaries are enforced by `lint-imports` and unit tests. Deterministic discovery, filtering, ranking, digest generation, application planning, and queue admission must remain usable without the LLM layer.

## Candidate Policy

Candidate stage: early-career BCA graduate (JIMS Rohini, June 2026) with PCEP certification and about 10 months of internship experience, plus a solo-founded product.

Confirmed experience (also in the Candidate Truth Store; the master resume PDF is the source for ingestion):

- GrepAI, Founder & Engineer, Apr 2026 - Nov 2026. A GitHub app that analyzes pull requests and posts structured risk reports on the PR. Built solo; live at grepai.dev.
- Raptor Supplies, AI Software Engineer Intern, Jul 2026 - Sep 2026. Ended; never describe it as current. Built Datalyze, an internal GenAI platform (Next.js, FastAPI, Claude, custom MCP tools).
- Nebxus, Software Engineer Intern, Jun 2025 - Dec 2025 (TypeScript, NestJS, Next.js, MySQL, Playwright).
- Projects: BridgeCart (MCP gateway), ContextIQ (RAG on Elasticsearch with LangGraph), RehearseAI (voice AI interviewer; in progress, not deployed), and this job agent.

Do not use the word "currently" for GrepAI, and do not describe Raptor as present. After editing the resume PDF, re-register and re-ingest it as a new master version (`jobsearch resume master register <pdf> --version N`, then `ingest`). Older facts that are no longer on the resume are kept with `verified=0` so history is preserved.

Experience gate:

| Job wording | Verdict |
|---|---|
| Fresher, graduate, entry-level | keep and prefer |
| 0-1, 0-2, 1 year, 1+, 1-2 years required | keep and prefer |
| No explicit experience requirement | keep as unknown |
| 2 years required (2, 2+, 2-3, 2-5) | keep (no bonus) |
| 3 years preferred only | keep as stretch |
| Required minimum 3+ years | exclude |
| Senior/Staff/Principal/Lead/Manager/Director | exclude |

Target role families include Software Engineer/SDE I, Backend, Frontend, Full Stack, AI/LLM Software Engineer, Integration Engineer, Solutioning Engineer, Automation Engineer, Forward Deployed Engineer, and carefully gated Founding Engineer roles.

Location preference: Bengaluru, Hyderabad, Gurgaon/Noida/Delhi NCR, Pune, Remote India, other strong India roles, and international remote only when India eligibility is explicit.

## LLM Providers

LLM usage is optional and controlled by `config/settings.yaml`.

Supported providers:

- `claude_cli`: local Claude CLI runtime, if installed.
- `anthropic`: Anthropic API using `ANTHROPIC_API_KEY` from the environment.
- `openai`: OpenAI API using `OPENAI_API_KEY` from the environment.

API keys are read from environment variables only. They must not be stored in YAML, SQLite, logs, prompts, artifacts, or CLI output.

Configured cost controls include daily/monthly INR caps, per-call caps, token/input limits, prompt versions, and deterministic fingerprint-based caching. LLM failures, disabled providers, or exhausted budgets must not break deterministic workflow.

## Database

SQLite WAL is used. Migrations include:

- Core jobs, sources, filter results, scores, applications, events, outreach placeholders.
- Candidate Truth Store and answer bank.
- Resume variants, MasterResume, application plans, autofill runs.
- LLM artifacts/calls, application answer drafts, review states, resume wording artifacts.
- Application queue entries and autonomous decision/submission-attempt audit tables (`0012`-`0017`).
- `0018` renames the legacy job status `ranked` to `passed_filters`.

Running migrations on an existing database skips already-applied versions. Old jobs and ledger entries are not deleted by ranking or digest reruns.

## Dependencies

Core runtime uses Python 3.12, Typer, Pydantic, SQLite, Jinja2, HTTPX, pypdf, reportlab, Playwright, and optional OpenAI/Anthropic provider SDKs. Browser autofill requires local Playwright Chromium installation.

## Testing

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/lint-imports
git diff --check
```

Automated tests use fixtures/mocks and must not perform live discovery, paid API calls, browser submission, outreach, or real application submission.

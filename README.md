# AI Job Search and Application Agent

Personal job discovery, ranking, resume intelligence, application planning, attended ATS autofill, and application queue tracking.

## Current Scope

Implemented stages:

- Phase 0: discover jobs, normalize, dedupe, hard-filter, rank, and generate HTML digests.
  Jobs that disappear from a fully fetched company board are marked closed and leave the digest; failed or limited fetches never close jobs.
- Phase 1A-1D: verified Candidate Truth Store, application profile, answer bank, MasterResume ingestion, ResumeVariant persistence, PDF output, and actual one-page PDF page-count validation.
- Phase 2A-2B: application planner, application queue, human handoff state, and attended Greenhouse/Lever/Ashby autofill with resume upload.
- Phase 2C: optional grounded LLM job intelligence, answer drafting, resume wording suggestions, review/promotion persistence, provider cache, and cost controls.

Not implemented:

- Contact discovery or outreach.
- Automatic outreach sending.
- Autonomous final application submission.
- CAPTCHA, MFA, login, or anti-bot bypass.
- Generic arbitrary-site autofill outside supported ATS adapters.

## Safety Boundary

The agent may prepare an application, fill verified safe fields, attach the selected one-page resume, and pause for review. Final submission is explicit human action only.

Required approvals:

- Application submission: the browser stops before final submit, and the ledger is updated only after `jobsearch apply queue-record <application_id> submitted`.
- LLM answer drafts: drafts are never promoted into verified candidate facts and are not auto-approved.
- LLM resume wording: suggestions require explicit promotion and never mutate the MasterResume.
- Outreach: no contact discovery or sending exists yet.

Never inferred or invented:

- Experience, years of experience, skills, metrics, dates, education, work authorization, sponsorship, salary, notice period, relocation, legal answers, or demographic/self-ID answers.

## Daily Commands

```bash
.venv/bin/jobsearch init
.venv/bin/jobsearch doctor
.venv/bin/jobsearch pipeline --max-age-hours 72
.venv/bin/jobsearch digest --open
.venv/bin/jobsearch apply queue
.venv/bin/jobsearch apply run-queue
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

Candidate stage: early-career BCA graduate with approximately 10 months of internship experience. Raptor Supplies ended in September 2026 and must not be described as current.

Experience gate:

| Job wording | Verdict |
|---|---|
| Fresher, graduate, entry-level | keep and prefer |
| 0-1, 0-2, 1 year, 1+, 1-2 years required | keep and prefer |
| No explicit experience requirement | keep as unknown |
| 2+ years preferred only | keep as stretch |
| Required minimum above one year | exclude |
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

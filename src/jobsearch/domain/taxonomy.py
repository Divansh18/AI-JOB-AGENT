"""Role, seniority and skill vocabularies.

Pure data + pure functions. No I/O, no config loading. Everything here is
deliberately explicit so that a classification decision can be traced back to
a specific token rather than to an opaque model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class TitleTier(str, Enum):
    """How well a job title matches the target role set."""

    CORE_SWE = "core_swe"
    STACK = "stack"
    AI = "ai"
    ADJACENT = "adjacent"
    AMBIGUOUS = "ambiguous"
    EXCLUDED = "excluded"


# --- Role vocabularies -----------------------------------------------------
# Matched against the normalized title (lowercase, punctuation collapsed).

CORE_SWE_PATTERNS = [
    r"\bsoftware engineer\b",
    r"\bsoftware developer\b",
    r"\bsoftware development engineer\b",
    r"\bsde\b",
    r"\bassociate software\b",
    r"\bgraduate software\b",
    r"\bgraduate engineer\b",
    r"\bjunior (software )?(engineer|developer)\b",
    r"\bentry level (software )?(engineer|developer)\b",
    r"\bnew grad\b",
    r"\bmember of technical staff\b",
    r"\bapplication (engineer|developer)\b",
    r"\bprogrammer analyst\b",
    r"\bproduct engineer\b",
]

STACK_PATTERNS = [
    r"\bfull.?stack\b",
    r"\bbackend\b",
    r"\bback.end\b",
    r"\bfrontend\b",
    r"\bfront.end\b",
    r"\bweb developer\b",
    r"\bweb engineer\b",
    r"\bapi engineer\b",
    r"\bplatform engineer\b",
    r"\bsdk engineer\b",
    r"\bnode\.?js (engineer|developer)\b",
    r"\breact (engineer|developer)\b",
    r"\bpython (engineer|developer)\b",
    r"\bjavascript (engineer|developer)\b",
    r"\btypescript (engineer|developer)\b",
]

AI_PATTERNS = [
    r"\bai engineer\b",
    r"\bapplied ai\b",
    r"\bai/?ml engineer\b",
    r"\bml engineer\b",
    r"\bmachine learning engineer\b",
    r"\bllm engineer\b",
    r"\bgen.?ai engineer\b",
    r"\bai (software )?developer\b",
    r"\bai application\b",
    r"\bagent(ic)? engineer\b",
    r"\bforward deployed engineer\b",
]

ADJACENT_PATTERNS = [
    r"\bdata engineer\b",
    r"\bintegration engineer\b",
    r"\bsystems engineer\b",
    r"\binfrastructure engineer\b",
    r"\bperformance engineer\b",
    r"\bmobile (engineer|developer)\b",
    r"\bandroid (engineer|developer)\b",
    r"\bios (engineer|developer)\b",
]

STRICT_TARGET_ROLE_PATTERNS = [
    r"\bsoftware (engineer|developer)\b",
    r"\bsoftware development engineer\b",
    r"\bsde(?:\s|-)?(?:i|1)?\b",
    r"\bassociate software (engineer|developer)\b",
    r"\bgraduate software (engineer|developer)\b",
    r"\bjunior software (engineer|developer)\b",
    r"\bbackend (engineer|developer)\b",
    r"\bback.end (engineer|developer)\b",
    r"\bfull.?stack (engineer|developer)\b",
    r"\bfrontend (engineer|developer)\b",
    r"\bfront.end (engineer|developer)\b",
    r"\bai software (engineer|developer)\b",
    r"\bai/?ml software (engineer|developer)\b",
    r"\bapplied ai engineer\b",
    r"\bllm engineer\b",
    r"\bgen.?ai engineer\b",
    r"\bproduct engineer\b",
]

# Target families from the candidate policy that need more than a title match.
# Each is only accepted when the posting shows software-product work, so e.g.
# "Founding Designer" or an infrastructure-only staff role stays out.
GATED_TARGET_ROLE_PATTERNS = [
    r"\bai.native builder\b",
    r"\bforward.deployed (?:software |ai |full.?stack )?engineer\b",
    r"\bfounding (?:software |full.?stack |backend |frontend |ai |product )?engineer\b",
    r"\bmember (?:of )?technical staff\b",
]
GATED_TARGET_TITLE_BLOCKERS = [
    r"\binfrastructure\b", r"\bsecurity\b", r"\bresearch\b", r"\bsre\b", r"\bdev.?ops\b",
    r"\bhardware\b", r"\bmobile\b", r"\bandroid\b", r"\bios\b",
]

AI_TITLE_PATTERNS_REQUIRING_PRODUCT_FOCUS = [
    r"\bai engineer\b",
    r"\bmachine learning engineer\b",
    r"\bml engineer\b",
    r"\bai/?ml engineer\b",
]

SDK_ENGINEER_PATTERN = r"\bsdk engineer\b"

SOFTWARE_PRODUCT_FOCUS_PATTERNS = [
    r"\bsoftware\b",
    r"\bproduct\b",
    r"\bapplication\b",
    r"\bbackend\b",
    r"\bfrontend\b",
    r"\bfull.?stack\b",
    r"\bapi\b",
    r"\bdeveloper\b",
    r"\bbuild(?:ing)?\b",
    r"\bship(?:ping)?\b",
    r"\bproduction\b",
]

SDK_STACK_FOCUS_PATTERNS = [
    r"\bjavascript\b",
    r"\btypescript\b",
    r"\bnode\.?js\b",
    r"\breact\b",
    r"\bapi\b",
    r"\bweb\b",
]

PRIMARY_TITLE_EXCLUSION_PATTERNS = [
    (r"\b(?:java|golang|go|c\+\+) (?:software )?(?:engineer|developer)\b", "primary_stack_mismatch"),
    (r"\b(?:software|backend|api) (?:engineer|developer).*\b(?:java|golang|go|c\+\+)\b", "primary_stack_mismatch"),
    (r"(?<![a-z0-9])c\+\+(?![a-z0-9]).*\b(?:software )?(?:engineer|developer)\b", "primary_stack_mismatch"),
    (r"\b(?:software|backend|api) (?:engineer|developer).*(?<![a-z0-9])c\+\+(?![a-z0-9])", "primary_stack_mismatch"),
    (r"\b(?:mobile|android|ios|react native|flutter) (?:engineer|developer)\b", "mobile_primary"),
    (r"\b(?:engineer|developer).*\b(?:android|ios|react native|flutter)\b", "mobile_primary"),
    (r"\binfrastructure engineer\b", "infrastructure_primary"),
    (r"\b(?:research scientist|machine learning scientist|applied scientist)\b", "research_scientist"),
]

PRIMARY_REQUIREMENT_EXCLUSION_PATTERNS = [
    (
        r"\b(?:must have|required|requires|requirement|proficiency|expertise|strong|hands-on|experience with)"
        r"[^.\n]{0,80}\b(?:java|golang|go|c\+\+)\b",
        "primary_stack_mismatch",
    ),
    (
        r"\b(?:java|golang|go|c\+\+)\b[^.\n]{0,80}"
        r"\b(?:required|must have|proficiency|expertise|hands-on)\b",
        "primary_stack_mismatch",
    ),
    (
        r"\b(?:must have|required|requires|requirement|proficiency|expertise|strong|hands-on|experience with)"
        r"[^.\n]{0,80}(?<![a-z0-9])c\+\+(?![a-z0-9])",
        "primary_stack_mismatch",
    ),
    (
        r"(?<![a-z0-9])c\+\+(?![a-z0-9])[^.\n]{0,80}"
        r"\b(?:required|must have|proficiency|expertise|hands-on)\b",
        "primary_stack_mismatch",
    ),
    (
        r"\b(?:must have|required|requires|requirement|proficiency|expertise|strong|hands-on|experience with)"
        r"[^.\n]{0,80}\b(?:android|ios|kotlin|swift|react native|flutter)\b",
        "mobile_primary",
    ),
    (
        r"\b(?:phd|ph\.d|doctorate|published research|research publication|publications)\b"
        r"[^.\n]{0,120}\b(?:required|must|preferred|machine learning|deep learning)\b",
        "research_scientist",
    ),
]

COMPATIBLE_STACK_PATTERNS = [
    r"\bjavascript\b",
    r"\btypescript\b",
    r"\bpython\b",
    r"\bnode\.?js\b",
    r"\bnest\.?js\b",
    r"\bexpress\.?js\b",
    r"\breact\b",
    r"\bnext\.?js\b",
    r"\bfastapi\b",
]

# Titles we never want, regardless of anything else in the posting.
EXCLUDED_ROLE_PATTERNS = [
    r"\bdev.?ops\b",
    r"\bsite reliability\b",
    r"\bsre\b",
    r"\bqa\b",
    r"\bquality assurance\b",
    r"\btest engineer\b",
    r"\bautomation test\b",
    r"\bsdet\b",
    r"\btechnical support\b",
    r"\bsupport engineer\b",
    r"\bcustomer (support|success)\b",
    r"\bcustomer experience engineer\b",
    r"\bdeveloper relations\b",
    r"\bdevrel\b",
    r"\bfield engineer\b",
    r"\baccount engineer\b",
    r"\boperations engineer\b",
    r"\bonboarding\b",
    r"\bimplementation\b",
    r"\bsolutions? consultant\b",
    r"\bsolutions? engineer(?:ing)?\b",
    r"\bpresales\b",
    r"\bservice desk\b",
    r"\bsales\b",
    r"\baccount executive\b",
    r"\bbusiness development\b",
    r"\brecruit(er|ing)\b",
    r"\btalent acquisition\b",
    r"\bdata entry\b",
    r"\bsalesforce\b",
    r"\bsap\b",
    r"\bmainframe\b",
    r"\bcobol\b",
    r"\bsharepoint\b",
    r"\bnetwork engineer\b",
    r"\bsecurity analyst\b",
    r"\bbusiness analyst\b",
    r"\bproject manager\b",
    r"\bproduct manager\b",
    r"\bproduct management\b",
    r"\bscrum master\b",
    r"\bdeal desk\b",
    r"\blanguage expert\b",
    r"\bsourcer\b",
    r"\bdesigner\b",
    r"\bmarketing\b",
    r"\bfinance\b",
    r"\bhr\b",
    r"\bteacher\b",
    r"\binstructor\b",
    r"\bfaculty\b",
    # Non-engineering functions that used to slip through as "ambiguous".
    r"\bcontroller\b",
    r"\bcustomer service\b",
    r"\blegal\b",
    r"\b(?:counsel|attorney|paralegal)\b",
    r"\bhuman resources?\b",
    r"\bpeople (?:partner|operations|ops|business partner|experience)\b",
    r"\btalent (?:partner|community|acquisition|sourc\w*)\b",
    r"\bgeneralist\b",
    r"\bmarketer\b",
    r"\bstrategist\b",
    r"\beconomist\b",
    r"\bresearcher\b",
    r"\bproduct design\b",
    r"\banimator\b",
    r"\bpresident\b",
    r"\bservice operations?\b",
    r"\bwriter\b",
    r"\baccount(?:ant|ing)\b",
    r"\bquality analyst\b",
]

# Titles without an engineering head-word are only kept as "ambiguous" when
# they are genuinely unclear. Generic business-function roles should be
# filtered out even if their titles omit explicit excluded nouns like "sales".
ENGINEERING_ANCHOR_PATTERNS = [
    r"\bengineer\b",
    r"\bdeveloper\b",
    r"\bsde\b",
    r"\bsoftware\b",
    r"\bmember of technical staff\b",
    r"\bprogrammer\b",
]

GENERIC_BUSINESS_ROLE_PATTERNS = [
    r"\bassociate\b",
    r"\banalyst\b",
    r"\bspecialist\b",
    r"\bcoordinator\b",
    r"\brepresentative\b",
    r"\bpartner\b",
    r"\badministrator\b",
]

BUSINESS_FUNCTION_PATTERNS = [
    r"\bstrategy(?:\s*&|\s+and)?\s+operations\b",
    r"\banalytics?\b",
    r"\bbusiness\b",
    r"\bbusiness operations\b",
    r"\badmin(?:istration)?\b",
    r"\boperations\b",
    r"\bbusiness development\b",
    r"\bmarketing\b",
    r"\bfinance\b",
    r"\baccounting\b",
    r"\baccounts? payable\b",
    r"\bcustomer support\b",
    r"\bcustomer success\b",
    r"\brecruit(?:er|ing)\b",
    r"\btalent acquisition\b",
    r"\bcontent\b",
    r"\bcommercial\b",
    r"\bcompliance\b",
    r"\brisk\b",
    r"\bpartnerships\b",
    r"\bspend management\b",
    r"\bmoneti[sz]ation\b",
    r"\bgrowth\b",
    r"\bpayments?\b",
    r"\bresearch\b",
    r"\bsupport\b",
    r"\bworkplace\b",
    r"\bengagement\b",
]

# --- Seniority -------------------------------------------------------------
# Per the approved spec: Senior/Staff/Principal/Lead/Manager => filtered out.

SENIORITY_EXCLUDE_PATTERNS = [
    (r"\bsenior\b", "senior"),
    (r"\bsr\.?\b", "senior"),
    # "Member of Technical Staff" is an ordinary IC title at many companies,
    # so "staff" only counts as seniority when it is not preceded by "technical".
    (r"(?<!technical )\bstaff\b", "staff"),
    (r"\bprincipal\b", "principal"),
    (r"\blead\b", "lead"),
    (r"\btech(nical)? lead\b", "lead"),
    (r"\bteam lead\b", "lead"),
    (r"\barchitect\b", "architect"),
    (r"\bmanager\b", "manager"),
    (r"\bdirector\b", "director"),
    (r"\bhead of\b", "head"),
    (r"\bvp\b", "vp"),
    (r"\bvice president\b", "vp"),
    (r"\bchief\b", "chief"),
    (r"\bdistinguished\b", "distinguished"),
    (r"\bfellow\b", "fellow"),
]

# Roman/arabic level markers that imply beyond-entry level. Deliberately
# narrow: only matched as standalone level tokens so that "Web3" or
# "Python 3 Developer" never trip them.
LEVEL_TOKEN_PATTERNS = [
    (r"(?:^|[\s\-,(])(?:ii|iii|iv|v)(?:$|[\s\-,)])", "level_roman"),
    (r"\b(?:sde|swe|engineer|developer)\s*[-\s]?(?:2|3|4|5)\b", "level_numeric"),
    (r"\b(?:level|l)\s?(?:3|4|5|6|7)\b", "level_numeric"),
]

# Positive early-career signals in a title.
EARLY_CAREER_PATTERNS = [
    r"\bjunior\b",
    r"\bassociate\b",
    r"\bgraduate\b",
    r"\bnew grad\b",
    r"\bentry.level\b",
    r"\bcampus\b",
    r"\bsde.?1\b",
    r"\bsde.?i\b",
    r"\btrainee\b",
    r"\bearly career\b",
    r"\bfresher\b",
]


@dataclass(frozen=True)
class TitleAnalysis:
    """Result of classifying a job title."""

    tier: TitleTier
    matched_pattern: str | None
    seniority_token: str | None
    level_token: str | None
    early_career_signal: bool

    @property
    def is_senior(self) -> bool:
        return self.seniority_token is not None or self.level_token is not None


def _first_match(patterns: list[str], text: str) -> str | None:
    for p in patterns:
        if re.search(p, text):
            return p
    return None


def _has_engineering_anchor(text: str) -> bool:
    return _first_match(ENGINEERING_ANCHOR_PATTERNS, text) is not None


def _business_function_matches(text: str) -> list[str]:
    return [pattern for pattern in BUSINESS_FUNCTION_PATTERNS if re.search(pattern, text)]


def is_mid_level_title(normalized_title: str) -> bool:
    return bool(re.search(r"\bintermediate\b", normalized_title or ""))


def _normalize_body(text: str) -> str:
    normalized = (text or "").lower()
    normalized = re.sub(r"[^a-z0-9\.\+#/\s-]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _requirement_windows(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[\n.;]", text or "") if part.strip()]


def _has_compatible_stack(text: str) -> bool:
    return _first_match(COMPATIBLE_STACK_PATTERNS, text) is not None


def primary_role_exclusion_reason(normalized_title: str, description_text: str = "") -> str | None:
    """Detect roles that are outside this candidate's target product-SWE lane."""
    title = normalized_title or ""
    body = _normalize_body(description_text)
    for pattern, reason in PRIMARY_TITLE_EXCLUSION_PATTERNS:
        if re.search(pattern, title):
            return reason
    for window in _requirement_windows(body):
        for pattern, reason in PRIMARY_REQUIREMENT_EXCLUSION_PATTERNS:
            if re.search(pattern, window):
                if reason == "primary_stack_mismatch" and _has_compatible_stack(window):
                    continue
                return reason
    return None


def strict_target_role_match(normalized_title: str, description_text: str = "") -> str | None:
    """Return the matched strict target-role pattern, or None when not digest-worthy."""
    title = normalized_title or ""
    body = _normalize_body(description_text)
    match = _first_match(STRICT_TARGET_ROLE_PATTERNS, title)
    if match:
        return match

    ai_match = _first_match(AI_TITLE_PATTERNS_REQUIRING_PRODUCT_FOCUS, title)
    if ai_match and _first_match(SOFTWARE_PRODUCT_FOCUS_PATTERNS, body):
        return ai_match

    gated = _first_match(GATED_TARGET_ROLE_PATTERNS, title)
    if gated and not _first_match(GATED_TARGET_TITLE_BLOCKERS, title):
        if _first_match(SOFTWARE_PRODUCT_FOCUS_PATTERNS, body) or _has_compatible_stack(body):
            return gated

    if re.search(SDK_ENGINEER_PATTERN, title):
        if _first_match(SDK_STACK_FOCUS_PATTERNS, f"{title} {body}"):
            return SDK_ENGINEER_PATTERN

    return None


def _generic_business_title_match(text: str) -> str | None:
    """Detect generic non-engineering business titles.

    These roles often slipped through as "ambiguous" because their titles were
    not explicit enough to match the hard-coded exclusion list, but they still
    clearly sit outside product/software engineering.
    """
    if _has_engineering_anchor(text):
        return None

    role = _first_match(GENERIC_BUSINESS_ROLE_PATTERNS, text)
    families = _business_function_matches(text)
    if role and families:
        return f"{role}::{families[0]}"
    if len(families) >= 2:
        return f"{families[0]}::{families[1]}"
    return None


def classify_title(normalized_title: str) -> TitleAnalysis:
    """Classify a *normalized* job title into a tier plus seniority signals."""
    t = normalized_title

    seniority_token = None
    for pattern, label in SENIORITY_EXCLUDE_PATTERNS:
        if re.search(pattern, t):
            seniority_token = label
            break

    level_token = None
    for pattern, label in LEVEL_TOKEN_PATTERNS:
        if re.search(pattern, t):
            level_token = label
            break

    early = any(re.search(p, t) for p in EARLY_CAREER_PATTERNS)

    # An excluded role wins over everything: we do not want a "Senior QA" or a
    # "Junior QA" either.
    excluded = _first_match(EXCLUDED_ROLE_PATTERNS, t)
    if excluded:
        return TitleAnalysis(TitleTier.EXCLUDED, excluded, seniority_token, level_token, early)

    # An intern role without an engineering head-word (People Partner Intern,
    # Product Design Intern, ...) is not a software role. Engineering interns
    # stay and are deprioritised by the employment filter.
    if re.search(r"\bintern(?:ship)?\b", t) and not _has_engineering_anchor(t):
        return TitleAnalysis(TitleTier.EXCLUDED, "non_engineering_intern", seniority_token, level_token, early)

    for patterns, tier in (
        (CORE_SWE_PATTERNS, TitleTier.CORE_SWE),
        (AI_PATTERNS, TitleTier.AI),
        (STACK_PATTERNS, TitleTier.STACK),
        (ADJACENT_PATTERNS, TitleTier.ADJACENT),
    ):
        m = _first_match(patterns, t)
        if m:
            return TitleAnalysis(tier, m, seniority_token, level_token, early)

    generic_business = _generic_business_title_match(t)
    if generic_business:
        return TitleAnalysis(TitleTier.EXCLUDED, generic_business, seniority_token, level_token, early)

    # Unrecognised but not clearly wrong: keep it, rank it low. Optimising
    # against false negatives is an explicit design goal.
    return TitleAnalysis(TitleTier.AMBIGUOUS, None, seniority_token, level_token, early)


# --- Skills ----------------------------------------------------------------
# Aliases map surface forms found in job descriptions onto the canonical skill
# names used in profile.yaml. Keys must be lowercase.

SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "es6": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "reactjs": "react.js",
    "react": "react.js",
    "react js": "react.js",
    "nextjs": "next.js",
    "next js": "next.js",
    "nodejs": "node.js",
    "node": "node.js",
    "node js": "node.js",
    "expressjs": "express.js",
    "express": "express.js",
    "nest": "nestjs",
    "nest.js": "nestjs",
    "fast api": "fastapi",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongo": "mongodb",
    "rest": "rest apis",
    "restful": "rest apis",
    "restful apis": "rest apis",
    "rest api": "rest apis",
    "api development": "rest apis",
    "amazon web services": "aws",
    "elastic search": "elasticsearch",
    "elk": "elasticsearch",
    "oauth": "oauth 2.0",
    "oauth2": "oauth 2.0",
    "json web token": "jwt",
    "json web tokens": "jwt",
    "web socket": "websockets",
    "websocket": "websockets",
    "socket.io": "websockets",
    "large language model": "llm orchestration",
    "large language models": "llm orchestration",
    "llm": "llm orchestration",
    "llms": "llm orchestration",
    "langchain": "llm orchestration",
    "llamaindex": "llm orchestration",
    "rag": "llm orchestration",
    "model context protocol": "mcp",
    "git hub": "github",
    "containers": "docker",
    "containerisation": "docker",
    "containerization": "docker",
    "unix": "linux",
    "structured query language": "sql",
}


def canonical_skill(term: str) -> str:
    """Map a raw skill mention onto its canonical name."""
    t = term.strip().lower()
    return SKILL_ALIASES.get(t, t)

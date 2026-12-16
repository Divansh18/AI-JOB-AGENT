import pytest

from jobsearch.domain.normalize import normalize_title
from jobsearch.domain.taxonomy import (
    TitleTier,
    canonical_skill,
    classify_title,
    primary_role_exclusion_reason,
    strict_target_role_match,
)

TITLE_CASES = [
    ("Software Engineer", TitleTier.CORE_SWE, False),
    ("Software Development Engineer I", TitleTier.CORE_SWE, False),
    ("SDE 1", TitleTier.CORE_SWE, False),
    ("SDE-1, Backend", TitleTier.CORE_SWE, False),
    ("Associate Software Engineer", TitleTier.CORE_SWE, False),
    ("Graduate Software Engineer", TitleTier.CORE_SWE, False),
    ("Software Engineer - New Grad", TitleTier.CORE_SWE, False),
    ("Member of Technical Staff", TitleTier.CORE_SWE, False),
    ("Junior Developer", TitleTier.CORE_SWE, False),
    ("Full Stack Engineer", TitleTier.STACK, False),
    ("Full-Stack Developer", TitleTier.STACK, False),
    ("Backend Engineer", TitleTier.STACK, False),
    ("Front-End Developer", TitleTier.STACK, False),
    ("Node.js Developer", TitleTier.STACK, False),
    ("AI Engineer", TitleTier.AI, False),
    ("Applied AI Engineer", TitleTier.AI, False),
    ("Machine Learning Engineer", TitleTier.AI, False),
    ("Forward Deployed Engineer", TitleTier.AI, False),
    ("Data Engineer", TitleTier.ADJACENT, False),
    ("SDK Engineer - JavaScript", TitleTier.STACK, False),
    ("Associate Infrastructure Engineer", TitleTier.ADJACENT, False),
    ("Performance Engineer - Benchmarking", TitleTier.ADJACENT, False),
    # senior variants: tier is preserved, seniority flag is what excludes
    ("Senior Software Engineer", TitleTier.CORE_SWE, True),
    ("Sr. Backend Engineer", TitleTier.STACK, True),
    ("Staff Engineer", TitleTier.AMBIGUOUS, True),
    ("Principal Software Engineer", TitleTier.CORE_SWE, True),
    ("Engineering Manager", TitleTier.AMBIGUOUS, True),
    ("Tech Lead", TitleTier.AMBIGUOUS, True),
    ("Software Engineer II", TitleTier.CORE_SWE, True),
    ("Backend Engineer III", TitleTier.STACK, True),
    ("Director of Engineering", TitleTier.AMBIGUOUS, True),
    ("Head of Platform", TitleTier.AMBIGUOUS, True),
    ("Intermediate Backend Engineer", TitleTier.STACK, False),
    # never-target roles
    ("QA Engineer", TitleTier.EXCLUDED, False),
    ("SDET", TitleTier.EXCLUDED, False),
    ("DevOps Engineer", TitleTier.EXCLUDED, False),
    ("Site Reliability Engineer", TitleTier.EXCLUDED, False),
    ("Salesforce Developer", TitleTier.EXCLUDED, False),
    ("Product Manager", TitleTier.EXCLUDED, True),
    ("Technical Recruiter", TitleTier.EXCLUDED, False),
    ("Business Analyst", TitleTier.EXCLUDED, False),
    ("Intermediate Support Engineer", TitleTier.EXCLUDED, False),
    ("Customer Experience Engineer, L1", TitleTier.EXCLUDED, False),
    ("Developer Relations Engineer", TitleTier.EXCLUDED, False),
    ("AI Field Engineer - Enterprise", TitleTier.EXCLUDED, False),
    ("Value Solutions Engineer (Inside Presales - America Region)", TitleTier.EXCLUDED, False),
    ("Solution Engineering", TitleTier.EXCLUDED, False),
    ("Solution Engineer - Insurance & Asset Management", TitleTier.EXCLUDED, False),
    ("Service Desk Specialist", TitleTier.EXCLUDED, False),
    ("Strategy and Operations Associate", TitleTier.EXCLUDED, False),
    ("Associate - Monetisation", TitleTier.EXCLUDED, False),
    ("Accounts Payable, Spend Management Coordinator", TitleTier.EXCLUDED, False),
    ("Analyst (Supply Analytics, Bangkok-based, Relocation provided)", TitleTier.EXCLUDED, False),
    ("PPSL- Product Management- Devices", TitleTier.EXCLUDED, False),
    ("Deal Desk", TitleTier.EXCLUDED, False),
    ("Intern - Admin and Operations", TitleTier.EXCLUDED, False),
    ("Product Research Specialist (W from Groww)", TitleTier.EXCLUDED, False),
    ("Language Expert - Taiwan (Bangkok Based)", TitleTier.EXCLUDED, False),
    ("Creative Sourcer", TitleTier.EXCLUDED, False),
    ("growth and business - max and wallet", TitleTier.EXCLUDED, False),
    ("Workplace & Engagement Coordinator", TitleTier.EXCLUDED, False),
]


@pytest.mark.parametrize("title,tier,is_senior", TITLE_CASES, ids=[c[0] for c in TITLE_CASES])
def test_classify_title(title, tier, is_senior):
    a = classify_title(normalize_title(title))
    assert a.tier == tier, f"{title!r} -> {a.tier}"
    assert a.is_senior == is_senior, f"{title!r} seniority -> {a.seniority_token}/{a.level_token}"


def test_level_tokens_do_not_false_positive():
    """Version numbers and tech names must not read as seniority levels."""
    for title in ["Web3 Engineer", "Python 3 Developer", "Vue 3 Frontend Engineer",
                  "React Native Engineer", "AI/ML Engineer"]:
        a = classify_title(normalize_title(title))
        assert not a.is_senior, f"{title!r} wrongly flagged senior ({a.level_token})"


def test_early_career_signals():
    for title in ["Graduate Engineer", "Associate Software Engineer", "SDE 1",
                  "Software Engineer - New Grad", "Junior Backend Developer"]:
        assert classify_title(normalize_title(title)).early_career_signal, title


def test_engineering_titles_with_business_context_are_not_excluded():
    for title, tier in [
        ("Product Engineer - Manufacturing Operations", TitleTier.CORE_SWE),
        ("Software Engineer, Monetization", TitleTier.CORE_SWE),
        ("Software Engineer, Growth", TitleTier.CORE_SWE),
        ("Software Engineer, Analytics Platform", TitleTier.CORE_SWE),
        ("Research Software Engineer", TitleTier.CORE_SWE),
        ("Associate Infrastructure Engineer", TitleTier.ADJACENT),
        ("Business Systems Developer", TitleTier.AMBIGUOUS),
    ]:
        analysis = classify_title(normalize_title(title))
        assert analysis.tier == tier, title


@pytest.mark.parametrize("title", [
    "Software Engineer",
    "SDE I",
    "SDE-1 Backend",
    "Backend Engineer",
    "Full Stack Developer",
    "Frontend Engineer",
    "Associate Software Engineer",
    "Graduate Software Engineer",
    "Applied AI Engineer",
    "LLM Engineer",
    "Product Engineer",
    "SDK Engineer - JavaScript",
])
def test_strict_target_role_match_accepts_candidate_targets(title):
    assert strict_target_role_match(
        normalize_title(title),
        "Build product features with TypeScript, Node.js, React and APIs.",
    ), title


@pytest.mark.parametrize("title", [
    "Data Engineer",
    "Associate Infrastructure Engineer",
    "Business Systems Developer",
    "Platform Engineer",
    "Customer Engineer",
])
def test_strict_target_role_match_rejects_adjacent_or_ambiguous_titles(title):
    assert not strict_target_role_match(
        normalize_title(title),
        "Build product features with TypeScript, Node.js, React and APIs.",
    ), title


@pytest.mark.parametrize("title,description,reason", [
    ("Java Developer", "Build backend services.", "primary_stack_mismatch"),
    ("Backend Engineer - Golang", "Build backend services.", "primary_stack_mismatch"),
    ("Software Engineer, C++", "Build backend services.", "primary_stack_mismatch"),
    ("Mobile Engineer, Android", "Build mobile apps.", "mobile_primary"),
    ("Associate Infrastructure Engineer", "Operate infrastructure.", "infrastructure_primary"),
    ("Machine Learning Scientist", "Published research required.", "research_scientist"),
    ("Backend Engineer", "Must have strong Java experience for backend services.", "primary_stack_mismatch"),
])
def test_primary_role_exclusion_reason_detects_non_target_primary_roles(title, description, reason):
    assert primary_role_exclusion_reason(normalize_title(title), description) == reason


def test_primary_role_exclusion_does_not_confuse_javascript_with_java():
    assert primary_role_exclusion_reason(
        normalize_title("Backend Engineer"),
        "Must have strong JavaScript and TypeScript experience.",
    ) is None


@pytest.mark.parametrize("description", [
    "Proficiency in Java/TypeScript/Python and good problem-solving skills.",
    "Proficiency in one or more general-purpose languages like Java, C/C++, Scala, Python.",
    "Experience with Go is a plus; production work is primarily Python and TypeScript.",
])
def test_primary_role_exclusion_allows_mixed_stack_when_target_stack_is_explicit(description):
    assert primary_role_exclusion_reason(normalize_title("Software Engineer"), description) is None


@pytest.mark.parametrize("description", [
    "Must have strong Java and Spring Boot experience for backend services.",
    "Required hands-on Golang experience building production services.",
    "Expertise with C++ required for low-level systems.",
])
def test_primary_role_exclusion_rejects_clear_primary_incompatible_stack(description):
    assert primary_role_exclusion_reason(
        normalize_title("Backend Engineer"),
        description,
    ) == "primary_stack_mismatch"


@pytest.mark.parametrize("raw,canonical", [
    ("JS", "javascript"), ("ReactJS", "react.js"), ("Node", "node.js"),
    ("Postgres", "postgresql"), ("RESTful APIs", "rest apis"),
    ("LangChain", "llm orchestration"), ("OAuth2", "oauth 2.0"),
    ("Model Context Protocol", "mcp"), ("Elastic Search", "elasticsearch"),
])
def test_skill_aliases(raw, canonical):
    assert canonical_skill(raw) == canonical


@pytest.mark.parametrize("title", [
    "AI Native Builder - Frontend",
    "Forward Deployed Engineer",
    "Forward Deployed Software Engineer",
    "Founding Engineer",
    "Founding Full-Stack Engineer",
    "Member of Technical Staff - Platform Eng",
    "Member Technical Staff - Product Eng",
    "Applied AI Engineer",
    "AI Engineer",
])
def test_strict_target_role_match_accepts_ai_startup_target_families(title):
    assert strict_target_role_match(
        normalize_title(title),
        "Build product features and APIs with Python, TypeScript and React.",
    ), title


@pytest.mark.parametrize("title", [
    "Member Technical Staff - Cloud Infrastructure",
    "Member of Technical Staff, Security",
    "Founding Designer",
    "Forward Deployed Strategist",
    "Threat Research Engineer",
    "Product Security Engineer",
])
def test_strict_target_role_match_still_rejects_non_software_variants(title):
    assert not strict_target_role_match(
        normalize_title(title),
        "Build product features and APIs with Python, TypeScript and React.",
    ), title


def test_gated_target_roles_need_software_work_in_the_description():
    assert not strict_target_role_match(
        normalize_title("Founding Engineer"), "Own the sales pipeline and customer relationships.")

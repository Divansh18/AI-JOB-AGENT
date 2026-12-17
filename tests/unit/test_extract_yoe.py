"""YOE grading is the most correctness-sensitive rule in the system."""

from pathlib import Path

import pytest
import yaml

from jobsearch.domain.extract import YoeVerdict, extract_yoe

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "yoe_snippets.yaml"
CASES = yaml.safe_load(FIXTURES.read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["text"][:45])
def test_yoe_verdicts(case):
    result = extract_yoe(case["text"])
    assert result.verdict.value == case["verdict"], (
        f"{case['text']!r}\n  expected {case['verdict']}, got {result.verdict.value} "
        f"(required_min={result.required_min}, preferred_min={result.preferred_min})"
    )


def test_hard_high_is_the_only_excluding_verdict():
    """Policy: hard_high is still the only excluding verdict."""
    from jobsearch.config.schemas import Filters

    assert Filters().experience.exclude_verdicts == ["hard_high"]
    kept = {YoeVerdict.STRONG, YoeVerdict.OK, YoeVerdict.PENALTY,
            YoeVerdict.SOFT_HIGH, YoeVerdict.UNKNOWN}
    assert YoeVerdict.HARD_HIGH not in kept


def test_fresher_cue_overrides_high_requirement():
    text = ("We are hiring freshers. Some senior openings require 8+ years of experience.")
    assert extract_yoe(text).verdict == YoeVerdict.STRONG


def test_range_with_two_year_required_minimum_is_kept_without_bonus():
    r = extract_yoe("2-6 years of experience required")
    assert r.required_min == 2
    assert r.verdict == YoeVerdict.OK


def test_range_with_three_year_required_minimum_is_too_high():
    r = extract_yoe("3-6 years of experience required")
    assert r.required_min == 3
    assert r.verdict == YoeVerdict.HARD_HIGH


def test_required_range_with_entry_minimum_under_two_is_accepted_but_not_always_bonus():
    assert extract_yoe("0-2 years of backend experience.").verdict == YoeVerdict.STRONG
    assert extract_yoe("1-2 years of backend experience.").verdict == YoeVerdict.STRONG
    assert extract_yoe("0-3 years of backend experience.").verdict == YoeVerdict.OK


def test_fresher_language_does_not_override_real_required_minimum():
    result = extract_yoe("Freshers may apply, but this role requires minimum 3 years of experience.")
    assert result.verdict == YoeVerdict.HARD_HIGH


def test_empty_and_none_are_unknown():
    assert extract_yoe("").verdict == YoeVerdict.UNKNOWN
    assert extract_yoe(None).verdict == YoeVerdict.UNKNOWN

import pytest

from critic_refiner.problem import DEFAULT_RUBRIC
from critic_refiner.scoring import (
    ConsensusBrief,
    Critique,
    JSONExtractionError,
    Judgment,
    RedTeamReport,
    ValidationError,
    extract_json,
)
from critic_refiner.scoring.models import clamp_score, requirement_ids


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Sure! Here it is:\n{"a": 1}\nHope that helps.',
        '{"a": 1,}',
        'prefix {"note": "a } inside a string", "a": 1} suffix',
    ],
)
def test_extract_json_variants(text):
    assert extract_json(text)["a"] == 1


def test_extract_json_failure():
    with pytest.raises(JSONExtractionError):
        extract_json("no json here")


def test_clamp_and_ids():
    assert clamp_score(14) == 10.0 and clamp_score("0") == 1.0 and clamp_score(7.26) == 7.3
    with pytest.raises(ValidationError):
        clamp_score("high")
    assert requirement_ids(["fr-2", "NFR-3", "bogus", "FR-2"]) == ("FR-2", "NFR-3")
    assert requirement_ids("see C-4 and FR-1") == ("C-4", "FR-1")


def test_rubric_critique_requires_all_owned_criteria():
    data = {"scores": {"resilience": {"score": 6}}, "action_items": []}
    with pytest.raises(ValidationError):
        Critique.parse_rubric(data, author="x", criteria=["resilience", "operability"])


def test_rubric_critique_sorts_and_limits_items():
    data = {
        "scores": {"resilience": {"score": 6, "missing": ["NFR-3"]}, "operability": 4},
        "action_items": [
            {"priority": "P2", "issue": "minor", "suggestion": "s"},
            {"priority": "P0", "issue": "major", "suggestion": "s", "requirement_ids": ["NFR-3"]},
            {"priority": "P1", "issue": "mid", "suggestion": "s"},
        ],
    }
    critique = Critique.parse_rubric(data, author="sre", criteria=["resilience", "operability"], limit=2)
    assert [a.priority for a in critique.action_items] == ["P0", "P1"]
    assert critique.action_items[0].sources == ("sre",)
    assert critique.overall(DEFAULT_RUBRIC) == pytest.approx((0.15 * 6 + 0.10 * 4) / 0.25, abs=0.01)


def test_judgment_fills_missing_scenarios_as_fail():
    data = {
        "scores": {k: {"score": 5} for k in DEFAULT_RUBRIC.keys},
        "scenarios": [{"id": "HS-1", "verdict": "pass"}, {"id": "HS-9", "verdict": "pass"}],
    }
    j = Judgment.parse(data, rubric=DEFAULT_RUBRIC, scenario_ids=["HS-1", "HS-2"])
    assert j.weighted_score == 5.0
    assert [s.verdict for s in j.scenarios] == ["pass", "fail"]
    assert j.scenario_pass_rate == 0.5


def test_judgment_combine_averages():
    def make(score, verdict):
        return Judgment.parse(
            {"scores": {k: {"score": score} for k in DEFAULT_RUBRIC.keys},
             "scenarios": [{"id": "HS-1", "verdict": verdict}]},
            rubric=DEFAULT_RUBRIC, scenario_ids=["HS-1"],
        )

    combined = Judgment.combine([make(4, "fail"), make(6, "pass"), make(8, "pass")], DEFAULT_RUBRIC)
    assert combined.weighted_score == 6.0 and combined.samples == 3
    assert combined.scenarios[0].verdict == "pass"


def test_red_team_and_brief_parsing():
    rt = RedTeamReport.parse(
        {"scenarios": [{"title": "t", "severity": "weird", "requirement_ids": ["NFR-3"]}] * 5},
        author="rt", round_no=2, limit=3,
    )
    assert len(rt.scenarios) == 3 and rt.scenarios[0].id == "RT-2.1" and rt.scenarios[0].severity == "high"
    brief = ConsensusBrief.parse(
        {"action_items": [{"priority": "P0", "issue": "i", "change": "c"}] * 9,
         "conflicts": [{"between": ["a", "b"], "issue": "x", "resolution": "y"}]},
        author="mod", limit=4,
    )
    assert len(brief.action_items) == 4 and brief.action_items[0].id == "A1"
    with pytest.raises(ValidationError):
        ConsensusBrief.parse({"action_items": []}, author="mod", limit=4)

"""End-to-end runs on the offline simulator."""

import asyncio
import json

import pytest

from critic_refiner.agents.base import Agent, AgentOutputError
from critic_refiner.cli import main
from critic_refiner.config import Settings
from critic_refiner.llm.base import LLMClient, LLMResponse
from critic_refiner.llm.factory import build_router
from critic_refiner.orchestration import Experiment, PostKind
from critic_refiner.problem import ATLAS_PAY, DEFAULT_RUBRIC
from critic_refiner.prompting import Prompt
from critic_refiner.reporting import new_run_dir, write_run


def run(**env):
    settings = Settings.from_env({"CR_PROVIDER": "mock", **env}).validate()
    exp = Experiment(settings, build_router(settings), ATLAS_PAY, DEFAULT_RUBRIC)
    return asyncio.run(exp.run())


def test_all_conditions_share_v1_and_improve():
    result = run(CR_ROUNDS="4")
    starts = {c.start for c in result.conditions}
    assert len(starts) == 1  # same draft, same first judgment
    for c in result.conditions:
        assert c.error is None
        assert c.final >= c.start
        assert c.records[0].leniency_gap is not None
    assert [p.author for p in result.blackboard.query(kind=PostKind.PLAN)] == ["architect"]


def test_panel_runs_every_phase():
    result = run(CR_CONDITIONS="panel", CR_ROUNDS="2")
    kinds = [p.kind for p in result.blackboard.query(condition="panel", round=1)]
    for kind in (PostKind.RED_TEAM, PostKind.CRITIQUE, PostKind.VOTES, PostKind.BRIEF, PostKind.FEEDBACK):
        assert kind in kinds
    critics = {p.author for p in result.blackboard.query(kind=PostKind.CRITIQUE, condition="panel")}
    assert critics == {"ledger-critic", "scale-critic", "sre-critic", "compliance-critic", "delivery-critic"}
    assert result.usage["moderator"]["calls"] == 1


def test_no_debate_skips_votes():
    result = run(CR_CONDITIONS="panel", CR_ROUNDS="2", CR_PANEL_DEBATE="false")
    assert not result.blackboard.query(kind=PostKind.VOTES)


def test_single_round_means_no_revisions():
    result = run(CR_ROUNDS="1", CR_CONDITIONS="rubric")
    assert len(result.condition("rubric").records) == 1


def test_judge_samples_are_combined():
    result = run(CR_ROUNDS="2", CR_CONDITIONS="baseline", CR_JUDGE_SAMPLES="3")
    assert result.condition("baseline").records[0].judgment.samples == 3


def test_artifacts_are_written(tmp_path):
    result = run(CR_ROUNDS="3")
    out = write_run(result, ATLAS_PAY, DEFAULT_RUBRIC, new_run_dir(tmp_path, "mock"))
    report = (out / "report.md").read_text()
    assert "Simulated run" in report and "| panel |" in report
    data = json.loads((out / "results.json").read_text())
    assert data["settings"]["api_key"] == "not set"
    assert (out / "designs" / "shared" / "v1.md").exists()
    assert (out / "designs" / "panel" / "v2.md").exists()
    assert "HS-1" in (out / "problem.md").read_text()


def test_cli_mock_run(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = main(["--mock", "--rounds", "2", "--quiet", "--plain", "--output-dir", str(tmp_path / "runs")])
    assert code == 0
    assert "Report:" not in capsys.readouterr().out  # quiet hides the path line
    assert list((tmp_path / "runs").glob("*-mock/report.md"))


def test_cli_info_commands(capsys):
    assert main(["problem"]) == 0 and "Atlas Pay" in capsys.readouterr().out
    assert main(["conditions"]) == 0 and "panel" in capsys.readouterr().out


def test_cli_reports_missing_key(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CR_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["run", "--env-file", str(tmp_path / "missing.env")]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


class FlakyClient(LLMClient):
    """Returns junk first, then valid JSON: exercises the repair loop."""

    def __init__(self, replies):
        super().__init__("flaky")
        self.replies = list(replies)
        self.prompts = []

    async def complete(self, request):
        self.prompts.append(request.prompt)
        return LLMResponse(text=self.replies.pop(0), model=self.model)


def test_agent_repairs_bad_json():
    client = FlakyClient(["not json", '{"value": 3}'])
    agent = Agent("a", client, temperature=0)

    def parse(d):
        return d["value"]

    assert asyncio.run(agent._call_json(Prompt("s", "u"), parse)) == 3
    assert "REPAIR" in client.prompts[1]


def test_agent_gives_up_after_repairs():
    agent = Agent("a", FlakyClient(["x", "y", "z"]), temperature=0, repair_attempts=2)
    with pytest.raises(AgentOutputError):
        asyncio.run(agent._call_json(Prompt("s", "u"), lambda d: d))

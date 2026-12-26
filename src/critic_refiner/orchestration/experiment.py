"""Run the controlled experiment.

Every condition starts from the *same* plan, the *same* version-1 design and
the *same* version-1 judgment, and they run concurrently. Only the feedback
strategy differs, so differences in the judge's trajectory can be attributed
to how feedback was produced.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from statistics import mean

from ..agents.authors import ArchitectAgent, DesignDoc, RefinerAgent
from ..agents.judge import JudgeAgent
from ..config import Settings
from ..llm.base import UsageTracker
from ..llm.factory import ModelRouter
from ..problem.rubric import Rubric
from ..problem.statement import ProblemStatement
from ..scoring.aggregate import improvement, leniency_gap
from ..scoring.models import ArchitecturePlan, Judgment
from .blackboard import Blackboard, Post, PostKind
from .strategies import STRATEGIES, StrategyContext

log = logging.getLogger(__name__)


@dataclass
class RoundRecord:
    round: int
    judgment: Judgment
    design: DesignDoc
    critic_score: float | None = None
    critic_scores: dict[str, float] = field(default_factory=dict)
    action_items: int = 0
    disagreement: float = 0.0
    leniency_gap: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "round": self.round,
            "judge_score": self.judgment.weighted_score,
            "judge_scores": {k: v.score for k, v in self.judgment.scores.items()},
            "scenario_pass_rate": self.judgment.scenario_pass_rate,
            "scenarios": {s.id: s.verdict for s in self.judgment.scenarios},
            "critic_score": self.critic_score,
            "critic_scores": self.critic_scores,
            "leniency_gap": self.leniency_gap,
            "action_items": self.action_items,
            "critic_disagreement": self.disagreement,
            "missing_sections": list(self.design.missing_sections),
            "untraced_requirements": list(self.design.untraced_requirements),
        }


@dataclass
class ConditionResult:
    name: str
    summary: str
    records: list[RoundRecord] = field(default_factory=list)
    stop_reason: str = ""
    error: str | None = None
    elapsed_s: float = 0.0

    @property
    def judge_series(self) -> list[float]:
        return [r.judgment.weighted_score for r in self.records]

    @property
    def start(self) -> float | None:
        return self.judge_series[0] if self.records else None

    @property
    def final(self) -> float | None:
        return self.judge_series[-1] if self.records else None

    @property
    def delta(self) -> float:
        return improvement(self.judge_series)

    @property
    def mean_leniency_gap(self) -> float | None:
        gaps = [r.leniency_gap for r in self.records if r.leniency_gap is not None]
        return round(mean(gaps), 2) if gaps else None

    @property
    def final_pass_rate(self) -> float | None:
        return self.records[-1].judgment.scenario_pass_rate if self.records else None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "summary": self.summary,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "elapsed_s": round(self.elapsed_s, 2),
            "judge_series": self.judge_series,
            "delta": self.delta,
            "mean_leniency_gap": self.mean_leniency_gap,
            "final_scenario_pass_rate": self.final_pass_rate,
            "rounds": [r.to_dict() for r in self.records],
        }


@dataclass
class ExperimentResult:
    started_at: str
    finished_at: str
    settings: dict[str, object]
    models: dict[str, str]
    problem_key: str
    plan: ArchitecturePlan
    conditions: list[ConditionResult]
    usage: dict[str, dict[str, float]]
    usage_totals: dict[str, float]
    blackboard: Blackboard

    def condition(self, name: str) -> ConditionResult:
        for c in self.conditions:
            if c.name == name:
                return c
        raise KeyError(name)

    def to_dict(self) -> dict[str, object]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "settings": self.settings,
            "models": self.models,
            "problem": self.problem_key,
            "conditions": [c.to_dict() for c in self.conditions],
            "usage": self.usage,
            "usage_totals": self.usage_totals,
        }


class Experiment:
    def __init__(
        self,
        settings: Settings,
        router: ModelRouter,
        problem: ProblemStatement,
        rubric: Rubric,
        *,
        on_post: Callable[[Post], None] | None = None,
    ) -> None:
        self.settings = settings
        self.router = router
        self.problem = problem
        self.rubric = rubric
        self.tracker = UsageTracker()
        self.blackboard = Blackboard()
        if on_post:
            self.blackboard.subscribe(on_post)

    def _judge(self) -> JudgeAgent:
        return JudgeAgent("judge", self.router.judge, temperature=self.settings.judge_temperature,
                          samples=self.settings.judge_samples, tracker=self.tracker)

    def _refiner(self, condition: str) -> RefinerAgent:
        return RefinerAgent(f"refiner[{condition}]", self.router.refiner,
                            temperature=self.settings.refiner_temperature, tracker=self.tracker)

    def _post_design(self, design: DesignDoc, condition: str, refs: Sequence[str] = ()) -> Post:
        return self.blackboard.publish(
            PostKind.DESIGN, author="refiner", condition=condition, round=design.version, content=design.text,
            data={"missing_sections": list(design.missing_sections),
                  "untraced_requirements": list(design.untraced_requirements)},
            refs=refs,
        )

    def _post_judgment(self, judgment: Judgment, condition: str, round_no: int, ref: str) -> None:
        self.blackboard.publish(
            PostKind.JUDGMENT, author="judge", condition=condition, round=round_no,
            content=judgment.verdict,
            data={"weighted": judgment.weighted_score, "pass_rate": judgment.scenario_pass_rate,
                  "scores": {k: v.score for k, v in judgment.scores.items()}},
            refs=[ref],
        )

    def _should_stop(self, records: list[RoundRecord]) -> str | None:
        if records[-1].judgment.weighted_score >= self.settings.target_score:
            return f"target score {self.settings.target_score} reached"
        series = [r.judgment.weighted_score for r in records]
        recent = [b - a for a, b in zip(series, series[1:])][-self.settings.patience:]
        if len(recent) == self.settings.patience and all(d < self.settings.min_improvement for d in recent):
            return f"plateau (< {self.settings.min_improvement} gain for {self.settings.patience} rounds)"
        return None

    async def run(self) -> ExperimentResult:
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        architect = ArchitectAgent("architect", self.router.refiner, temperature=0.4, tracker=self.tracker)
        plan = await architect.plan(self.problem, self.rubric)
        plan_post = self.blackboard.publish(
            PostKind.PLAN, author="architect", condition="shared", round=0, content=plan.render(),
            data={"workstreams": len(plan.workstreams)},
        )
        v1 = await self._refiner("shared").draft(self.problem, plan)
        v1_post = self._post_design(v1, "shared", [plan_post.id])
        j1 = await self._judge().evaluate(self.problem, self.rubric, v1)
        self._post_judgment(j1, "shared", 1, v1_post.id)

        outcomes = await asyncio.gather(
            *(self._run_condition(name, v1, v1_post, j1) for name in self.settings.conditions),
            return_exceptions=True,
        )
        conditions: list[ConditionResult] = []
        for name, outcome in zip(self.settings.conditions, outcomes):
            if isinstance(outcome, BaseException):
                log.error("condition %s failed: %s", name, outcome)
                conditions.append(ConditionResult(name, STRATEGIES[name].summary, error=str(outcome),
                                                  stop_reason="error"))
            else:
                conditions.append(outcome)

        return ExperimentResult(
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            settings=self.settings.redacted(),
            models=self.router.models(),
            problem_key=self.problem.key,
            plan=plan,
            conditions=conditions,
            usage=self.tracker.snapshot(),
            usage_totals=self.tracker.totals(),
            blackboard=self.blackboard,
        )

    async def _run_condition(
        self, name: str, v1: DesignDoc, v1_post: Post, j1: Judgment
    ) -> ConditionResult:
        t0 = time.perf_counter()
        strategy_cls = STRATEGIES[name]
        strategy = strategy_cls(StrategyContext(self.problem, self.rubric, self.settings, self.router,
                                                self.tracker, self.blackboard))
        refiner, judge = self._refiner(name), self._judge()
        result = ConditionResult(name, strategy_cls.summary)
        result.records.append(RoundRecord(1, j1, v1))
        design, design_post = v1, v1_post
        result.stop_reason = self._should_stop(result.records) or ""

        for round_no in range(2, self.settings.rounds + 1):
            if result.stop_reason:
                break
            fb = await strategy.feedback(design, design_post.id)
            last = result.records[-1]
            last.critic_score, last.critic_scores = fb.critic_score, fb.critic_scores
            last.action_items, last.disagreement = fb.action_items, fb.disagreement
            last.leniency_gap = leniency_gap(fb.critic_score, last.judgment)
            fb_post = self.blackboard.publish(
                PostKind.FEEDBACK, author=name, condition=name, round=design.version, content=fb.text,
                data={"critic_score": fb.critic_score, "action_items": fb.action_items},
                refs=[design_post.id],
            )

            design = await refiner.revise(self.problem, design, fb.text, condition=name)
            design_post = self._post_design(design, name, [fb_post.id])
            judgment = await judge.evaluate(self.problem, self.rubric, design)
            self._post_judgment(judgment, name, round_no, design_post.id)
            result.records.append(RoundRecord(round_no, judgment, design))
            result.stop_reason = self._should_stop(result.records) or ""

        result.stop_reason = result.stop_reason or f"completed {self.settings.rounds} rounds"
        result.elapsed_s = time.perf_counter() - t0
        return result

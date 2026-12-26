"""Experimental conditions: how feedback is produced for each revision.

- ``baseline``: one generalist critic, no rubric.
- ``rubric``: one critic owning the whole anchored rubric.
- ``panel``: the collaborative condition. A red team attacks the design first;
  five specialists each review only the criteria they own, with the red-team
  scenarios in hand; they cross-examine each other's action items; a
  moderator merges everything, decides conflicts and writes one brief.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

from ..agents.authors import DesignDoc
from ..agents.reviewers import CriticAgent, ModeratorAgent, RedTeamAgent
from ..agents.roster import GENERALIST_PERSONA, PANEL, RUBRIC_CRITIC_PERSONA
from ..config import Settings
from ..llm.base import UsageTracker
from ..llm.factory import ModelRouter
from ..problem.rubric import Rubric
from ..problem.statement import ProblemStatement
from ..scoring.aggregate import disagreement, merge_critiques
from ..scoring.models import Critique, RedTeamScenario, Vote
from .blackboard import Blackboard, PostKind
from .feedback import format_brief, format_critique

log = logging.getLogger(__name__)


@dataclass
class StrategyContext:
    problem: ProblemStatement
    rubric: Rubric
    settings: Settings
    router: ModelRouter
    tracker: UsageTracker
    blackboard: Blackboard


@dataclass
class FeedbackResult:
    text: str
    critic_score: float | None
    critic_scores: dict[str, float] = field(default_factory=dict)
    action_items: int = 0
    disagreement: float = 0.0


class Strategy(ABC):
    name: ClassVar[str]
    summary: ClassVar[str]

    def __init__(self, ctx: StrategyContext) -> None:
        self.ctx = ctx

    def _critic(self, name: str, persona: str, criteria, *, panel: bool = False, max_items: int = 6) -> CriticAgent:
        return CriticAgent(
            name,
            self.ctx.router.critic,
            persona=persona,
            criteria=criteria,
            panel=panel,
            max_items=max_items,
            temperature=self.ctx.settings.critic_temperature,
            tracker=self.ctx.tracker,
        )

    def _post_critique(self, critique: Critique, design: DesignDoc, ref: str) -> None:
        self.ctx.blackboard.publish(
            PostKind.CRITIQUE,
            author=critique.author,
            condition=self.name,
            round=design.version,
            content=format_critique(critique),
            data={"scores": {k: s.score for k, s in critique.scores.items()},
                  "action_items": len(critique.action_items)},
            refs=[ref],
        )

    @abstractmethod
    async def feedback(self, design: DesignDoc, design_post_id: str) -> FeedbackResult: ...


class SingleCriticStrategy(Strategy):
    critic_name: ClassVar[str]
    persona: ClassVar[str]
    with_rubric: ClassVar[bool]

    def __init__(self, ctx: StrategyContext) -> None:
        super().__init__(ctx)
        criteria = ctx.rubric.keys if self.with_rubric else None
        self.critic = self._critic(self.critic_name, self.persona, criteria, max_items=ctx.settings.max_action_items)

    async def feedback(self, design: DesignDoc, design_post_id: str) -> FeedbackResult:
        critique = await self.critic.critique(self.ctx.problem, self.ctx.rubric, design, condition=self.name)
        self._post_critique(critique, design, design_post_id)
        return FeedbackResult(
            text=format_critique(critique),
            critic_score=critique.overall(self.ctx.rubric),
            critic_scores={k: s.score for k, s in critique.scores.items()},
            action_items=len(critique.action_items),
        )


class BaselineStrategy(SingleCriticStrategy):
    name = "baseline"
    summary = "One generalist critic, free-form feedback, no rubric."
    critic_name = "generalist"
    persona = GENERALIST_PERSONA
    with_rubric = False


class RubricStrategy(SingleCriticStrategy):
    name = "rubric"
    summary = "One critic scoring the full anchored rubric."
    critic_name = "rubric-critic"
    persona = RUBRIC_CRITIC_PERSONA
    with_rubric = True


class PanelStrategy(Strategy):
    name = "panel"
    summary = "Red team, five specialist critics with cross-review, and a moderator's consensus brief."

    def __init__(self, ctx: StrategyContext) -> None:
        super().__init__(ctx)
        s = ctx.settings
        self.red_team = RedTeamAgent("red-team", ctx.router.critic, limit=3,
                                     temperature=max(s.critic_temperature, 0.6), tracker=ctx.tracker)
        self.critics = [
            self._critic(spec.name, spec.persona, spec.criteria, panel=True, max_items=3) for spec in PANEL
        ]
        self.moderator = ModeratorAgent("moderator", ctx.router.critic, limit=s.max_action_items,
                                        temperature=s.critic_temperature, tracker=ctx.tracker)
        self.history: list[RedTeamScenario] = []

    async def feedback(self, design: DesignDoc, design_post_id: str) -> FeedbackResult:
        ctx, bb = self.ctx, self.ctx.blackboard

        # Phase 1: the red team attacks first, so every specialist reviews with its scenarios in hand.
        report = await self.red_team.attack(ctx.problem, ctx.rubric, design, previous=self.history)
        self.history.extend(report.scenarios)
        rt_post = bb.publish(
            PostKind.RED_TEAM, author=self.red_team.name, condition=self.name, round=design.version,
            content="\n".join(s.render() for s in report.scenarios),
            data={"scenarios": len(report.scenarios)}, refs=[design_post_id],
        )

        # Phase 2: specialists review their own criteria in parallel. One failure doesn't sink the round.
        outcomes = await asyncio.gather(
            *(c.critique(ctx.problem, ctx.rubric, design, condition=self.name, red_team=report.scenarios)
              for c in self.critics),
            return_exceptions=True,
        )
        critiques: list[Critique] = []
        for critic, outcome in zip(self.critics, outcomes):
            if isinstance(outcome, BaseException):
                log.error("%s failed this round: %s", critic.name, outcome)
                continue
            critiques.append(outcome)
            self._post_critique(outcome, design, rt_post.id)
        if not critiques:
            raise RuntimeError("every panel critic failed this round")

        # Phase 3: cross-examination. Each specialist votes on the others' items.
        votes: list[Vote] = []
        if ctx.settings.panel_debate:
            all_items = [item for c in critiques for item in c.action_items]
            voters = [c for c in self.critics if any(cr.author == c.name for cr in critiques)]
            vote_sets = await asyncio.gather(*(v.cross_review(design, all_items) for v in voters),
                                             return_exceptions=True)
            for voter, result in zip(voters, vote_sets):
                if isinstance(result, BaseException):
                    log.error("%s cross-review failed: %s", voter.name, result)
                    continue
                votes.extend(result)
            bb.publish(
                PostKind.VOTES, author="panel", condition=self.name, round=design.version,
                content="\n".join(f"{v.voter} {v.stance}s {v.item_id}: {v.reason}" for v in votes) or "(none)",
                data={"endorse": sum(v.stance == "endorse" for v in votes),
                      "object": sum(v.stance == "object" for v in votes)},
            )

        # Phase 4: the moderator merges, decides conflicts and writes one prioritised brief.
        brief = await self.moderator.consolidate(ctx.rubric, design, critiques, votes, report)
        text = format_brief(brief, report)
        bb.publish(
            PostKind.BRIEF, author=self.moderator.name, condition=self.name, round=design.version,
            content=text, data={"action_items": len(brief.action_items), "conflicts": len(brief.conflicts)},
        )

        merged = merge_critiques(critiques, ctx.rubric)
        return FeedbackResult(
            text=text,
            critic_score=ctx.rubric.weighted_partial(merged),
            critic_scores=merged,
            action_items=len(brief.action_items),
            disagreement=disagreement(critiques),
        )


STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls for cls in (BaselineStrategy, RubricStrategy, PanelStrategy)
}

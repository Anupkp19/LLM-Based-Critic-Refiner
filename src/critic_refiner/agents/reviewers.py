"""The agents that review: critics, the red team and the panel moderator."""

from __future__ import annotations

from collections.abc import Sequence

from .. import prompting
from ..problem.rubric import Rubric
from ..problem.statement import ProblemStatement
from ..scoring.models import ActionItem, ConsensusBrief, Critique, RedTeamReport, RedTeamScenario, Vote, parse_votes
from .authors import DesignDoc
from .base import Agent


def render_scenarios(scenarios: Sequence[RedTeamScenario]) -> str:
    return "\n".join(s.render() for s in scenarios) if scenarios else "(none)"


def render_items(items: Sequence[ActionItem]) -> str:
    return "\n".join(i.render() for i in items) if items else "(none)"


class CriticAgent(Agent):
    """Reviews a design either free-form (no rubric) or against a subset of rubric criteria."""

    role = "critic"

    def __init__(self, *args, persona: str, criteria: Sequence[str] | None, panel: bool = False,
                 max_items: int = 6, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.persona = persona
        self.criteria = tuple(criteria) if criteria else None
        self.panel = panel
        self.max_items = max_items

    @property
    def uses_rubric(self) -> bool:
        return self.criteria is not None

    async def critique(
        self,
        problem: ProblemStatement,
        rubric: Rubric,
        design: DesignDoc,
        *,
        condition: str,
        red_team: Sequence[RedTeamScenario] = (),
    ) -> Critique:
        meta = {
            "mode": "review",
            "round": design.version,
            "condition": condition,
            "panel": self.panel,
            "requirement_ids": list(problem.requirement_ids),
        }
        if self.criteria is None:
            prompt = prompting.render("critic_freeform", problem=problem.render(), design=design.text)
            return await self._call_json(
                prompt, lambda d: Critique.parse_freeform(d, author=self.name, limit=self.max_items), metadata=meta
            )

        prompt = prompting.render(
            "critic_rubric",
            persona=self.persona,
            criteria_keys=", ".join(self.criteria),
            max_items=self.max_items,
            problem=problem.render(),
            rubric=rubric.render(self.criteria),
            red_team=render_scenarios(red_team),
            design=design.text,
            version=design.version,
        )
        meta["criteria"] = rubric.requirement_map(self.criteria)
        return await self._call_json(
            prompt,
            lambda d: Critique.parse_rubric(d, author=self.name, criteria=self.criteria, limit=self.max_items),
            metadata=meta,
        )

    async def cross_review(self, design: DesignDoc, items: Sequence[ActionItem]) -> tuple[Vote, ...]:
        """Vote on the other panelists' action items."""
        others = [i for i in items if self.name not in i.sources]
        if not others:
            return ()
        prompt = prompting.render(
            "cross_review", persona=self.persona, name=self.name, design=design.text, items=render_items(others)
        )
        ids = [i.id for i in others]
        return await self._call_json(
            prompt,
            lambda d: parse_votes(d, voter=self.name, valid_ids=ids),
            metadata={"mode": "cross_review", "item_ids": ids, "round": design.version},
        )


class RedTeamAgent(Agent):
    role = "red_team"

    def __init__(self, *args, limit: int = 3, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.limit = limit

    async def attack(
        self,
        problem: ProblemStatement,
        rubric: Rubric,
        design: DesignDoc,
        previous: Sequence[RedTeamScenario] = (),
    ) -> RedTeamReport:
        prompt = prompting.render(
            "red_team",
            limit=self.limit,
            problem=problem.render(),
            previous=render_scenarios(previous),
            design=design.text,
            version=design.version,
        )
        return await self._call_json(
            prompt,
            lambda d: RedTeamReport.parse(d, author=self.name, round_no=design.version, limit=self.limit),
            metadata={"criteria": rubric.requirement_map(), "limit": self.limit, "round": design.version},
        )


class ModeratorAgent(Agent):
    role = "moderator"

    def __init__(self, *args, limit: int = 6, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.limit = limit

    async def consolidate(
        self,
        rubric: Rubric,
        design: DesignDoc,
        critiques: Sequence[Critique],
        votes: Sequence[Vote],
        red_team: RedTeamReport | None,
    ) -> ConsensusBrief:
        critique_text = "\n\n".join(
            f"#### {c.author} (scores: "
            + ", ".join(f"{k}={s.score}" for k, s in c.scores.items())
            + f")\n{c.summary}\n{render_items(c.action_items)}"
            for c in critiques
        )
        vote_text = "\n".join(f"- {v.voter} {v.stance}s {v.item_id}: {v.reason}" for v in votes) or "(none)"
        summary = "\n".join(f"- {c.key}: weight {c.weight:.2f}" for c in rubric.criteria)
        prompt = prompting.render(
            "moderator",
            limit=self.limit,
            rubric_summary=summary,
            critiques=critique_text,
            votes=vote_text,
            red_team=render_scenarios(red_team.scenarios if red_team else ()),
            version=design.version,
        )
        return await self._call_json(
            prompt,
            lambda d: ConsensusBrief.parse(d, author=self.name, limit=self.limit),
            metadata={"limit": self.limit, "round": design.version},
        )

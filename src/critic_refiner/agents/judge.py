"""The blind judge: the only agent that sees the hidden scenarios."""

from __future__ import annotations

import asyncio

from .. import prompting
from ..problem.rubric import Rubric
from ..problem.statement import ProblemStatement
from ..scoring.models import Judgment
from .authors import DesignDoc
from .base import Agent


class JudgeAgent(Agent):
    """Scores a design with no knowledge of the condition, the round or any critique.

    With ``samples > 1`` the judge is called several times in parallel and the
    results are averaged, which reduces scoring noise at extra cost.
    """

    role = "judge"

    def __init__(self, *args, samples: int = 1, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.samples = samples

    async def evaluate(self, problem: ProblemStatement, rubric: Rubric, design: DesignDoc) -> Judgment:
        prompt = prompting.render(
            "judge", problem=problem.render(include_hidden=True), rubric=rubric.render(), design=design.text
        )
        scenario_ids = [s.id for s in problem.hidden_scenarios]
        metadata = {
            "criteria": rubric.requirement_map(),
            "scenarios": {s.id: list(s.requirement_ids) for s in problem.hidden_scenarios},
        }

        async def one(sample: int) -> Judgment:
            return await self._call_json(
                prompt,
                lambda d: Judgment.parse(d, rubric=rubric, scenario_ids=scenario_ids),
                metadata={**metadata, "sample": sample},
            )

        results = await asyncio.gather(*(one(i) for i in range(self.samples)))
        return Judgment.combine(results, rubric)

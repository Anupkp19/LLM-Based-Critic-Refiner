"""The agents that write: the Architect (plan) and the Refiner (design)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from .. import prompting
from ..problem.rubric import Rubric
from ..problem.statement import ProblemStatement
from ..scoring.models import ArchitecturePlan, requirement_ids
from .base import Agent

log = logging.getLogger(__name__)
HEADING_RE = re.compile(r"^##\s*\d+\.\s*(.+?)\s*$", re.MULTILINE)
TRACE_RE = re.compile(r"\*\*((?:FR|NFR|C)-\d+)\*\*")


@dataclass(frozen=True)
class DesignDoc:
    version: int
    text: str
    missing_sections: tuple[str, ...]
    untraced_requirements: tuple[str, ...]

    @classmethod
    def check(cls, version: int, text: str, problem: ProblemStatement) -> DesignDoc:
        found = {h.lower() for h in HEADING_RE.findall(text)}
        missing = tuple(s for s in problem.deliverable_sections if s.lower() not in found)
        traced = set(TRACE_RE.findall(text))
        untraced = tuple(r for r in problem.requirement_ids if r not in traced)
        return cls(version, text, missing, untraced)


class ArchitectAgent(Agent):
    role = "architect"

    async def plan(self, problem: ProblemStatement, rubric: Rubric) -> ArchitecturePlan:
        prompt = prompting.render("architect", problem=problem.render(), rubric=rubric.render())
        plan = await self._call_json(
            prompt,
            ArchitecturePlan.parse,
            metadata={"criteria": rubric.requirement_map(), "requirement_ids": list(problem.requirement_ids)},
        )
        planned = {rid for ws in plan.workstreams for rid in ws["requirement_ids"]}
        unplanned = [r for r in problem.requirement_ids if r not in planned]
        if unplanned:
            log.warning("architect plan does not assign %s; the refiner is told to cover them anyway", unplanned)
        return plan


class RefinerAgent(Agent):
    role = "refiner"

    def _metadata(self, problem: ProblemStatement, mode: str, **extra: object) -> dict[str, object]:
        return {
            "mode": mode,
            "requirement_ids": list(problem.requirement_ids),
            "sections": list(problem.deliverable_sections),
            **extra,
        }

    async def draft(self, problem: ProblemStatement, plan: ArchitecturePlan) -> DesignDoc:
        prompt = prompting.render("refiner_draft", problem=problem.render(), plan=plan.render())
        text = await self._call_text(prompt, metadata=self._metadata(problem, "draft"))
        return self._checked(1, text, problem)

    async def revise(
        self, problem: ProblemStatement, design: DesignDoc, feedback: str, *, condition: str
    ) -> DesignDoc:
        version = design.version + 1
        prompt = prompting.render(
            "refiner_revise", problem=problem.render(), design=design.text, feedback=feedback, version=version
        )
        text = await self._call_text(
            prompt,
            metadata=self._metadata(
                problem, "revise", condition=condition, round=version,
                feedback_ids=list(requirement_ids(feedback)),
            ),
        )
        return self._checked(version, text, problem)

    def _checked(self, version: int, text: str, problem: ProblemStatement) -> DesignDoc:
        doc = DesignDoc.check(version, text, problem)
        if doc.missing_sections:
            log.warning("design v%d is missing sections: %s", version, ", ".join(doc.missing_sections))
        return doc

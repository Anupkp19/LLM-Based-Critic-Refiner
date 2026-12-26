"""Typed results that agents return, with validation of model output."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from ..problem.rubric import Rubric

PRIORITIES = ("P0", "P1", "P2")
SEVERITIES = ("critical", "high", "medium", "low")
VERDICTS = ("pass", "partial", "fail")
REQ_ID_RE = re.compile(r"\b(?:FR|NFR|C)-\d+\b")


class ValidationError(ValueError):
    """Model output parsed as JSON but did not match the expected shape."""


def clamp_score(value: Any, *, field_name: str = "score") -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValidationError(f"{field_name} must be finite")
    return round(min(10.0, max(1.0, number)), 1)


def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return "; ".join(str(v) for v in value)
    return str(value).strip()


def requirement_ids(value: Any) -> tuple[str, ...]:
    """Normalise a list or string of requirement IDs, dropping anything malformed."""
    if value is None:
        return ()
    raw = " ".join(str(v) for v in value) if isinstance(value, (list, tuple)) else str(value)
    seen: dict[str, None] = {}
    for match in REQ_ID_RE.findall(raw.upper()):
        seen.setdefault(match, None)
    return tuple(seen)


def _priority(value: Any) -> str:
    text = _text(value, "P1").upper()
    return text if text in PRIORITIES else "P1"


@dataclass(frozen=True)
class ActionItem:
    id: str
    priority: str
    issue: str
    suggestion: str
    requirement_ids: tuple[str, ...] = ()
    criterion: str | None = None
    sources: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, item_id: str, source: str) -> ActionItem:
        if not isinstance(data, Mapping):
            raise ValidationError("each action item must be an object")
        issue = _text(data.get("issue"))
        suggestion = _text(data.get("suggestion") or data.get("change"))
        if not issue and not suggestion:
            raise ValidationError("an action item needs an issue or a suggestion")
        sources = data.get("sources") or data.get("source") or [source]
        if isinstance(sources, str):
            sources = [sources]
        return cls(
            id=item_id,
            priority=_priority(data.get("priority")),
            issue=issue,
            suggestion=suggestion,
            requirement_ids=requirement_ids(data.get("requirement_ids")),
            criterion=_text(data.get("criterion") or data.get("owner_criterion")) or None,
            sources=tuple(str(s) for s in sources),
        )

    def render(self) -> str:
        ids = f" [{', '.join(self.requirement_ids)}]" if self.requirement_ids else ""
        crit = f" ({self.criterion})" if self.criterion else ""
        return f"- **{self.id}** {self.priority}{crit}{ids}: {self.issue} -> {self.suggestion}"


def _action_items(raw: Any, author: str, prefix: str) -> tuple[ActionItem, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValidationError("action_items must be a list")
    items = [ActionItem.from_dict(d, item_id=f"{prefix}{i}", source=author) for i, d in enumerate(raw, 1)]
    order = {p: i for i, p in enumerate(PRIORITIES)}
    return tuple(sorted(items, key=lambda a: order[a.priority]))


@dataclass(frozen=True)
class CriterionScore:
    key: str
    score: float
    evidence: str = ""
    missing: tuple[str, ...] = ()


def _criterion_scores(raw: Any, keys: Sequence[str]) -> dict[str, CriterionScore]:
    if not isinstance(raw, Mapping):
        raise ValidationError("scores must be an object keyed by criterion")
    result: dict[str, CriterionScore] = {}
    missing_keys = [k for k in keys if k not in raw]
    if missing_keys:
        raise ValidationError(f"scores is missing criteria: {missing_keys}")
    for key in keys:
        entry = raw[key]
        if isinstance(entry, Mapping):
            result[key] = CriterionScore(
                key=key,
                score=clamp_score(entry.get("score"), field_name=f"scores.{key}.score"),
                evidence=_text(entry.get("evidence")),
                missing=requirement_ids(entry.get("missing")),
            )
        else:
            result[key] = CriterionScore(key=key, score=clamp_score(entry, field_name=f"scores.{key}"))
    return result


@dataclass(frozen=True)
class Critique:
    author: str
    scores: dict[str, CriterionScore]
    action_items: tuple[ActionItem, ...]
    summary: str
    uses_rubric: bool

    @classmethod
    def parse_rubric(
        cls, data: Mapping[str, Any], *, author: str, criteria: Sequence[str], limit: int | None = None
    ) -> Critique:
        return cls(
            author=author,
            scores=_criterion_scores(data.get("scores"), criteria),
            action_items=_action_items(data.get("action_items"), author, f"{author}:")[:limit],
            summary=_text(data.get("summary")),
            uses_rubric=True,
        )

    @classmethod
    def parse_freeform(cls, data: Mapping[str, Any], *, author: str, limit: int | None = None) -> Critique:
        if "overall_score" not in data:
            raise ValidationError("overall_score is required")
        return cls(
            author=author,
            scores={"overall": CriterionScore("overall", clamp_score(data["overall_score"]))},
            action_items=_action_items(data.get("action_items"), author, f"{author}:")[:limit],
            summary=_text(data.get("feedback") or data.get("summary")),
            uses_rubric=False,
        )

    def overall(self, rubric: Rubric) -> float:
        if not self.uses_rubric:
            return self.scores["overall"].score
        return rubric.weighted_partial({k: s.score for k, s in self.scores.items()})


@dataclass(frozen=True)
class Vote:
    voter: str
    item_id: str
    stance: str
    reason: str = ""


def parse_votes(data: Mapping[str, Any], *, voter: str, valid_ids: Iterable[str]) -> tuple[Vote, ...]:
    raw = data.get("votes")
    if not isinstance(raw, list):
        raise ValidationError("votes must be a list")
    valid = set(valid_ids)
    votes = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        item_id = _text(entry.get("item_id"))
        stance = _text(entry.get("stance")).lower()
        if item_id in valid and stance in {"endorse", "object"}:
            votes.append(Vote(voter, item_id, stance, _text(entry.get("reason"))))
    return tuple(votes)


@dataclass(frozen=True)
class RedTeamScenario:
    id: str
    title: str
    trigger: str
    expected_failure: str
    severity: str
    requirement_ids: tuple[str, ...]

    def render(self) -> str:
        ids = ", ".join(self.requirement_ids) or "unmapped"
        return f"- **{self.id}** ({self.severity}; {ids}) {self.title}: {self.trigger} -> {self.expected_failure}"


@dataclass(frozen=True)
class RedTeamReport:
    author: str
    scenarios: tuple[RedTeamScenario, ...]

    @classmethod
    def parse(cls, data: Mapping[str, Any], *, author: str, round_no: int, limit: int) -> RedTeamReport:
        raw = data.get("scenarios")
        if not isinstance(raw, list) or not raw:
            raise ValidationError("scenarios must be a non-empty list")
        scenarios = []
        for i, entry in enumerate(raw[:limit], 1):
            if not isinstance(entry, Mapping):
                raise ValidationError("each scenario must be an object")
            severity = _text(entry.get("severity"), "high").lower()
            scenarios.append(
                RedTeamScenario(
                    id=f"RT-{round_no}.{i}",
                    title=_text(entry.get("title"), "Untitled scenario"),
                    trigger=_text(entry.get("trigger")),
                    expected_failure=_text(entry.get("expected_failure")),
                    severity=severity if severity in SEVERITIES else "high",
                    requirement_ids=requirement_ids(entry.get("requirement_ids")),
                )
            )
        return cls(author=author, scenarios=tuple(scenarios))


@dataclass(frozen=True)
class Conflict:
    between: tuple[str, ...]
    issue: str
    resolution: str


@dataclass(frozen=True)
class ConsensusBrief:
    focus: str
    action_items: tuple[ActionItem, ...]
    conflicts: tuple[Conflict, ...] = ()

    @classmethod
    def parse(cls, data: Mapping[str, Any], *, author: str, limit: int) -> ConsensusBrief:
        items = _action_items(data.get("action_items"), author, "A")
        if not items:
            raise ValidationError("the brief needs at least one action item")
        conflicts = []
        for entry in data.get("conflicts") or []:
            if isinstance(entry, Mapping):
                between = entry.get("between") or []
                conflicts.append(
                    Conflict(
                        between=tuple(str(b) for b in (between if isinstance(between, list) else [between])),
                        issue=_text(entry.get("issue")),
                        resolution=_text(entry.get("resolution")),
                    )
                )
        return cls(focus=_text(data.get("focus")), action_items=items[:limit], conflicts=tuple(conflicts))


@dataclass(frozen=True)
class ScenarioVerdict:
    id: str
    verdict: str
    reason: str = ""

    @property
    def points(self) -> float:
        return {"pass": 1.0, "partial": 0.5, "fail": 0.0}[self.verdict]


@dataclass(frozen=True)
class Judgment:
    scores: dict[str, CriterionScore]
    scenarios: tuple[ScenarioVerdict, ...]
    verdict: str
    samples: int = 1
    weighted_score: float = field(default=0.0)

    @classmethod
    def parse(
        cls, data: Mapping[str, Any], *, rubric: Rubric, scenario_ids: Sequence[str]
    ) -> Judgment:
        scores = _criterion_scores(data.get("scores"), rubric.keys)
        by_id: dict[str, ScenarioVerdict] = {}
        for entry in data.get("scenarios") or []:
            if not isinstance(entry, Mapping):
                continue
            sid = _text(entry.get("id")).upper()
            verdict = _text(entry.get("verdict")).lower()
            if sid in scenario_ids and verdict in VERDICTS:
                by_id[sid] = ScenarioVerdict(sid, verdict, _text(entry.get("reason")))
        scenarios = tuple(by_id.get(s, ScenarioVerdict(s, "fail", "not assessed by judge")) for s in scenario_ids)
        return cls(
            scores=scores,
            scenarios=scenarios,
            verdict=_text(data.get("verdict")),
            weighted_score=rubric.weighted({k: v.score for k, v in scores.items()}),
        )

    @property
    def scenario_pass_rate(self) -> float:
        if not self.scenarios:
            return 0.0
        return round(sum(s.points for s in self.scenarios) / len(self.scenarios), 2)

    @classmethod
    def combine(cls, samples: Sequence[Judgment], rubric: Rubric) -> Judgment:
        """Average several independent judge samples (scores) and take the modal scenario verdict."""
        if not samples:
            raise ValueError("no judgments to combine")
        if len(samples) == 1:
            return samples[0]
        scores = {
            key: CriterionScore(
                key=key,
                score=round(mean(s.scores[key].score for s in samples), 1),
                evidence=samples[0].scores[key].evidence,
            )
            for key in rubric.keys
        }
        scenarios = []
        for idx, first in enumerate(samples[0].scenarios):
            counts = Counter(s.scenarios[idx].verdict for s in samples)
            verdict = max(VERDICTS, key=lambda v: (counts[v], -VERDICTS.index(v)))
            scenarios.append(ScenarioVerdict(first.id, verdict, first.reason))
        return cls(
            scores=scores,
            scenarios=tuple(scenarios),
            verdict=samples[0].verdict,
            samples=len(samples),
            weighted_score=rubric.weighted({k: v.score for k, v in scores.items()}),
        )


@dataclass(frozen=True)
class ArchitecturePlan:
    principles: tuple[str, ...]
    workstreams: tuple[dict[str, Any], ...]
    risks: tuple[str, ...]

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> ArchitecturePlan:
        workstreams = data.get("workstreams")
        if not isinstance(workstreams, list) or not workstreams:
            raise ValidationError("workstreams must be a non-empty list")
        clean = []
        for ws in workstreams:
            if not isinstance(ws, Mapping):
                raise ValidationError("each workstream must be an object")
            clean.append(
                {
                    "name": _text(ws.get("name"), "workstream"),
                    "requirement_ids": list(requirement_ids(ws.get("requirement_ids"))),
                    "key_decisions": [str(d) for d in ws.get("key_decisions") or []],
                }
            )
        return cls(
            principles=tuple(str(p) for p in data.get("principles") or []),
            workstreams=tuple(clean),
            risks=tuple(str(r) for r in data.get("risks") or []),
        )

    def render(self) -> str:
        lines = ["### Principles"]
        lines += [f"- {p}" for p in self.principles] or ["- (none)"]
        lines.append("### Workstreams")
        for ws in self.workstreams:
            ids = ", ".join(ws["requirement_ids"]) or "unmapped"
            lines.append(f"- **{ws['name']}** [{ids}]")
            lines += [f"  - {d}" for d in ws["key_decisions"]]
        lines.append("### Risks to watch")
        lines += [f"- {r}" for r in self.risks] or ["- (none)"]
        return "\n".join(lines)

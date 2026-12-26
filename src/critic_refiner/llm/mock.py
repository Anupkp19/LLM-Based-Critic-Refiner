"""Deterministic offline simulator for every agent role.

The mock lets you run the full pipeline, the tests and the report without an
API key. It is a *plumbing* check, not evidence: its behaviour is a simple
model in which a design "covers" requirement IDs, critics point at uncovered
IDs, the refiner can fix a limited number per round, and the judge scores
coverage. Critic leniency is simulated too (single critics inflate scores
more than focused specialists). Never quote mock numbers as findings.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable

from .base import LLMClient, LLMRequest, LLMResponse

COVERAGE_RE = re.compile(r"^\s*[-*|]\s*\*\*((?:FR|NFR|C)-\d+)\*\*", re.MULTILINE)
ANY_ID_RE = re.compile(r"\b(?:FR|NFR|C)-\d+\b")

REFINER_CAPACITY = 5  # requirements the simulated refiner can address per revision
LENIENCY = {"generalist": 2.5, "rubric-critic": 1.8}
DEFAULT_LENIENCY = 0.4


def section(prompt: str, name: str) -> str:
    """Return the text between ``=== NAME ===`` and the next ``=== ... ===`` marker."""
    marker = f"=== {name} ==="
    start = prompt.find(marker)
    if start < 0:
        return ""
    rest = prompt[start + len(marker) :]
    nxt = re.search(r"^=== [A-Z ]+ ===$", rest, re.MULTILINE)
    return rest[: nxt.start()] if nxt else rest


def covered_ids(design: str) -> set[str]:
    return set(COVERAGE_RE.findall(design))


def coverage_score(covered: set[str], ids: list[str]) -> float:
    if not ids:
        return 5.0
    frac = len(covered & set(ids)) / len(ids)
    return round(min(10.0, 2.0 + 7.0 * frac + (0.6 if frac == 1 else 0.0)), 1)


class MockClient(LLMClient):
    def __init__(self, model: str = "mock-model", *, seed: int = 7, latency_s: float = 0.0) -> None:
        super().__init__(model)
        self._seed = seed
        self._latency_s = latency_s
        self._handlers: dict[str, Callable[[LLMRequest], str]] = {
            "architect": self._architect,
            "refiner": self._refiner,
            "critic": self._critic,
            "red_team": self._red_team,
            "moderator": self._moderator,
            "judge": self._judge,
        }

    def _rng(self, request: LLMRequest, *salt: object) -> random.Random:
        key = json.dumps([self._seed, request.role, request.metadata.get("agent"), *map(str, salt)])
        return random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))

    async def complete(self, request: LLMRequest) -> LLMResponse:
        if self._latency_s:
            await asyncio.sleep(self._latency_s)
        handler = self._handlers.get(request.role)
        if handler is None:
            raise ValueError(f"mock has no handler for role {request.role!r}")
        text = handler(request)
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=(len(request.system) + len(request.prompt)) // 4,
            output_tokens=len(text) // 4,
            latency_s=self._latency_s,
        )

    # ------------------------------------------------------------------ roles
    def _architect(self, req: LLMRequest) -> str:
        criteria: dict[str, list[str]] = req.metadata.get("criteria", {})
        return json.dumps(
            {
                "principles": [
                    "Regional cells own their data; only anonymised aggregates cross borders.",
                    "The ledger is the source of truth; everything else is derived from its log.",
                ],
                "workstreams": [
                    {"name": key, "requirement_ids": ids, "key_decisions": [f"Decide the mechanism for {key}."]}
                    for key, ids in criteria.items()
                ],
                "risks": ["Residency and RPO = 0 pull against cross-region failover."],
            }
        )

    def _render_design(self, req: LLMRequest, covered: set[str], changelog: list[str]) -> str:
        sections: list[str] = req.metadata.get("sections", [])
        order: list[str] = req.metadata.get("requirement_ids", sorted(covered))
        parts = ["# Atlas Pay system design (simulated)", ""]
        for i, name in enumerate(sections, 1):
            parts.append(f"## {i}. {name}")
            if name.lower().startswith("requirement traceability"):
                for rid in order:
                    if rid in covered:
                        parts.append(f"- **{rid}** — mechanism described (simulated).")
            else:
                parts.append("Simulated section body.")
            parts.append("")
        if changelog:
            parts.append("## Changelog")
            parts.extend(f"- Addressed {rid}" for rid in changelog)
        return "\n".join(parts) + "\n"

    def _refiner(self, req: LLMRequest) -> str:
        order: list[str] = req.metadata.get("requirement_ids", [])
        if req.metadata.get("mode") == "draft":
            rng = self._rng(req, "draft")
            initial = set(rng.sample(order, k=max(1, len(order) * 2 // 5))) if order else set()
            return self._render_design(req, initial, [])
        current = covered_ids(section(req.prompt, "DESIGN"))
        wanted = [rid for rid in ANY_ID_RE.findall(section(req.prompt, "FEEDBACK")) if rid not in current]
        new = list(dict.fromkeys(wanted))[:REFINER_CAPACITY]
        return self._render_design(req, current | set(new), new)

    def _critic(self, req: LLMRequest) -> str:
        agent = str(req.metadata.get("agent", "critic"))
        if req.metadata.get("mode") == "cross_review":
            ids = req.metadata.get("item_ids", [])
            votes = [{"item_id": i, "stance": "endorse", "reason": "Material gap."} for i in ids]
            if votes:
                votes[-1] = {"item_id": ids[-1], "stance": "object", "reason": "Lower priority than the others."}
            return json.dumps({"votes": votes})

        design = section(req.prompt, "DESIGN")
        covered = covered_ids(design)
        all_ids: list[str] = req.metadata.get("requirement_ids", [])
        criteria: dict[str, list[str]] | None = req.metadata.get("criteria")
        leniency = LENIENCY.get(agent, DEFAULT_LENIENCY)
        rng = self._rng(req, req.metadata.get("round"), req.metadata.get("condition"))

        if not criteria:  # free-form critic without a rubric: vague, sometimes off-target
            true = sum(coverage_score(covered, [i]) for i in all_ids) / max(1, len(all_ids))
            picks = rng.sample(all_ids, k=min(2, len(all_ids)))
            return json.dumps(
                {
                    "overall_score": min(9.8, round(true + leniency, 1)),
                    "feedback": "Solid overall; tighten a couple of areas.",
                    "action_items": [
                        {"priority": "P1", "issue": f"Could be stronger around {p}.", "suggestion": "Add detail.",
                         "requirement_ids": [p]}
                        for p in picks
                    ],
                }
            )

        scores, items = {}, []
        ranked = sorted(criteria, key=lambda k: coverage_score(covered, criteria[k]))
        per_criterion = 2 if req.metadata.get("panel") else 1
        focus = ranked if req.metadata.get("panel") else ranked[:3]
        for key, ids in criteria.items():
            true = coverage_score(covered, ids)
            missing = [i for i in ids if i not in covered]
            scores[key] = {"score": min(10.0, round(true + leniency, 1)), "evidence": "Traceability matrix.",
                           "missing": missing}
        for key in focus:
            for rid in [i for i in criteria[key] if i not in covered][:per_criterion]:
                items.append({"priority": "P0" if len(items) < 2 else "P1", "criterion": key,
                              "requirement_ids": [rid], "issue": f"{rid} has no mechanism.",
                              "suggestion": f"Design a concrete mechanism for {rid}."})
        return json.dumps({"scores": scores, "action_items": items, "summary": "Simulated critique."})

    def _red_team(self, req: LLMRequest) -> str:
        covered = covered_ids(section(req.prompt, "DESIGN"))
        criteria: dict[str, list[str]] = req.metadata.get("criteria", {})
        limit = int(req.metadata.get("limit", 3))
        targets = [rid for ids in criteria.values() for rid in ids if rid not in covered][: min(2, limit)]
        targets = targets or [next(iter(sorted(covered)), "FR-1")]
        return json.dumps(
            {
                "scenarios": [
                    {"title": f"Stress {rid}", "trigger": f"Fault injected around {rid}.",
                     "expected_failure": "Undefined behaviour.", "severity": "critical", "requirement_ids": [rid]}
                    for rid in targets
                ]
            }
        )

    def _moderator(self, req: LLMRequest) -> str:
        limit = int(req.metadata.get("limit", 6))
        text = section(req.prompt, "CRITIQUES") + "\n" + section(req.prompt, "RED TEAM")
        found = ANY_ID_RE.findall(text)
        counts = Counter(found)
        order = sorted(dict.fromkeys(found), key=lambda rid: (-counts[rid], found.index(rid)))
        items = [
            {"priority": "P0" if i < 3 else "P1", "requirement_ids": [rid], "issue": f"{rid} is unaddressed.",
             "change": f"Add a mechanism for {rid}.", "sources": ["panel"]}
            for i, rid in enumerate(order[:limit])
        ]
        if not items:
            items = [{"priority": "P2", "issue": "No gaps found.", "change": "Polish.", "sources": ["panel"]}]
        return json.dumps(
            {
                "focus": "Close the highest-weight gaps first.",
                "action_items": items,
                "conflicts": [{"between": ["sre-critic", "delivery-critic"],
                               "issue": "Extra standby capacity vs. cost ceiling.",
                               "resolution": "Keep warm standby only for authorization."}],
            }
        )

    def _judge(self, req: LLMRequest) -> str:
        covered = covered_ids(section(req.prompt, "DESIGN"))
        criteria: dict[str, list[str]] = req.metadata.get("criteria", {})
        scenarios: dict[str, list[str]] = req.metadata.get("scenarios", {})
        rng = self._rng(req, req.metadata.get("sample", 0), sorted(covered))
        scores = {
            key: {"score": max(1.0, min(10.0, round(coverage_score(covered, ids) + rng.uniform(-0.2, 0.2), 1))),
                  "evidence": "Traceability matrix."}
            for key, ids in criteria.items()
        }
        verdicts = []
        for sid, ids in scenarios.items():
            hit = len(set(ids) & covered)
            verdict = "pass" if hit == len(ids) else "partial" if hit else "fail"
            verdicts.append({"id": sid, "verdict": verdict, "reason": f"{hit}/{len(ids)} linked requirements covered."})
        return json.dumps({"scores": scores, "scenarios": verdicts, "verdict": "Simulated judgment."})

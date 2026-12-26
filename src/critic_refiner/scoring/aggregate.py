"""Combine several critics' scores and measure how lenient they were."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from statistics import mean, pstdev

from ..problem.rubric import Rubric
from .models import Critique, Judgment


def merge_critiques(critiques: Iterable[Critique], rubric: Rubric) -> dict[str, float]:
    """Mean score per rubric criterion across the critics that scored it."""
    buckets: dict[str, list[float]] = {}
    for critique in critiques:
        if not critique.uses_rubric:
            continue
        for key, score in critique.scores.items():
            if key in rubric.keys:
                buckets.setdefault(key, []).append(score.score)
    return {key: round(mean(values), 2) for key, values in buckets.items()}


def disagreement(critiques: Sequence[Critique]) -> float:
    """Mean population std-dev of scores for criteria that more than one critic scored."""
    buckets: dict[str, list[float]] = {}
    for critique in critiques:
        for key, score in critique.scores.items():
            buckets.setdefault(key, []).append(score.score)
    spreads = [pstdev(v) for v in buckets.values() if len(v) > 1]
    return round(mean(spreads), 2) if spreads else 0.0


def leniency_gap(critic_score: float | None, judgment: Judgment | None) -> float | None:
    """Positive values mean the critic rated the design higher than the blind judge did."""
    if critic_score is None or judgment is None:
        return None
    return round(critic_score - judgment.weighted_score, 2)


def improvement(series: Sequence[float]) -> float:
    return round(series[-1] - series[0], 2) if len(series) >= 2 else 0.0

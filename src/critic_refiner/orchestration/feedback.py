"""Turn reviewer output into the feedback text the Refiner reads."""

from __future__ import annotations

from ..agents.reviewers import render_items, render_scenarios
from ..scoring.models import ConsensusBrief, Critique, RedTeamReport


def format_critique(critique: Critique) -> str:
    lines = [f"Reviewer: {critique.author}"]
    if critique.summary:
        lines.append(f"Summary: {critique.summary}")
    if critique.uses_rubric:
        lines.append("Scores:")
        for key, score in critique.scores.items():
            missing = f" (missing: {', '.join(score.missing)})" if score.missing else ""
            lines.append(f"- {key}: {score.score}/10{missing}")
    else:
        lines.append(f"Overall: {critique.scores['overall'].score}/10")
    lines.append("Action items:")
    lines.append(render_items(critique.action_items))
    return "\n".join(lines)


def format_brief(brief: ConsensusBrief, red_team: RedTeamReport | None) -> str:
    lines = ["Panel consensus brief", f"Focus: {brief.focus}" if brief.focus else "", "", "### Action items"]
    lines.append(render_items(brief.action_items))
    if brief.conflicts:
        lines += ["", "### Conflicts the panel decided"]
        lines += [f"- {' vs '.join(c.between)}: {c.issue} Decision: {c.resolution}" for c in brief.conflicts]
    if red_team and red_team.scenarios:
        lines += ["", "### Red-team scenarios your design must survive"]
        lines.append(render_scenarios(red_team.scenarios))
    return "\n".join(line for line in lines if line is not None)

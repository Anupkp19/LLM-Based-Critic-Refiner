"""Build the human-readable report for a run."""

from __future__ import annotations

from ..orchestration.experiment import ConditionResult, ExperimentResult
from ..problem.rubric import Rubric


def _fmt(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "–"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def verdict_for(condition: ConditionResult) -> str:
    if condition.error:
        return f"failed: {condition.error}"
    delta = condition.delta
    label = "strong" if delta >= 1.5 else "moderate" if delta >= 0.5 else "marginal" if delta > 0.1 else "stagnant"
    return f"{label} ({_fmt(condition.start)} -> {_fmt(condition.final)}, {_fmt(delta, True)})"


def comparison_table(result: ExperimentResult) -> list[list[str]]:
    rows = [["Condition", "Judge v1", "Judge final", "Delta", "Rounds", "Hidden scenarios passed",
             "Critic leniency gap", "Stop reason"]]
    for c in result.conditions:
        rows.append([
            c.name,
            _fmt(c.start),
            _fmt(c.final),
            _fmt(c.delta, True),
            str(len(c.records)),
            f"{c.final_pass_rate:.0%}" if c.final_pass_rate is not None else "–",
            _fmt(c.mean_leniency_gap, True),
            c.stop_reason,
        ])
    return rows


def _table(rows: list[list[str]]) -> str:
    head, *body = rows
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def build_report(result: ExperimentResult, rubric: Rubric) -> str:
    s = result.settings
    out = [
        "# critic-refiner v2 run report",
        "",
        f"- Started: {result.started_at}  Finished: {result.finished_at}",
        f"- Provider: {s['provider']}  Models: " + ", ".join(f"{k}={v}" for k, v in result.models.items()),
        f"- Problem: {result.problem_key}  Rounds (max): {s['rounds']}  Judge samples: {s['judge_samples']}",
        f"- LLM calls: {result.usage_totals['calls']}  Tokens in/out: "
        f"{result.usage_totals['input_tokens']:,}/{result.usage_totals['output_tokens']:,}  "
        f"Retries: {result.usage_totals['retries']}",
        "",
    ]
    if s["provider"] == "mock":
        out += [
            "> **Simulated run.** These numbers come from the offline mock, which checks that the pipeline "
            "works end to end. They are not experimental findings.",
            "",
        ]
    out += ["## Summary", "", _table(comparison_table(result)), ""]
    out += [
        "The judge is blind: it never sees the condition, the round or any critique, and it alone tests the "
        "design against the hidden scenarios. *Critic leniency gap* is the critic's own weighted score minus "
        "the judge's score for the same design version; positive means the critic was more generous.",
        "",
        "## Verdict",
        "",
    ]
    out += [f"- **{c.name}**: {verdict_for(c)}" for c in result.conditions]
    ranked = sorted((c for c in result.conditions if not c.error and c.final is not None),
                    key=lambda c: c.final, reverse=True)
    if ranked:
        best = [c.name for c in ranked if c.final == ranked[0].final]
        label = " and ".join(f"**{n}**" for n in best)
        tie = " (tied)" if len(best) > 1 else ""
        out += ["", f"Best final design: {label}{tie} at {_fmt(ranked[0].final)} / 10."]

    out += ["", "## Judge score by round", ""]
    max_rounds = max((len(c.records) for c in result.conditions), default=0)
    rows = [["Condition"] + [f"v{i}" for i in range(1, max_rounds + 1)]]
    for c in result.conditions:
        rows.append([c.name] + [_fmt(v) for v in c.judge_series] + ["–"] * (max_rounds - len(c.records)))
    out.append(_table(rows))

    out += ["", "## Final judge score by criterion", ""]
    rows = [["Criterion (weight)"] + [c.name for c in result.conditions]]
    for crit in rubric.criteria:
        row = [f"{crit.name} ({crit.weight:.2f})"]
        for c in result.conditions:
            row.append(_fmt(c.records[-1].judgment.scores[crit.key].score) if c.records else "–")
        rows.append(row)
    out.append(_table(rows))

    out += ["", "## Hidden scenarios (final design)", ""]
    first = next((c for c in result.conditions if c.records), None)
    if first:
        rows = [["Scenario"] + [c.name for c in result.conditions]]
        for idx, sc in enumerate(first.records[-1].judgment.scenarios):
            rows.append([sc.id] + [c.records[-1].judgment.scenarios[idx].verdict if c.records else "–"
                                   for c in result.conditions])
        out.append(_table(rows))

    out += ["", "## Agent usage", ""]
    rows = [["Agent", "Calls", "Tokens in", "Tokens out", "Retries"]]
    for name, u in result.usage.items():
        rows.append([name, str(u["calls"]), f"{u['input_tokens']:,}", f"{u['output_tokens']:,}", str(u["retries"])])
    out.append(_table(rows))
    out += ["", "Designs for every round are in `designs/`; every agent message is in `transcript.jsonl`.", ""]
    return "\n".join(out)

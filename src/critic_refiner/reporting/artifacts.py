"""Write a run's files to disk."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..orchestration.blackboard import PostKind
from ..orchestration.experiment import ExperimentResult
from ..problem.rubric import Rubric
from ..problem.statement import ProblemStatement
from .markdown import build_report


def new_run_dir(base: Path, provider: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = base / f"{stamp}-{provider}"
    suffix = 1
    while path.exists():
        suffix += 1
        path = base / f"{stamp}-{provider}-{suffix}"
    path.mkdir(parents=True)
    return path


def write_run(result: ExperimentResult, problem: ProblemStatement, rubric: Rubric, run_dir: Path) -> Path:
    """Write report.md, results.json, transcript.jsonl, problem/rubric and every design version."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.md").write_text(build_report(result, rubric), encoding="utf-8")
    (run_dir / "results.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    (run_dir / "problem.md").write_text(problem.render(include_hidden=True), encoding="utf-8")
    (run_dir / "rubric.md").write_text(rubric.render(), encoding="utf-8")
    (run_dir / "plan.md").write_text(result.plan.render() + "\n", encoding="utf-8")
    result.blackboard.write_jsonl(run_dir / "transcript.jsonl")
    for post in result.blackboard.query(kind=PostKind.DESIGN):
        folder = run_dir / "designs" / post.condition
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"v{post.round}.md").write_text(post.content, encoding="utf-8")
    return run_dir

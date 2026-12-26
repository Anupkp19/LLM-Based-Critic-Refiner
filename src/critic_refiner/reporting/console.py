"""Terminal output. Uses ``rich`` when installed and plain text otherwise."""

from __future__ import annotations

import sys

from ..orchestration.blackboard import Post, PostKind
from ..orchestration.experiment import ExperimentResult
from .markdown import comparison_table, verdict_for

try:  # rich is optional so the mock run works on a bare Python install
    from rich.console import Console
    from rich.table import Table
except ImportError:  # pragma: no cover - depends on the environment
    Console = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]


class Reporter:
    def __init__(self, *, quiet: bool = False, plain: bool = False) -> None:
        self.quiet = quiet
        self._console = Console() if (Console is not None and not plain) else None

    def _print(self, text: str, style: str | None = None) -> None:
        if self._console is not None:
            self._console.print(text, style=style, highlight=False, markup=False)
        else:
            print(text, file=sys.stdout, flush=True)

    def info(self, text: str) -> None:
        if not self.quiet:
            self._print(text)

    def on_post(self, post: Post) -> None:
        if self.quiet:
            return
        tag = f"[{post.condition} v{post.round}]"
        if post.kind == PostKind.JUDGMENT:
            self._print(f"{tag} judge: {post.data['weighted']:.2f}/10, scenarios passed "
                        f"{post.data['pass_rate']:.0%}", style="bold cyan")
        elif post.kind == PostKind.CRITIQUE:
            scores = post.data.get("scores", {})
            avg = sum(scores.values()) / len(scores) if scores else 0
            self._print(f"{tag} {post.author}: mean {avg:.1f}, {post.data.get('action_items', 0)} action items")
        elif post.kind == PostKind.RED_TEAM:
            self._print(f"{tag} red team raised {post.data['scenarios']} scenarios", style="red")
        elif post.kind == PostKind.VOTES:
            self._print(f"{tag} cross-review: {post.data['endorse']} endorse, {post.data['object']} object")
        elif post.kind == PostKind.BRIEF:
            self._print(f"{tag} moderator brief: {post.data['action_items']} items, "
                        f"{post.data['conflicts']} conflicts decided", style="magenta")
        elif post.kind == PostKind.DESIGN:
            missing = post.data.get("missing_sections") or []
            note = f" (missing sections: {len(missing)})" if missing else ""
            self._print(f"{tag} refiner wrote design v{post.round}{note}", style="green")
        elif post.kind == PostKind.PLAN:
            self._print(f"[shared] architect planned {post.data['workstreams']} workstreams", style="green")

    def summary(self, result: ExperimentResult) -> None:
        rows = comparison_table(result)
        if self._console is not None and Table is not None:
            table = Table(title="Blind judge: first vs final design")
            for header in rows[0]:
                table.add_column(header)
            for row in rows[1:]:
                table.add_row(*row)
            self._console.print(table)
        else:
            widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
            for row in rows:
                print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))
        for c in result.conditions:
            self._print(f"{c.name}: {verdict_for(c)}")

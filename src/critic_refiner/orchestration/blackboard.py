"""Shared blackboard: the single place where agents publish their work.

Every artefact (plan, design, critique, vote, red-team report, brief,
judgment) is a :class:`Post`. Agents never call each other directly; the
orchestrator reads posts from the board and hands them to the next agent.
This keeps the collaboration inspectable and replayable from the transcript.
"""

from __future__ import annotations

import itertools
import json
import threading
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class PostKind(str, Enum):
    PLAN = "plan"
    DESIGN = "design"
    CRITIQUE = "critique"
    VOTES = "votes"
    RED_TEAM = "red_team"
    BRIEF = "brief"
    FEEDBACK = "feedback"
    JUDGMENT = "judgment"


@dataclass(frozen=True)
class Post:
    id: str
    kind: PostKind
    author: str
    condition: str
    round: int
    content: str
    data: dict[str, Any] = field(default_factory=dict)
    refs: tuple[str, ...] = ()
    created_at: str = ""

    def to_json(self) -> str:
        payload = asdict(self)
        payload["kind"] = self.kind.value
        return json.dumps(payload, ensure_ascii=False)


Subscriber = Callable[[Post], None]


class Blackboard:
    def __init__(self) -> None:
        self._posts: list[Post] = []
        self._lock = threading.Lock()
        self._counter = itertools.count(1)
        self._subscribers: list[Subscriber] = []

    def subscribe(self, callback: Subscriber) -> None:
        self._subscribers.append(callback)

    def publish(
        self,
        kind: PostKind,
        *,
        author: str,
        condition: str,
        round: int,
        content: str,
        data: dict[str, Any] | None = None,
        refs: tuple[str, ...] | list[str] = (),
    ) -> Post:
        with self._lock:
            post = Post(
                id=f"p{next(self._counter):04d}",
                kind=kind,
                author=author,
                condition=condition,
                round=round,
                content=content,
                data=data or {},
                refs=tuple(refs),
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            self._posts.append(post)
        for callback in self._subscribers:
            callback(post)
        return post

    def __iter__(self) -> Iterator[Post]:
        with self._lock:
            return iter(list(self._posts))

    def __len__(self) -> int:
        return len(self._posts)

    def get(self, post_id: str) -> Post:
        for post in self:
            if post.id == post_id:
                return post
        raise KeyError(post_id)

    def query(
        self,
        *,
        kind: PostKind | None = None,
        condition: str | None = None,
        round: int | None = None,
        author: str | None = None,
    ) -> list[Post]:
        return [
            p
            for p in self
            if (kind is None or p.kind == kind)
            and (condition is None or p.condition in (condition, "shared"))
            and (round is None or p.round == round)
            and (author is None or p.author == author)
        ]

    def write_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for post in self:
                fh.write(post.to_json() + "\n")

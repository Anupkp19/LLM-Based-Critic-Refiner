"""Load and fill the prompt templates in ``critic_refiner/prompts``.

Each template holds a system prompt and a user prompt separated by a
``---USER---`` line, and uses ``$name`` placeholders. User prompts are split
into ``=== SECTION ===`` blocks so every agent sees clearly labelled inputs.

Two renderers share the same files:

- :func:`render` fills them with ``string.Template`` (used by the offline mock
  and for logging), and
- :func:`chat_templates` converts them to LangChain f-string templates, so the
  OpenAI client builds a real ``ChatPromptTemplate | ChatOpenAI`` chain and
  LangChain does the filling. A test checks both produce identical text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from string import Template

SEPARATOR = "---USER---"


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    template: str | None = None  # name of the file it came from, if any
    variables: dict[str, str] = field(default_factory=dict)


@lru_cache(maxsize=None)
def _load(name: str) -> tuple[str, str]:
    text = resources.files("critic_refiner").joinpath("prompts", f"{name}.md").read_text(encoding="utf-8")
    if SEPARATOR not in text:
        raise ValueError(f"prompt {name!r} is missing the {SEPARATOR} line")
    system, user = text.split(SEPARATOR, 1)
    return system.strip(), user.strip()


def render(template: str, /, **values: object) -> Prompt:
    system, user = _load(template)
    strings = {k: str(v) for k, v in values.items()}
    return Prompt(
        system=Template(system).safe_substitute(strings),
        user=Template(user).safe_substitute(strings),
        template=template,
        variables=strings,
    )


_PLACEHOLDER = re.compile(r"\$(?:(\$)|(\w+)|\{(\w+)\})")


def _escape(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


def to_fstring(text: str, names: set[str] | frozenset[str]) -> str:
    """Convert a ``$name`` template to a LangChain/``str.format`` template.

    Literal braces (for example the JSON examples in the prompts) are escaped,
    ``$$`` becomes ``$``, and only placeholders listed in ``names`` become
    variables, so unknown ``$words`` stay literal exactly as
    ``string.Template.safe_substitute`` would leave them.
    """
    out: list[str] = []
    pos = 0
    for match in _PLACEHOLDER.finditer(text):
        out.append(_escape(text[pos : match.start()]))
        dollar, bare, braced = match.groups()
        name = bare or braced
        if dollar:
            out.append("$")
        elif name in names:
            out.append("{" + name + "}")
        else:
            out.append(_escape(match.group(0)))
        pos = match.end()
    out.append(_escape(text[pos:]))
    return "".join(out)


def chat_templates(template: str, names: set[str] | frozenset[str]) -> tuple[str, str]:
    """The (system, user) pair of a prompt file as f-string templates for ``ChatPromptTemplate``."""
    system, user = _load(template)
    return to_fstring(system, names), to_fstring(user, names)


def available() -> list[str]:
    folder = resources.files("critic_refiner").joinpath("prompts")
    return sorted(p.name[:-3] for p in folder.iterdir() if p.name.endswith(".md"))

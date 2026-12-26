"""Common agent behaviour: one LLM call, JSON parsing, and self-repair."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, ClassVar, TypeVar

from ..llm.base import DEFAULT_MAX_OUTPUT_TOKENS, LLMClient, LLMRequest, LLMResponse, UsageTracker
from ..prompting import Prompt
from ..scoring.models import ValidationError
from ..scoring.parsing import JSONExtractionError, extract_json

T = TypeVar("T")
log = logging.getLogger(__name__)


class AgentOutputError(RuntimeError):
    """An agent could not produce valid output even after repair attempts."""


class Agent:
    role: ClassVar[str] = "agent"

    def __init__(
        self,
        name: str,
        client: LLMClient,
        *,
        temperature: float,
        tracker: UsageTracker | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        repair_attempts: int = 2,
    ) -> None:
        self.name = name
        self.client = client
        self.temperature = temperature
        self.tracker = tracker
        self.max_output_tokens = max_output_tokens
        self.repair_attempts = repair_attempts

    async def _call(
        self, prompt: Prompt, *, json_mode: bool = False, metadata: dict[str, Any] | None = None
    ) -> LLMResponse:
        request = LLMRequest(
            system=prompt.system,
            prompt=prompt.user,
            role=self.role,
            temperature=self.temperature,
            json_mode=json_mode,
            max_output_tokens=self.max_output_tokens,
            metadata={"agent": self.name, **(metadata or {})},
            template=prompt.template,
            variables=dict(prompt.variables),
        )
        response = await self.client.complete(request)
        if self.tracker is not None:
            self.tracker.record(self.name, response)
        return response

    async def _call_text(self, prompt: Prompt, *, metadata: dict[str, Any] | None = None) -> str:
        return (await self._call(prompt, metadata=metadata)).text.strip()

    async def _call_json(
        self,
        prompt: Prompt,
        parse: Callable[[dict[str, Any]], T],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> T:
        """Call the model in JSON mode; if the reply is unusable, show it the error and ask again."""
        response = await self._call(prompt, json_mode=True, metadata=metadata)
        current = prompt
        for attempt in range(self.repair_attempts + 1):
            try:
                return parse(extract_json(response.text))
            except (JSONExtractionError, ValidationError) as exc:
                if attempt == self.repair_attempts:
                    raise AgentOutputError(f"{self.name}: unusable output after repairs: {exc}") from exc
                log.info("%s output rejected (%s); asking for a repair", self.name, exc)
                current = Prompt(
                    system=prompt.system,
                    user=(
                        f"{prompt.user}\n=== REPAIR ===\nYour previous reply could not be used: {exc}. "
                        "Reply again with ONLY the corrected JSON object."
                    ),
                )
                response = await self._call(
                    current, json_mode=True, metadata={**(metadata or {}), "repair": attempt + 1}
                )
        raise AssertionError("unreachable")  # pragma: no cover

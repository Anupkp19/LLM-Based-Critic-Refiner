"""Provider-neutral LLM interface plus usage accounting."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# Output budget per call. Reasoning models spend hidden reasoning tokens from this same
# budget, so it must be far larger than the visible reply. 32768 is also gpt-4.1's maximum.
DEFAULT_MAX_OUTPUT_TOKENS = 32_768


class LLMError(RuntimeError):
    """A provider call failed after all retries."""


@dataclass(frozen=True)
class LLMRequest:
    system: str
    prompt: str
    role: str
    temperature: float = 0.4
    json_mode: bool = False
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    metadata: dict[str, Any] = field(default_factory=dict)
    # When set, clients that build their own prompt (the LangChain client) render
    # ``prompts/<template>.md`` with ``variables`` instead of using system/prompt.
    template: str | None = None
    variables: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 1


class LLMClient(ABC):
    """One model behind one provider. Implementations must be safe to call concurrently."""

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    async def complete(self, request: LLMRequest) -> LLMResponse: ...

    async def aclose(self) -> None:  # pragma: no cover - optional hook
        return None


@dataclass
class UsageRecord:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    retries: int = 0


class UsageTracker:
    """Thread-safe per-agent token, latency and retry counters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, UsageRecord] = {}

    def record(self, agent: str, response: LLMResponse) -> None:
        with self._lock:
            rec = self._records.setdefault(agent, UsageRecord())
            rec.calls += 1
            rec.input_tokens += response.input_tokens
            rec.output_tokens += response.output_tokens
            rec.latency_s += response.latency_s
            rec.retries += max(0, response.attempts - 1)

    def snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {
                name: {
                    "calls": r.calls,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "latency_s": round(r.latency_s, 2),
                    "retries": r.retries,
                }
                for name, r in sorted(self._records.items())
            }

    def totals(self) -> dict[str, float]:
        snap = self.snapshot().values()
        return {
            "calls": sum(r["calls"] for r in snap),
            "input_tokens": sum(r["input_tokens"] for r in snap),
            "output_tokens": sum(r["output_tokens"] for r in snap),
            "retries": sum(r["retries"] for r in snap),
        }

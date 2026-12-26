"""OpenAI models through LangChain (``langchain-openai`` + ``langchain-core``).

Every call is an LCEL chain: ``ChatPromptTemplate | ChatOpenAI.bind(...)``.
The prompt files are converted to LangChain templates (see
:func:`critic_refiner.prompting.chat_templates`) so LangChain fills them;
repair prompts, which are built at runtime, go through a plain
system/human template instead.

Transport retries (429, 5xx, timeouts) are done by the OpenAI SDK inside
``ChatOpenAI`` (``max_retries``). This client adds a shared concurrency limit,
an overall deadline, and *parameter fallback*: some models reject optional
parameters (for example ``reasoning_effort`` on gpt-4.1, ``temperature`` on
gpt-5.1 while it reasons, or JSON mode on some gateways). When the API says a parameter is unsupported, the client
drops it, remembers that for the rest of the run, and tries again.

A reply cut off by the output token limit (reasoning tokens count towards it) is
retried with double the budget, up to ``MAX_OUTPUT_TOKENS_CEILING``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from typing import Any

from ..prompting import chat_templates
from .base import LLMClient, LLMError, LLMRequest, LLMResponse

log = logging.getLogger(__name__)

OPTIONAL_PARAMS = ("reasoning_effort", "temperature", "response_format", "max_completion_tokens")
MAX_OUTPUT_TOKENS_CEILING = 128_000  # gpt-5.1's maximum output
_PLAIN_SYSTEM, _PLAIN_HUMAN = "{system}", "{prompt}"


def content_text(content: Any) -> str:
    """AIMessage content is a string, or a list of blocks on the Responses API."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in (None, "text", "output_text"):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


def rejected_param(exc: BaseException) -> str | None:
    """Name of the optional parameter a 400 error complains about, if any."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    message = str(exc).lower()
    if status not in (400, 422) and "unsupported" not in message and "not supported" not in message:
        return None
    for param in OPTIONAL_PARAMS:
        if param in message:
            return param
    if "max_tokens" in message:
        return "max_completion_tokens"
    return None


def is_length_error(exc: BaseException) -> bool:
    """The OpenAI SDK raises this in JSON mode instead of returning the truncated message."""
    return type(exc).__name__ == "LengthFinishReasonError"


class LangChainOpenAIClient(LLMClient):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        semaphore: asyncio.Semaphore,
        timeout_s: float = 900.0,
        max_retries: int = 5,
        base_url: str = "",
        reasoning_effort: str = "",
        use_temperature: bool = False,
        use_responses_api: bool = False,
    ) -> None:
        super().__init__(model)
        try:
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_openai import ChatOpenAI
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise LLMError(
                "LangChain is not installed. Run `pip install -r requirements.txt`, or use --mock to run offline."
            ) from exc
        kwargs: dict[str, Any] = {
            "model": model,
            "api_key": api_key,
            "timeout": timeout_s,
            "max_retries": max_retries,
        }
        if base_url:
            kwargs["base_url"] = base_url
        if use_responses_api:
            kwargs["use_responses_api"] = True
            if reasoning_effort:  # the Responses API takes it as a model setting
                kwargs["reasoning_effort"] = reasoning_effort
        self._chat = ChatOpenAI(**kwargs)
        self._prompt_cls = ChatPromptTemplate
        self._semaphore = semaphore
        self._deadline_s = timeout_s * (max_retries + 1)
        self._use_temperature = use_temperature
        self._use_responses_api = use_responses_api
        self._reasoning_effort = reasoning_effort
        self._dropped: set[str] = set()

    def _bind_kwargs(self, request: LLMRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self._reasoning_effort and not self._use_responses_api:
            kwargs["reasoning_effort"] = self._reasoning_effort
        if self._use_temperature:
            kwargs["temperature"] = request.temperature
        if request.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if not self._use_responses_api:
            kwargs["max_completion_tokens"] = request.max_output_tokens
        return {k: v for k, v in kwargs.items() if k not in self._dropped}

    def _chain(self, request: LLMRequest):
        if request.template:
            system, human = chat_templates(request.template, frozenset(request.variables))
            inputs: dict[str, str] = dict(request.variables)
        else:
            system, human = _PLAIN_SYSTEM, _PLAIN_HUMAN
            inputs = {"system": request.system, "prompt": request.prompt}
        prompt = self._prompt_cls.from_messages([("system", system), ("human", human)])
        return prompt | self._chat.bind(**self._bind_kwargs(request)), inputs

    def _with_larger_budget(self, request: LLMRequest) -> LLMRequest | None:
        """The request with twice the output budget, or None if it cannot grow."""
        if self._use_responses_api or "max_completion_tokens" in self._dropped:
            return None  # no limit was sent, so the model's own maximum was reached
        budget = min(request.max_output_tokens * 2, MAX_OUTPUT_TOKENS_CEILING)
        if budget <= request.max_output_tokens:
            return None
        log.warning("%s hit the %d output token limit for role %r; retrying with %d",
                    self.model, request.max_output_tokens, request.role, budget)
        return replace(request, max_output_tokens=budget)

    async def complete(self, request: LLMRequest) -> LLMResponse:
        attempt = 0
        input_tokens = output_tokens = 0  # includes truncated attempts, which are billed too
        while True:
            attempt += 1
            chain, inputs = self._chain(request)
            started = time.perf_counter()
            try:
                async with self._semaphore:
                    message = await asyncio.wait_for(chain.ainvoke(inputs), timeout=self._deadline_s)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - classify, maybe drop a parameter
                if is_length_error(exc):
                    spent = getattr(getattr(exc, "completion", None), "usage", None)
                    input_tokens += int(getattr(spent, "prompt_tokens", 0) or 0)
                    output_tokens += int(getattr(spent, "completion_tokens", 0) or 0)
                    if larger := self._with_larger_budget(request):
                        request = larger
                        continue
                    raise LLMError(
                        f"{self.model} ran out of output tokens for role {request.role!r}; reasoning tokens count "
                        "towards the limit, so try a lower CR_REASONING_EFFORT"
                    ) from exc
                param = rejected_param(exc)
                if param and param not in self._dropped:
                    log.warning("%s rejected %r; retrying without it for the rest of the run", self.model, param)
                    self._dropped.add(param)
                    continue
                raise LLMError(f"OpenAI call for role {request.role!r} failed: {exc}") from exc

            usage = getattr(message, "usage_metadata", None) or {}
            input_tokens += int(usage.get("input_tokens", 0) or 0)
            output_tokens += int(usage.get("output_tokens", 0) or 0)
            if (getattr(message, "response_metadata", None) or {}).get("finish_reason") == "length":
                if larger := self._with_larger_budget(request):
                    request = larger
                    continue
                log.warning("%s reply for role %r is truncated at the output token limit", self.model, request.role)

            text = content_text(getattr(message, "content", ""))
            if not text.strip():
                raise LLMError(
                    f"{self.model} returned no text for role {request.role!r}; if it is a reasoning model, "
                    "the output token limit may have been spent on reasoning"
                )
            return LLMResponse(
                text=text,
                model=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_s=time.perf_counter() - started,
                attempts=attempt,
            )

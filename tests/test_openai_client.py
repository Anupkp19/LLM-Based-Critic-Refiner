"""LangChain/OpenAI client behaviour with LangChain replaced by small fakes (no network, no key)."""

import asyncio
import sys
import types

import pytest

from critic_refiner import prompting
from critic_refiner.agents.authors import RefinerAgent
from critic_refiner.llm.base import LLMError, LLMRequest
from critic_refiner.llm.openai_chat import content_text, rejected_param
from critic_refiner.problem import ATLAS_PAY


class BadRequest(Exception):
    status_code = 400


def install_fake_langchain(monkeypatch, script):
    """``script(messages, bound_kwargs)`` returns content text or raises."""
    log = {"init": None, "calls": []}

    class Bound:
        def __init__(self, kwargs):
            self.kwargs = kwargs

        async def ainvoke(self, messages):
            log["calls"].append((messages, self.kwargs))
            result = script(messages, self.kwargs)
            if isinstance(result, Exception):
                raise result
            return types.SimpleNamespace(content=result, usage_metadata={"input_tokens": 5, "output_tokens": 7})

    class ChatOpenAI:
        def __init__(self, **kwargs):
            log["init"] = kwargs

        def bind(self, **kwargs):
            return Bound(kwargs)

    class Chain:
        def __init__(self, messages, model):
            self.messages, self.model = messages, model

        async def ainvoke(self, inputs):
            filled = [(role, text.format(**inputs)) for role, text in self.messages]  # f-string semantics
            return await self.model.ainvoke(filled)

    class ChatPromptTemplate:
        def __init__(self, messages):
            self.messages = messages

        @classmethod
        def from_messages(cls, messages):
            return cls(messages)

        def __or__(self, model):
            return Chain(self.messages, model)

    lc_openai = types.ModuleType("langchain_openai")
    lc_openai.ChatOpenAI = ChatOpenAI
    lc_core = types.ModuleType("langchain_core")
    lc_prompts = types.ModuleType("langchain_core.prompts")
    lc_prompts.ChatPromptTemplate = ChatPromptTemplate
    lc_core.prompts = lc_prompts
    monkeypatch.setitem(sys.modules, "langchain_openai", lc_openai)
    monkeypatch.setitem(sys.modules, "langchain_core", lc_core)
    monkeypatch.setitem(sys.modules, "langchain_core.prompts", lc_prompts)
    return log


def make_client(**kw):
    from critic_refiner.llm.openai_chat import LangChainOpenAIClient

    return LangChainOpenAIClient(api_key="k", model="gpt-test", semaphore=asyncio.Semaphore(2), **kw)


def test_chat_openai_is_configured(monkeypatch):
    log = install_fake_langchain(monkeypatch, lambda m, k: "ok")
    make_client(reasoning_effort="high", base_url="https://gw/v1", max_retries=3, timeout_s=10)
    assert log["init"] == {"model": "gpt-test", "api_key": "k", "timeout": 10, "max_retries": 3,
                           "base_url": "https://gw/v1"}


def test_reasoning_effort_is_sent_per_call_and_dropped_if_rejected(monkeypatch):
    """gpt-5.1 takes reasoning_effort; gpt-4.1 is non-reasoning and rejects it."""

    def script(messages, kwargs):
        if "reasoning_effort" in kwargs:
            return BadRequest("Unrecognized request argument supplied: reasoning_effort")
        return "ok"

    log = install_fake_langchain(monkeypatch, script)
    resp = asyncio.run(make_client(reasoning_effort="high").complete(LLMRequest(system="s", prompt="p", role="x")))
    assert log["calls"][0][1]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in log["calls"][1][1] and resp.attempts == 2


def test_plain_request_json_mode_and_usage(monkeypatch):
    log = install_fake_langchain(monkeypatch, lambda m, k: '{"a": 1}')
    req = LLMRequest(system="sys {x}", prompt="user {y}", role="judge", json_mode=True, max_output_tokens=99)
    resp = asyncio.run(make_client().complete(req))
    messages, kwargs = log["calls"][0]
    assert messages == [("system", "sys {x}"), ("human", "user {y}")]  # braces in plain text survive
    assert kwargs == {"response_format": {"type": "json_object"}, "max_completion_tokens": 99}
    assert (resp.text, resp.input_tokens, resp.output_tokens) == ('{"a": 1}', 5, 7)


def test_template_request_is_filled_by_langchain(monkeypatch):
    log = install_fake_langchain(monkeypatch, lambda m, k: "# design")
    prompt = prompting.render("refiner_revise", problem="P {json}", design="D", feedback="F", version=3)
    req = LLMRequest(system=prompt.system, prompt=prompt.user, role="refiner",
                     template=prompt.template, variables=prompt.variables)
    asyncio.run(make_client().complete(req))
    (_, system), (_, user) = log["calls"][0][0]
    assert system == prompt.system and user == prompt.user


def test_unsupported_parameter_is_dropped_and_remembered(monkeypatch):
    def script(messages, kwargs):
        if "temperature" in kwargs:
            return BadRequest("Unsupported parameter: 'temperature' is not supported with this model.")
        return "fine"

    log = install_fake_langchain(monkeypatch, script)
    client = make_client(use_temperature=True)
    req = LLMRequest(system="s", prompt="p", role="critic", temperature=0.3)
    assert asyncio.run(client.complete(req)).attempts == 2
    asyncio.run(client.complete(req))
    assert "temperature" not in log["calls"][-1][1] and len(log["calls"]) == 3


def test_other_errors_raise(monkeypatch):
    install_fake_langchain(monkeypatch, lambda m, k: RuntimeError("boom"))
    with pytest.raises(LLMError, match="boom"):
        asyncio.run(make_client().complete(LLMRequest(system="s", prompt="p", role="critic")))


def test_empty_reply_raises(monkeypatch):
    install_fake_langchain(monkeypatch, lambda m, k: "")
    with pytest.raises(LLMError, match="no text"):
        asyncio.run(make_client().complete(LLMRequest(system="s", prompt="p", role="critic")))


def test_responses_api_skips_token_param(monkeypatch):
    log = install_fake_langchain(monkeypatch, lambda m, k: "ok")
    client = make_client(use_responses_api=True, reasoning_effort="medium")
    asyncio.run(client.complete(LLMRequest(system="s", prompt="p", role="x")))
    assert log["init"]["use_responses_api"] is True and log["init"]["reasoning_effort"] == "medium"
    assert log["calls"][0][1] == {}


def test_agent_passes_template_through(monkeypatch):
    log = install_fake_langchain(monkeypatch, lambda m, k: "## 1. Executive summary and key trade-offs\n")
    agent = RefinerAgent("refiner", make_client(), temperature=0.7)
    plan = types.SimpleNamespace(render=lambda: "PLAN")
    asyncio.run(agent.draft(ATLAS_PAY, plan))
    user = log["calls"][0][0][1][1]
    assert "=== PLAN ===\nPLAN" in user and "Atlas Pay" in user


@pytest.mark.parametrize("name", prompting.available())
def test_langchain_templates_match_string_templates(name):
    values = {k: f"<{k} with {{braces}} and $dollars>" for k in (
        "problem", "rubric", "plan", "design", "feedback", "version", "persona", "criteria_keys", "max_items",
        "red_team", "items", "name", "limit", "previous", "rubric_summary", "critiques", "votes")}
    expected = prompting.render(name, **values)
    system, user = prompting.chat_templates(name, frozenset(values))
    assert system.format(**values) == expected.system
    assert user.format(**values) == expected.user


def test_helpers():
    assert content_text([{"type": "text", "text": "a"}, {"type": "reasoning"}, "b"]) == "ab"
    assert rejected_param(BadRequest("response_format json_object is not supported")) == "response_format"
    assert rejected_param(BadRequest("Use max_completion_tokens instead of max_tokens")) == "max_completion_tokens"
    assert rejected_param(RuntimeError("rate limited")) is None

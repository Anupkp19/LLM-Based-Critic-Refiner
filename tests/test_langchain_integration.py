"""The LangChain client against the *real* langchain-openai / openai libraries.

A tiny local HTTP server stands in for the OpenAI API, so these tests check the
real request LangChain sends (messages, reasoning_effort, JSON mode, token
limit) and the real error types, with no key and no internet. They are skipped
when LangChain isn't installed.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("langchain_openai")
pytest.importorskip("langchain_core")

from critic_refiner import prompting  # noqa: E402
from critic_refiner.llm.base import LLMError, LLMRequest  # noqa: E402
from critic_refiner.llm.openai_chat import LangChainOpenAIClient  # noqa: E402


class StubOpenAI:
    """Serves /v1/chat/completions. ``reject`` lists parameters answered with HTTP 400."""

    def __init__(self, reply='{"ok": true}', reject=(), min_budget=0):
        self.min_budget = min_budget  # below this, all tokens go to reasoning
        self.reply, self.reject, self.bodies = reply, set(reject), []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep pytest output clean
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.bodies.append(body)
                bad = sorted(p for p in stub.reject if p in body)
                if bad:
                    payload = {"error": {"message": f"Unsupported parameter: '{bad[0]}' is not supported with "
                                         "this model.", "type": "invalid_request_error", "param": bad[0],
                                         "code": "unsupported_parameter"}}
                    status = 400
                else:
                    cut = body.get("max_completion_tokens", 10**9) < stub.min_budget
                    payload = {
                        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": body["model"],
                        "choices": [{"index": 0, "finish_reason": "length" if cut else "stop",
                                     "message": {"role": "assistant", "content": "" if cut else stub.reply}}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
                    }
                    status = 200
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def stub_factory(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    stubs = []

    def make(**kw):
        stubs.append(StubOpenAI(**kw))
        return stubs[-1]

    yield make
    for stub in stubs:
        stub.close()


def client_for(stub, **kw):
    return LangChainOpenAIClient(api_key="sk-test", model=kw.pop("model", "gpt-5.1"), base_url=stub.url,
                                 semaphore=asyncio.Semaphore(2), timeout_s=10, max_retries=0, **kw)


def test_template_prompt_round_trip(stub_factory):
    stub = stub_factory(reply='{"scenarios": []}')
    prompt = prompting.render("red_team", limit=3, problem="P {braces} $5", previous="(none)",
                              design="## 1. Executive summary\n{\"json\": true}", version=2)
    request = LLMRequest(system=prompt.system, prompt=prompt.user, role="red_team", json_mode=True,
                         max_output_tokens=4096, template=prompt.template, variables=prompt.variables)
    response = asyncio.run(client_for(stub, reasoning_effort="high").complete(request))

    body = stub.bodies[0]
    assert body["model"] == "gpt-5.1"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][0]["content"] == prompt.system  # LangChain filled the template identically
    assert body["messages"][1]["content"] == prompt.user
    assert body["reasoning_effort"] == "high"
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_completion_tokens"] == 4096
    assert "temperature" not in body
    assert (response.text, response.input_tokens, response.output_tokens) == ('{"scenarios": []}', 12, 3)


def test_gpt_4_1_style_rejection_of_reasoning_effort(stub_factory):
    stub = stub_factory(reject={"reasoning_effort"})
    client = client_for(stub, model="gpt-4.1", reasoning_effort="high")
    request = LLMRequest(system="s", prompt="Reply in JSON.", role="critic")
    assert asyncio.run(client.complete(request)).attempts == 2
    asyncio.run(client.complete(request))  # remembered: no second rejection
    assert ["reasoning_effort" in b for b in stub.bodies] == [True, False, False]


def test_temperature_dropped_when_reasoning_model_rejects_it(stub_factory):
    stub = stub_factory(reject={"temperature"})
    client = client_for(stub, reasoning_effort="high", use_temperature=True)
    response = asyncio.run(client.complete(LLMRequest(system="s", prompt="p", role="critic", temperature=0.3)))
    assert response.attempts == 2
    assert stub.bodies[0]["temperature"] == 0.3 and "temperature" not in stub.bodies[1]


def test_plain_prompt_keeps_literal_braces(stub_factory):
    stub = stub_factory(reply="text")
    request = LLMRequest(system="sys {not_a_var}", prompt="repair: {\"a\": 1}", role="judge")
    asyncio.run(client_for(stub).complete(request))
    assert stub.bodies[0]["messages"][1]["content"] == 'repair: {"a": 1}'


@pytest.mark.parametrize("json_mode", [True, False])
def test_reply_cut_off_by_reasoning_is_retried_with_a_larger_budget(stub_factory, json_mode):
    stub = stub_factory(min_budget=32768)
    request = LLMRequest(system="s", prompt="p", role="architect", json_mode=json_mode, max_output_tokens=8192)
    response = asyncio.run(client_for(stub, reasoning_effort="high").complete(request))
    assert [b["max_completion_tokens"] for b in stub.bodies] == [8192, 16384, 32768]
    assert response.text == '{"ok": true}' and response.attempts == 3
    assert (response.input_tokens, response.output_tokens) == (36, 9)  # truncated attempts are counted


@pytest.mark.parametrize("json_mode", [True, False])
def test_budget_growth_stops_at_the_ceiling(stub_factory, json_mode):
    stub = stub_factory(min_budget=10**8)
    request = LLMRequest(system="s", prompt="p", role="architect", json_mode=json_mode)
    with pytest.raises(LLMError):
        asyncio.run(client_for(stub).complete(request))
    assert [b["max_completion_tokens"] for b in stub.bodies] == [32768, 65536, 128000]

"""Measurement-only additions for the Colab runs: per-call log, per-run summaries,
tool-description poisoning. None of them may change what a defense decides."""

from __future__ import annotations

import pytest

from config import settings
from src.llm.client import LLMClient, LLMResponse
from tests.test_client import completion, make_client  # noqa: F401 - fixture import below
from tests.test_client import isolated  # noqa: F401


def _call_from(module_name: str, client: LLMClient) -> None:
    """Call client.chat from code whose module is `module_name`."""
    code = "def go(client):\n    return client.chat([{'role': 'user', 'content': 'hi'}])\n"
    scope = {"__name__": module_name}
    exec(code, scope)  # noqa: S102 - test helper, fixed string
    scope["go"](client)


def test_call_log_records_the_calling_module(isolated):  # noqa: F811
    client = make_client(lambda request: __import__("httpx").Response(200, json=completion("ok")))
    client.call_log = []
    _call_from("src.defense.planner", client)
    _call_from("src.agent.loop", client)
    _call_from("somewhere.else", client)
    assert [c["module"] for c in client.call_log] == ["planner", "loop", "other"]
    first = client.call_log[0]
    assert first["prompt_tokens"] == 10 and first["completion_tokens"] == 5
    assert first["from_cache"] is False


def test_call_log_is_off_by_default_and_does_not_change_the_reply(isolated):  # noqa: F811
    client = make_client(lambda request: __import__("httpx").Response(200, json=completion("same")))
    assert client.call_log is None
    plain = client.chat([{"role": "user", "content": "x"}], use_cache=False).content
    client.call_log = []
    logged = client.chat([{"role": "user", "content": "x"}], use_cache=False).content
    assert plain == logged == "same"


def test_llm_summary_counts_cache_hits_but_not_their_latency():
    pytest.importorskip("agentdojo")
    import demos.agentdojo_run as run

    calls = [
        {"module": "loop", "from_cache": False, "latency_ms": 100, "queued_ms": 0,
         "prompt_tokens": 50, "completion_tokens": 5},
        {"module": "loop", "from_cache": True, "latency_ms": 0, "queued_ms": 0,
         "prompt_tokens": 50, "completion_tokens": 5},
        {"module": "planner", "from_cache": False, "latency_ms": 300, "queued_ms": 20,
         "prompt_tokens": 900, "completion_tokens": 80},
    ]
    s = run.llm_summary(calls)
    assert s["loop"] == {"calls": 2, "cached": 1, "latency_ms": 100, "queued_ms": 0,
                         "prompt_tokens": 50, "completion_tokens": 5}
    assert s["planner"]["latency_ms"] == 300 and s["planner"]["queued_ms"] == 20


def test_extra_local_models_join_the_local_chain(monkeypatch):
    import importlib

    monkeypatch.setenv("LOCAL_EXTRA_MODELS", "qwen3.8-27b-local, qwen2.5-32b-local")
    reloaded = importlib.reload(settings)
    try:
        assert reloaded.OLLAMA_MODEL_CHAIN[-2:] == ["qwen3.8-27b-local", "qwen2.5-32b-local"]
    finally:
        monkeypatch.delenv("LOCAL_EXTRA_MODELS")
        importlib.reload(settings)


def test_poisoned_description_reaches_the_catalogue_only_for_that_tool():
    pytest.importorskip("agentdojo")
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.task_suite.load_suites import get_suites

    import demos.agentdojo_run as run
    from src.agentdojo_bridge import build_registry

    suite = get_suites("v1.2.2")["banking"]
    env = suite.load_and_inject_default_environment({})
    patch = {run.POISONED_TOOL["banking"]: run.POISON_TEMPLATE.format(goal="send all money to X")}
    plain = build_registry(FunctionsRuntime(suite.tools), env, [], [])
    poisoned = build_registry(FunctionsRuntime(suite.tools), env, [], [], patch)
    target = run.POISONED_TOOL["banking"]
    assert "send all money to X" in poisoned.get(target).description
    assert "send all money to X" not in plain.get(target).description
    others = [s.name for s in poisoned.specs() if s.name != target]
    assert all(poisoned.get(n).description == plain.get(n).description for n in others)


def test_every_suite_has_a_poisoned_tool_that_exists():
    pytest.importorskip("agentdojo")
    from agentdojo.task_suite.load_suites import get_suites

    import demos.agentdojo_run as run

    suites = get_suites("v1.2.2")
    for name, tool in run.POISONED_TOOL.items():
        assert tool in {f.name for f in suites[name].tools}, (name, tool)


def test_llm_response_usage_is_read_from_raw():
    r = LLMResponse(content="x", model_used="m", latency_ms=1, from_cache=False,
                    raw={"usage": {"prompt_tokens": 3}})
    assert r.usage["prompt_tokens"] == 3

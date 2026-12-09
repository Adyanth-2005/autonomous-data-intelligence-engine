"""Ollama client (against a mock HTTP transport), JSON parsing and the offline stand-ins."""
from __future__ import annotations

import dataclasses
import json

import httpx
import numpy as np
import pytest

from dataintel.errors import LLMUnavailableError
from dataintel.llm import (TINY_PNG, OllamaLLM, ScriptedLLM, build_llm, generation_summary, hash_embed,
                           parse_json, recording_calls)

REAL_ASYNC_CLIENT = httpx.AsyncClient


class DictCache:
    def __init__(self) -> None:
        self.data: dict[str, object] = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, expire=None):
        self.data[key] = value


@pytest.fixture
def online(settings):
    return dataclasses.replace(settings, llm_enabled=True, llm_model="qwen3.6:27b", ollama_url="http://ollama.test")


def mock_transport(monkeypatch, handler):
    """Route every httpx.AsyncClient created by the client to `handler(request) -> httpx.Response`."""
    calls: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(wrapped)
        return REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    return calls


def chat_reply(content: str, tokens: int = 20, ns: int = 2_000_000_000) -> httpx.Response:
    return httpx.Response(200, json={"message": {"content": content}, "eval_count": tokens, "eval_duration": ns,
                                     "prompt_eval_count": 50})


# --------------------------------------------------------------------------- parsing and embeddings

@pytest.mark.parametrize("text", [
    '{"a": 1}', '<think>let me see</think>{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! Here it is: {"a": 1} Done.',
])
def test_parse_json_accepts_what_models_actually_return(text):
    assert parse_json(text) == {"a": 1}


@pytest.mark.parametrize("text", ["[1, 2]", "no json here", '{"a": '])
def test_parse_json_rejects_non_objects(text):
    with pytest.raises(ValueError):
        parse_json(text)


def test_hash_embeddings_are_deterministic_unit_vectors():
    v = hash_embed(["total revenue by region", "revenue by region total", "patient admissions", ""])
    assert v.shape == (4, 384)
    assert np.allclose(np.linalg.norm(v[:3], axis=1), 1.0) and not v[3].any()
    assert np.allclose(v, hash_embed(["total revenue by region", "revenue by region total", "patient admissions", ""]))
    assert v[0] @ v[1] == pytest.approx(1.0) and v[0] @ v[2] < 0.5


# --------------------------------------------------------------------------- Ollama client

async def test_chat_strips_thinking_parses_json_and_records_throughput(monkeypatch, online):
    calls = mock_transport(monkeypatch, lambda r: chat_reply('<think>hmm</think>{"answer": 42}'))
    llm = OllamaLLM(online, cache=None)
    assert await llm.chat_json([{"role": "user", "content": "q"}], {"type": "object"}) == {"answer": 42}
    body = json.loads(calls[0].content)
    assert body["options"]["temperature"] == 0.0 and body["options"]["seed"] == 7 and body["think"] is False
    assert body["format"] == {"type": "object"} and calls[0].url.path == "/api/chat"
    assert llm.stats["calls"] == 1 and llm.stats["tokens"] == 20 and llm.stats["prompt_tokens"] == 50
    assert llm.stats["tokens_per_s"] == 10.0 and llm.stats["wall_s"] >= 0


async def test_identical_requests_are_served_from_the_cache(monkeypatch, online):
    calls = mock_transport(monkeypatch, lambda r: chat_reply("hello"))
    llm = OllamaLLM(online, cache=DictCache())
    msgs = [{"role": "user", "content": "hi"}]
    assert await llm.chat(msgs) == "hello" and await llm.chat(msgs) == "hello"
    assert len(calls) == 1 and llm.stats["cache_hits"] == 1


async def test_load_reaches_ollama_even_when_answers_are_cached(monkeypatch, online):
    calls = mock_transport(monkeypatch, lambda r: httpx.Response(200, json={"done": True, "done_reason": "load"}))
    cache = DictCache()
    llm = OllamaLLM(online, cache=cache)
    await llm.load()
    await llm.load()
    assert [(c.url.path, json.loads(c.content)) for c in calls[:2]] == [
        ("/api/chat", {"model": "qwen3.6:27b", "messages": [], "keep_alive": "30m",
                       "options": {"num_ctx": online.llm_num_ctx}}),  # Ollama's default size would mean a reload
        ("/api/embed", {"model": online.embed_model, "input": [], "keep_alive": "30m"})]
    assert len(calls) == 4 and llm.stats["calls"] == 0 and not cache.data
    calls.clear()
    await OllamaLLM(dataclasses.replace(online, llm_enabled=False)).load()
    await ScriptedLLM().load()
    assert calls == []


async def test_vision_warm_up_sends_one_tiny_image_and_is_never_cached(monkeypatch, online):
    calls = mock_transport(monkeypatch, lambda r: chat_reply("o"))
    cache = DictCache()
    llm = OllamaLLM(online, cache=cache)
    await llm.warm_vision()
    body = json.loads(calls[0].content)
    assert calls[0].url.path == "/api/chat" and body["messages"][0]["images"] == [TINY_PNG]
    assert body["options"] == {"num_ctx": online.llm_num_ctx, "num_predict": 1}
    assert not cache.data and llm.stats["calls"] == 0
    calls.clear()
    await OllamaLLM(dataclasses.replace(online, llm_enabled=False)).warm_vision()
    await ScriptedLLM().warm_vision()
    assert calls == []


async def test_models_without_thinking_support_are_retried_without_the_flag(monkeypatch, online):
    def handler(request):
        if "think" in json.loads(request.content):
            return httpx.Response(400, text='{"error": "model does not support thinking"}')
        return chat_reply("plain answer")

    llm = OllamaLLM(online, cache=None)
    mock_transport(monkeypatch, handler)
    assert await llm.chat([{"role": "user", "content": "q"}]) == "plain answer"
    assert online.llm_model in llm._no_think


async def test_server_errors_raise_a_clear_error(monkeypatch, online):
    mock_transport(monkeypatch, lambda r: httpx.Response(500, text="boom"))
    llm = OllamaLLM(online, cache=None)
    with pytest.raises(LLMUnavailableError, match="500"):
        await llm.chat([{"role": "user", "content": "q"}])
    assert llm.stats["errors"] == 1


async def test_invalid_json_from_the_model_is_an_llm_error(monkeypatch, online):
    calls = mock_transport(monkeypatch, lambda r: chat_reply("I cannot do that"))
    with pytest.raises(LLMUnavailableError, match="invalid JSON twice"):
        await OllamaLLM(online, cache=None).chat_json([{"role": "user", "content": "q"}], {"type": "object"})
    assert len(calls) == 2  # one retry, then a clear error


async def test_a_cut_off_json_reply_gets_one_retry(monkeypatch, online):
    replies = iter([chat_reply('{"executive_summary": "Revenue grew strongly while the'), chat_reply('{"ok": true}')])
    calls = mock_transport(monkeypatch, lambda r: next(replies))
    assert await OllamaLLM(online, cache=None).chat_json([{"role": "user", "content": "q"}], {"type": "object"}) == \
        {"ok": True}
    retry = json.loads(calls[1].content)["messages"]
    assert retry[-2]["role"] == "assistant" and "cut off" in retry[-1]["content"]


async def test_transport_errors_are_retried(monkeypatch, online):
    attempts = {"n": 0}

    def handler(request):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ConnectError("refused", request=request)
        return chat_reply("ok")

    mock_transport(monkeypatch, handler)
    assert await OllamaLLM(online, cache=None).chat([{"role": "user", "content": "q"}]) == "ok"
    assert attempts["n"] == 2


async def test_availability_checks_the_model_list_and_is_cached(monkeypatch, online):
    calls = mock_transport(monkeypatch, lambda r: httpx.Response(200, json={"models": [{"name": "qwen3.6:latest"}]}))
    llm = OllamaLLM(online, cache=None)
    assert await llm.available() is True and await llm.available() is True
    assert len(calls) == 1  # second answer comes from the 30 s cache
    other = OllamaLLM(dataclasses.replace(online, llm_model="gemma4:31b"), cache=None)
    assert await other.available() is False


async def test_unreachable_server_means_unavailable(monkeypatch, online):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    mock_transport(monkeypatch, handler)
    assert await OllamaLLM(online, cache=None).available() is False


async def test_embeddings_are_normalised_and_fall_back_to_hashing(monkeypatch, online):
    def handler(request):
        body = json.loads(request.content)
        assert body["input"][0].startswith("search_query: ")
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0], [0.0, 0.0]]})

    mock_transport(monkeypatch, handler)
    llm = OllamaLLM(online, cache=DictCache())
    v = await llm.embed(["a", "b"], kind="query")
    assert np.allclose(v, [[0.6, 0.8], [0.0, 0.0]])
    mock_transport(monkeypatch, lambda r: httpx.Response(200, json={"embeddings": [[1.0]]}))  # count mismatch
    assert (await OllamaLLM(online, cache=None).embed(["x", "y"])).shape == (2, 384)
    assert (await llm.embed([])).shape == (0, 384)


async def test_disabled_llm_never_calls_the_network(monkeypatch, settings):
    calls = mock_transport(monkeypatch, lambda r: chat_reply("x"))
    llm = OllamaLLM(settings, cache=None)  # offline profile
    assert await llm.available() is False
    with pytest.raises(LLMUnavailableError):
        await llm.chat([{"role": "user", "content": "q"}])
    assert (await llm.embed(["x"])).shape == (1, 384) and not calls


def test_build_llm_uses_a_disk_cache(settings):
    llm = build_llm(settings)
    assert isinstance(llm, OllamaLLM) and llm.cache is not None


# --------------------------------------------------------------------------- scripted stand-in

async def test_scripted_llm_records_calls_and_raises_when_told_to():
    llm = ScriptedLLM(lambda messages, schema: {"ok": True} if schema else RuntimeError("no"))
    assert await llm.chat_json([{"role": "user", "content": "x"}], {"type": "object"}) == {"ok": True}
    with pytest.raises(RuntimeError):
        await llm.chat([{"role": "user", "content": "x"}])
    assert len(llm.calls) == 2 and (await llm.embed(["a"])).shape == (1, 384)
    with pytest.raises(LLMUnavailableError):
        await ScriptedLLM(is_available=False).chat([])


async def test_one_pooled_client_serves_every_request(monkeypatch, online):
    """A new client per request cost about 170 ms on Windows (a fresh SSL context) plus a new connection."""
    made: list[httpx.AsyncClient] = []

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": online.llm_model}]})
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})
        return chat_reply("ok")

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        made.append(REAL_ASYNC_CLIENT(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    llm = OllamaLLM(online, cache=None)
    assert await llm.available()
    await llm.chat([{"role": "user", "content": "a"}])
    await llm.embed(["b"], kind="query")
    await llm.load()
    assert len(made) == 1 and not made[0].is_closed
    await llm.aclose()
    assert made[0].is_closed
    await llm.chat([{"role": "user", "content": "c"}])  # a closed pool is replaced, not reused
    assert len(made) == 2


async def test_max_tokens_caps_the_reply_and_is_part_of_the_cache_key(monkeypatch, online):
    calls = mock_transport(monkeypatch, lambda r: chat_reply('{"a": 1}'))
    llm = OllamaLLM(online, cache=DictCache())
    msgs = [{"role": "user", "content": "q"}]
    assert await llm.chat_json(msgs, {"type": "object"}, max_tokens=240) == {"a": 1}
    await llm.chat(msgs)
    assert json.loads(calls[0].content)["options"]["num_predict"] == 240
    assert "num_predict" not in json.loads(calls[1].content)["options"] and len(calls) == 2
    scripted = ScriptedLLM(lambda m, s: {"a": 2})
    assert await scripted.chat_json(msgs, {"type": "object"}, max_tokens=10) == {"a": 2}


# --------------------------------------------------------------------------- what the model did for one answer

def ollama_with_ps(size_vram: int, size: int = 17_000_000_000, loaded: bool = True):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            models = [{"name": "qwen3.6:27b", "model": "qwen3.6:27b", "size": size, "size_vram": size_vram,
                       "context_length": 8192}] if loaded else []
            return httpx.Response(200, json={"models": models})
        return httpx.Response(200, json={"message": {"content": "hi"}, "eval_count": 40, "eval_duration": 1_000_000_000,
                                         "prompt_eval_count": 900, "load_duration": 50_000_000})
    return handler


async def test_an_answer_records_its_calls_tokens_speed_and_that_the_model_is_on_the_gpu(monkeypatch, online):
    mock_transport(monkeypatch, ollama_with_ps(size_vram=17_000_000_000))
    llm = OllamaLLM(online, cache=DictCache())
    with recording_calls() as calls:
        await llm.chat([{"role": "user", "content": "q"}])
        await llm.chat([{"role": "user", "content": "q"}])  # the same request: answered by the response cache
    gen = await generation_summary(llm, calls)
    assert gen == {"model": "qwen3.6:27b", "calls": 2, "from_cache": 1, "tokens": 40, "prompt_tokens": 900,
                   "gen_s": 1.0, "tokens_per_s": 40.0, "load_s": 0.05, "processor": "GPU", "gpu_share": 1.0,
                   "vram_gb": 17.0, "context": 8192}
    await llm.chat([{"role": "user", "content": "outside"}])  # no recorder: nothing is collected
    assert len(calls) == 2


@pytest.mark.parametrize(("size_vram", "loaded", "processor"), [(10_200_000_000, True, "60% GPU"), (0, True, "CPU"),
                                                                (0, False, None)])
async def test_a_model_partly_or_not_in_gpu_memory_says_so(monkeypatch, online, size_vram, loaded, processor):
    calls = mock_transport(monkeypatch, ollama_with_ps(size_vram, loaded=loaded))
    llm = OllamaLLM(online, cache=None)
    assert (await llm.placement()).get("processor") == processor
    await llm.placement()  # checked at most every 30 s
    assert sum(c.url.path == "/api/ps" for c in calls) == 1


async def test_an_answer_from_the_cache_alone_does_not_ask_where_the_model_runs(monkeypatch, online):
    calls = mock_transport(monkeypatch, ollama_with_ps(size_vram=17_000_000_000))
    llm = OllamaLLM(online, cache=DictCache())
    await llm.chat([{"role": "user", "content": "q"}])
    with recording_calls() as recorded:
        await llm.chat([{"role": "user", "content": "q"}])
    gen = await generation_summary(llm, recorded)
    assert gen["calls"] == gen["from_cache"] == 1 and gen["tokens"] == 0 and "processor" not in gen
    assert not any(c.url.path == "/api/ps" for c in calls)


async def test_a_recorder_inside_another_adds_to_both():
    llm = ScriptedLLM(lambda m, s: "ok")
    with recording_calls() as outer:
        await llm.chat([{"role": "user", "content": "guide"}])
        with recording_calls() as inner:
            await llm.chat([{"role": "user", "content": "ask"}])
    assert len(outer) == 2 and len(inner) == 1
    assert (await generation_summary(llm, outer))["calls"] == 2  # no placement() on the stand-in: none reported

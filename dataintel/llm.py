"""Async client for a locally hosted LLM served by Ollama.

- Structured output: a JSON schema is passed in Ollama's `format` field.
- Deterministic: temperature 0 and a fixed seed, so responses can be cached.
- Resilient: retries with backoff, a concurrency cap, and a clear
  LLMUnavailableError so callers can fall back to deterministic logic.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Protocol

import httpx
import numpy as np
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import Settings
from .errors import LLMUnavailableError

log = logging.getLogger(__name__)

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# A 64x64 chequer (PNG, base64) for warm_vision: small enough to cost four image tokens.
TINY_PNG = ("iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAfUlEQVR42u3ZUQmAMBQF0M0IshBawgyWMJUh1sESxtEMTxhTPO/78eDA/"
            "di4uYxTisy+nKH97Zib3h/SxwcAAAAAAAAAAACg3+S6Xq9630fvixAAAAAAAAAAAADA8/+AfkCEAAAAAAAAAAAA9AP6ARECAAAAAAAAAAD4"
            "HeAGs+oXFef1pioAAAAASUVORK5CYII=")


class LLM(Protocol):
    async def available(self) -> bool: ...

    async def chat(self, messages: list[dict[str, str]], *, model: str | None = None,
                   schema: dict[str, Any] | None = None, temperature: float = 0.0,
                   max_tokens: int | None = None) -> str: ...

    async def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any], *,
                        model: str | None = None, max_tokens: int | None = None) -> dict[str, Any]: ...

    async def embed(self, texts: list[str], kind: str = "document") -> np.ndarray: ...

    async def load(self) -> None: ...

    async def warm_vision(self) -> None: ...


# The language-model calls behind one answer, so the answer can say which model did the work, where it ran and how
# fast. A tuple of lists: a recorder inside another (the guide handing a question to Ask) adds to both.
_RECORDERS: ContextVar[tuple[list[dict[str, Any]], ...]] = ContextVar("llm_recorders", default=())


@contextmanager
def recording_calls() -> Iterator[list[dict[str, Any]]]:
    """Collect the chat calls made inside the block, including those of tasks and threads it starts."""
    calls: list[dict[str, Any]] = []
    token = _RECORDERS.set((*_RECORDERS.get(), calls))
    try:
        yield calls
    finally:
        _RECORDERS.reset(token)


def _record(call: dict[str, Any]) -> None:
    for calls in _RECORDERS.get():
        calls.append(call)


async def generation_summary(llm: Any, calls: list[dict[str, Any]]) -> dict[str, Any]:
    """What the language model did for one answer: its calls, how many the response cache answered, the tokens it
    generated and how fast, and where the model is held (its share in GPU memory, when the model reports it)."""
    live = [c for c in calls if not c.get("cached")]
    tokens = sum(int(c.get("tokens") or 0) for c in live)
    gen_s = sum(float(c.get("gen_s") or 0.0) for c in live)
    out: dict[str, Any] = {
        "model": next((c["model"] for c in calls if c.get("model")), None), "calls": len(calls),
        "from_cache": len(calls) - len(live), "tokens": tokens,
        "prompt_tokens": sum(int(c.get("prompt_tokens") or 0) for c in live), "gen_s": round(gen_s, 2),
        "tokens_per_s": round(tokens / gen_s, 1) if tokens and gen_s else None,
        "load_s": round(sum(float(c.get("load_s") or 0.0) for c in live), 2)}
    placement = getattr(llm, "placement", None)
    if live and placement is not None:
        out.update(await placement())
    return out


def parse_json(text: str) -> dict[str, Any]:
    text = THINK_RE.sub("", text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def hash_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    """Deterministic bag-of-words hashing embeddings (fallback when no embedding model)."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
            out[i, h % dim] += 1.0 if (h >> 9) & 1 else -1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


class OllamaLLM:
    def __init__(self, settings: Settings, cache: Any | None = None) -> None:
        self.settings = settings
        self.cache = cache
        self._semaphores: dict[int, asyncio.Semaphore] = {}
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
            weakref.WeakKeyDictionary())
        self._available: tuple[float, bool] | None = None
        self._placement: tuple[float, dict[str, Any]] | None = None
        # tokens/s is generated tokens over generation time across all calls; wall_s is request time (no queueing)
        self.stats: dict[str, Any] = {"calls": 0, "cache_hits": 0, "tokens": 0, "prompt_tokens": 0, "gen_s": 0.0,
                                       "wall_s": 0.0, "tokens_per_s": None, "last_tokens_per_s": None, "errors": 0}
        self._no_think: set[str] = set()

    def _sem(self) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        if loop_id not in self._semaphores:
            self._semaphores[loop_id] = asyncio.Semaphore(self.settings.llm_max_concurrency)
        return self._semaphores[loop_id]

    def _http(self) -> httpx.AsyncClient:
        """One pooled client per event loop, kept open. A new client for every request cost about 170 ms on Windows
        (httpx loads the certificate bundle into a new SSL context each time, even for plain http) plus a new TCP
        connection to Ollama: more than the embedding of a short question takes."""
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=httpx.Timeout(self.settings.llm_timeout_s, connect=5.0),
                                       limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=120))
            self._clients[loop] = client
        return client

    async def aclose(self) -> None:
        """Close the pooled client of the running event loop (the API calls this when it shuts down)."""
        client = self._clients.pop(asyncio.get_running_loop(), None)
        if client is not None:
            await client.aclose()

    async def available(self) -> bool:
        if not self.settings.llm_enabled:
            return False
        now = time.monotonic()
        if self._available and now - self._available[0] < 30:
            return self._available[1]
        ok = False
        try:
            r = await self._http().get(f"{self.settings.ollama_url}/api/tags", timeout=3.0)
            if r.status_code == 200:
                names = {m.get("name") for m in r.json().get("models", [])}
                ok = self.settings.llm_model in names or any(
                    n and n.split(":")[0] == self.settings.llm_model.split(":")[0] for n in names)
        except Exception:
            ok = False
        self._available = (now, ok)
        return ok

    async def placement(self) -> dict[str, Any]:
        """Where Ollama holds the chat model: its share in GPU memory, from /api/ps (what `ollama ps` shows as
        "100% GPU"). Checked at most every 30 s; empty when the model is not loaded or Ollama does not answer."""
        now = time.monotonic()
        if self._placement and now - self._placement[0] < 30:
            return self._placement[1]
        info: dict[str, Any] = {}
        try:
            r = await self._http().get(f"{self.settings.ollama_url}/api/ps", timeout=3.0)
            models = (r.json().get("models") or []) if r.status_code == 200 else []
            for m in models:
                if self.settings.llm_model in (m.get("name"), m.get("model")) and m.get("size"):
                    share = min(1.0, (m.get("size_vram") or 0) / m["size"])
                    info = {"processor": "GPU" if share >= 0.995 else "CPU" if share < 0.005 else f"{share:.0%} GPU",
                            "gpu_share": round(share, 3), "vram_gb": round((m.get("size_vram") or 0) / 1e9, 1),
                            "context": m.get("context_length")}
        except (httpx.HTTPError, OSError, ValueError):
            info = {}
        self._placement = (now, info)
        return info

    def _cache_key(self, payload: dict[str, Any]) -> str:
        return "llm:" + hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    async def load(self) -> None:
        """Load the chat and embedding models into GPU memory without generating anything.

        Ollama loads a model when it gets a request with no messages or no input. A warm-up question would not do:
        once it is in the response cache it never reaches Ollama, so the first real question paid the load instead.
        The chat model is loaded with the same context size the questions ask for: loaded with Ollama's default
        size instead, the first question reloads it (about 25 s for the 27B model).
        """
        if not self.settings.llm_enabled:
            return
        await self._post("/api/chat", {"model": self.settings.llm_model, "messages": [], "keep_alive": "30m",
                                       "options": {"num_ctx": self.settings.llm_num_ctx}})
        await self._post("/api/embed", {"model": self.settings.embed_model, "input": [], "keep_alive": "30m"})

    async def warm_vision(self) -> None:
        """Pass one tiny image through the chat model and generate a single token. The first image after a load is
        slow (about 20 s while the vision encoder warms up on the GPU), so the API does this once at start instead of
        making the first visitor with a screenshot wait. Not cached; fails quietly on models without vision."""
        if not self.settings.llm_enabled:
            return
        await self._post("/api/chat", {"model": self.settings.llm_model, "stream": False, "keep_alive": "30m",
                                       "messages": [{"role": "user", "content": "ok", "images": [TINY_PNG]}],
                                       "options": {"num_ctx": self.settings.llm_num_ctx, "num_predict": 1}})

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        # a connection Ollama closed (it restarted, or the pool kept it too long) is a TransportError: retried
        async for attempt in AsyncRetrying(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8),
                                           retry=retry_if_exception_type((httpx.TransportError,)),
                                           reraise=True):
            with attempt:
                r = await self._http().post(f"{self.settings.ollama_url}{path}", json=payload)
                if r.status_code >= 400:
                    raise LLMUnavailableError(f"Ollama returned {r.status_code}: {r.text[:300]}",
                                              details={"status": r.status_code})
                return r.json()
        raise LLMUnavailableError("unreachable")  # pragma: no cover

    async def chat(self, messages: list[dict[str, str]], *, model: str | None = None,
                   schema: dict[str, Any] | None = None, temperature: float = 0.0,
                   max_tokens: int | None = None) -> str:
        """`max_tokens` caps the reply (Ollama's num_predict): a guard for calls whose reply should be short."""
        if not self.settings.llm_enabled:
            raise LLMUnavailableError("LLM disabled by profile")
        model = model or self.settings.llm_model
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": temperature, "seed": 7, "num_ctx": self.settings.llm_num_ctx},
        }
        if max_tokens:
            payload["options"]["num_predict"] = int(max_tokens)
        if schema is not None:
            payload["format"] = schema
        if model not in self._no_think:
            payload["think"] = False
        key = self._cache_key(payload)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.stats["cache_hits"] += 1
                _record({"model": model, "cached": True})
                return hit
        async with self._sem():
            t0 = time.perf_counter()
            try:
                data = await self._post("/api/chat", payload)
            except LLMUnavailableError as e:
                if "think" in payload and "think" in e.message.lower():
                    self._no_think.add(model)
                    payload.pop("think")
                    data = await self._post("/api/chat", payload)
                else:
                    self.stats["errors"] += 1
                    raise
            except (httpx.HTTPError, OSError) as e:
                self.stats["errors"] += 1
                raise LLMUnavailableError(f"cannot reach Ollama at {self.settings.ollama_url}: {e}") from e
            wall = time.perf_counter() - t0
        content = THINK_RE.sub("", (data.get("message") or {}).get("content", "")).strip()
        self.stats["calls"] += 1
        eval_count = data.get("eval_count") or 0
        eval_ns = data.get("eval_duration") or 0
        self.stats["tokens"] += eval_count
        self.stats["prompt_tokens"] += data.get("prompt_eval_count") or 0
        self.stats["gen_s"] = round(self.stats["gen_s"] + eval_ns / 1e9, 3)
        self.stats["wall_s"] = round(self.stats["wall_s"] + wall, 3)
        if eval_count and eval_ns:
            self.stats["last_tokens_per_s"] = round(eval_count / (eval_ns / 1e9), 1)
        if self.stats["gen_s"]:
            self.stats["tokens_per_s"] = round(self.stats["tokens"] / self.stats["gen_s"], 1)
        _record({"model": model, "cached": False, "tokens": eval_count, "gen_s": eval_ns / 1e9, "wall_s": wall,
                 "prompt_tokens": data.get("prompt_eval_count") or 0, "load_s": (data.get("load_duration") or 0) / 1e9})
        if self.cache is not None and content:
            self.cache.set(key, content, expire=7 * 24 * 3600)
        return content

    async def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any], *,
                        model: str | None = None, max_tokens: int | None = None) -> dict[str, Any]:
        text = await self.chat(messages, model=model, schema=schema, max_tokens=max_tokens)
        try:
            return parse_json(text)
        except (ValueError, json.JSONDecodeError):
            log.warning("invalid JSON from the model (%d chars); asking once more for a compact reply", len(text))
        # A model can run on inside a string, or pad with whitespace, until the context is full and the JSON is cut
        # off. One retry that names the problem and asks for short fields recovers most of these.
        retry = [*messages, {"role": "assistant", "content": text[:300]},
                 {"role": "user", "content": "That reply was cut off or was not valid JSON. Reply again with the "
                                             "complete JSON object only, keeping every text field short."}]
        text = await self.chat(retry, model=model, schema=schema, max_tokens=max_tokens)
        try:
            return parse_json(text)
        except (ValueError, json.JSONDecodeError) as e:
            raise LLMUnavailableError(f"model returned invalid JSON twice: {text[:200]}") from e

    async def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        if not self.settings.llm_enabled:
            return hash_embed(texts)
        prefix = "search_query: " if kind == "query" else "search_document: "
        model = self.settings.embed_model
        use_prefix = "nomic" in model
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), 64):
                batch = [(prefix + t if use_prefix else t)[:6000] for t in texts[start:start + 64]]
                key = self._cache_key({"embed": model, "input": batch})
                cached = self.cache.get(key) if self.cache is not None else None
                if cached is not None:
                    vectors.extend(cached)
                    continue
                data = await self._post("/api/embed", {"model": model, "input": batch, "truncate": True,
                                                       "keep_alive": "30m"})
                emb = data.get("embeddings") or []
                if len(emb) != len(batch):
                    raise LLMUnavailableError("embedding count mismatch")
                if self.cache is not None:
                    self.cache.set(key, emb, expire=7 * 24 * 3600)
                vectors.extend(emb)
        except (LLMUnavailableError, httpx.HTTPError, OSError) as e:
            log.warning("embedding model unavailable (%s); using hashing embeddings", e)
            return hash_embed(texts)
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


class ScriptedLLM:
    """Offline stand-in used by tests and the `offline` profile.

    `handler(messages, schema)` returns a dict (JSON mode) or a string.
    """

    def __init__(self, handler: Callable[[list[dict[str, str]], dict[str, Any] | None], Any] | None = None,
                 is_available: bool = True) -> None:
        self.handler = handler
        self.is_available = is_available
        self.calls: list[dict[str, Any]] = []
        self.stats: dict[str, Any] = {"calls": 0, "cache_hits": 0, "tokens": 0, "last_tokens_per_s": None,
                                       "errors": 0}

    async def available(self) -> bool:
        return self.is_available

    async def chat(self, messages: list[dict[str, str]], *, model: str | None = None,
                   schema: dict[str, Any] | None = None, temperature: float = 0.0,
                   max_tokens: int | None = None) -> str:
        if not self.is_available or self.handler is None:
            raise LLMUnavailableError("scripted LLM unavailable")
        self.calls.append({"messages": messages, "schema": schema, "model": model})
        self.stats["calls"] += 1
        _record({"model": model or "scripted", "cached": False})
        out = self.handler(messages, schema)
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, str) else json.dumps(out)

    async def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any], *,
                        model: str | None = None, max_tokens: int | None = None) -> dict[str, Any]:
        return parse_json(await self.chat(messages, model=model, schema=schema, max_tokens=max_tokens))

    async def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        return hash_embed(texts)

    async def load(self) -> None:
        return None

    async def warm_vision(self) -> None:
        return None


def build_llm(settings: Settings) -> OllamaLLM:
    cache = None
    try:
        import diskcache

        cache = diskcache.Cache(str(settings.cache_dir / "llm"))
    except Exception:  # pragma: no cover - cache is optional
        cache = None
    return OllamaLLM(settings, cache)

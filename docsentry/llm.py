"""Provider-agnostic LLM client for any OpenAI-compatible /chat/completions API.

Design notes
- No SDK dependency: a thin httpx client keeps the request/response visible and lets the
  same code talk to Groq, Google AI Studio, the Hugging Face router, Together, Fireworks...
- JSON output is enforced by prompt + `response_format` (when the provider supports it) and
  then validated with Pydantic by the caller. Malformed JSON is retried once with the
  parser error fed back to the model.
- Retries with exponential backoff on 429/5xx (free tiers rate-limit aggressively).
- A content-addressed disk cache makes eval re-runs free and deterministic.
- `FakeLLM` lets the whole pipeline run offline in tests and in CI.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import httpx

from docsentry.config import Settings
from docsentry.tracing import record_usage

log = logging.getLogger("docsentry.llm")


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def complete_json(
        self, system: str, user: str, *, images: list[bytes] | None = None, task: str = "generic"
    ) -> dict[str, Any]: ...


class RateLimiter:
    """Sliding-window limiter for requests/min and tokens/min, shared by every thread in the process.

    Free tiers enforce per-model RPM and TPM. Waiting *before* a request that would exceed the budget
    is cheaper and more predictable than sending it, getting a 429 and backing off. Token counts are
    estimated before the call and corrected with the provider's reported usage afterwards.
    """

    def __init__(self, rpm: int, tpm: int, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.rpm, self.tpm = rpm, tpm
        self.clock, self.sleep = clock, sleep
        self.events: deque[list[float]] = deque()  # [timestamp, tokens]
        self.lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self.events and now - self.events[0][0] >= 60:
            self.events.popleft()

    def acquire(self, est_tokens: int) -> list[float]:
        if self.tpm:
            est_tokens = min(est_tokens, self.tpm)  # one oversized call must still be allowed through
        while True:
            with self.lock:
                now = self.clock()
                self._prune(now)
                used = sum(t for _, t in self.events)
                rpm_ok = not self.rpm or len(self.events) < self.rpm
                tpm_ok = not self.tpm or used + est_tokens <= self.tpm
                if rpm_ok and tpm_ok:
                    event = [now, float(est_tokens)]
                    self.events.append(event)
                    return event
                wait = 60 - (now - self.events[0][0]) + 0.05 if self.events else 0.5
            log.info("rate limiter: waiting %.1fs (rpm=%s tpm=%s)", wait, self.rpm, self.tpm)
            self.sleep(max(0.05, wait))

    def settle(self, event: list[float], actual_tokens: int) -> None:
        with self.lock:
            event[1] = float(actual_tokens)


_LIMITERS: dict[str, RateLimiter] = {}
_SEMAPHORES: dict[str, threading.BoundedSemaphore] = {}
_REGISTRY_LOCK = threading.Lock()


def _limiter_for(settings: Settings, model: str) -> tuple[RateLimiter, threading.BoundedSemaphore]:
    """One limiter per (endpoint, model), because providers enforce limits per model."""
    key = f"{settings.llm_base_url}|{model}"
    with _REGISTRY_LOCK:
        if key not in _LIMITERS:
            _LIMITERS[key] = RateLimiter(settings.llm_rpm, settings.llm_tpm)
            _SEMAPHORES[key] = threading.BoundedSemaphore(max(1, settings.llm_max_concurrency))
        return _LIMITERS[key], _SEMAPHORES[key]


def estimate_tokens(messages: list[dict[str, Any]], expected_output: int = 700) -> int:
    """~4 chars per token for text; vision providers bill roughly a fixed amount per image."""
    chars, images = 0, 0
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            chars += len(c)
        else:
            for part in c:
                if part.get("type") == "text":
                    chars += len(part["text"])
                else:
                    images += 1
    return chars // 4 + images * 2048 + expected_output


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating <think> blocks, ```json fences and leading prose."""
    text = _THINK.sub("", text).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


class OpenAICompatibleLLM:
    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        if not settings.llm_api_key:
            raise LLMError("LLM_API_KEY is not set. Set it, or use LLM_PROVIDER=fake for offline runs.")
        self.s = settings
        self.client = client or httpx.Client(timeout=settings.llm_timeout_s)
        self.cache_dir = settings.cache_dir / "llm"
        if settings.llm_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---- public API -------------------------------------------------------------------------
    def complete_json(
        self, system: str, user: str, *, images: list[bytes] | None = None, task: str = "generic"
    ) -> dict[str, Any]:
        model = self.s.vlm_model if images else self.s.llm_model
        if not model:
            raise LLMError("Image input requires VLM_MODEL to be set.")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": self._user_content(user, images)}]

        key = self._cache_key(model, messages)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        text = self._chat(model, messages)
        try:
            result = _extract_json(text)
        except (json.JSONDecodeError, ValueError) as exc:
            log.info("Malformed JSON from model on task=%s, retrying with error feedback", task)
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"That was not valid JSON ({exc}). Reply with ONLY the JSON object."},
            ]
            result = _extract_json(self._chat(model, messages))
        self._cache_put(key, result)
        return result

    # ---- internals --------------------------------------------------------------------------
    @staticmethod
    def _user_content(user: str, images: list[bytes] | None) -> Any:
        if not images:
            return user
        parts: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for img in images:
            b64 = base64.b64encode(img).decode()
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        return parts

    def _chat(self, model: str, messages: list[dict[str, Any]]) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        url = self.s.llm_base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.s.llm_api_key}"}
        limiter, slots = _limiter_for(self.s, model)
        est = estimate_tokens(messages)
        delay = 2.0
        for attempt in range(self.s.llm_max_retries + 1):
            event = limiter.acquire(est)
            try:
                with slots:
                    resp = self.client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                if attempt == self.s.llm_max_retries:
                    raise LLMError(f"LLM request failed: {exc}") from exc
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code == 400 and "response_format" in payload and "response_format" in resp.text:
                payload.pop("response_format")  # provider/model doesn't support JSON mode
                continue
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.s.llm_max_retries:
                try:
                    wait = max(float(resp.headers.get("retry-after", 0)), delay)
                except ValueError:
                    wait = delay
                log.warning("LLM %s, retrying in %.1fs", resp.status_code, wait)
                time.sleep(min(wait, 60))
                delay *= 2
                continue
            if resp.status_code == 404:
                raise LLMError(f"LLM HTTP 404 for model {model!r}: the provider may have retired it. "
                               f"Check its models page and set LLM_MODEL / VLM_MODEL. {resp.text[:300]}")
            if resp.status_code >= 400:
                raise LLMError(f"LLM HTTP {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            usage = data.get("usage") or {}
            tin, tout = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
            if tin or tout:
                limiter.settle(event, tin + tout)
            cost = tin / 1e6 * self.s.llm_price_in_per_m + tout / 1e6 * self.s.llm_price_out_per_m
            record_usage(tin, tout, cost)
            return data["choices"][0]["message"]["content"] or ""
        raise LLMError("LLM retries exhausted")

    def _cache_key(self, model: str, messages: list[dict[str, Any]]) -> str:
        raw = json.dumps({"model": model, "messages": messages}, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if not self.s.llm_cache:
            return None
        p: Path = self.cache_dir / f"{key}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def _cache_put(self, key: str, value: dict[str, Any]) -> None:
        if self.s.llm_cache:
            (self.cache_dir / f"{key}.json").write_text(json.dumps(value))


class FakeLLM:
    """Deterministic stand-in. `responder(task, system, user)` returns the JSON dict to emit."""

    def __init__(self, responder: Callable[[str, str, str], dict[str, Any]]):
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self, system: str, user: str, *, images: list[bytes] | None = None, task: str = "generic"
    ) -> dict[str, Any]:
        self.calls.append({"task": task, "system": system, "user": user, "images": len(images or [])})
        record_usage(len(user) // 4, 50, 0.0)
        return self.responder(task, system, user)


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "fake":
        from docsentry.evaluation.oracle import oracle_responder

        return FakeLLM(oracle_responder)
    return OpenAICompatibleLLM(settings)

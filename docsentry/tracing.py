"""Lightweight tracing: every pipeline step becomes a span with latency, token usage and cost.

Spans are always collected in memory and attached to the claim result (so the API and the
eval harness can report per-step cost/latency). If Langfuse keys are configured, spans are
also exported to Langfuse. Langfuse is optional and any export failure is swallowed:
observability must never break the pipeline.
"""

from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

log = logging.getLogger("docsentry.tracing")


@dataclass
class Span:
    name: str
    span_id: str
    started_at: float
    ended_at: float | None = None
    status: str = "ok"
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.time()
        return round((end - self.started_at) * 1000, 1)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["latency_ms"] = self.latency_ms
        return d


@dataclass
class Trace:
    trace_id: str
    name: str
    spans: list[Span] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "total_latency_ms": round(sum(s.latency_ms for s in self.spans if s.name.startswith("node.")), 1),
            "input_tokens": sum(s.input_tokens for s in self.spans),
            "output_tokens": sum(s.output_tokens for s in self.spans),
            "cost_usd": round(sum(s.cost_usd for s in self.spans), 6),
            "spans": [s.to_dict() for s in self.spans],
        }


_current_trace: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("trace", default=None)
_current_span: contextvars.ContextVar[Span | None] = contextvars.ContextVar("span", default=None)


@contextmanager
def start_trace(name: str, trace_id: str | None = None) -> Iterator[Trace]:
    trace = Trace(trace_id=trace_id or uuid.uuid4().hex, name=name)
    token = _current_trace.set(trace)
    try:
        yield trace
    finally:
        _current_trace.reset(token)
        _export_langfuse(trace)


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Span]:
    s = Span(name=name, span_id=uuid.uuid4().hex[:12], started_at=time.time(), attributes=dict(attributes))
    trace = _current_trace.get()
    if trace is not None:
        trace.spans.append(s)
    token = _current_span.set(s)
    try:
        yield s
    except Exception as exc:
        s.status = "error"
        s.attributes["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        s.ended_at = time.time()
        _current_span.reset(token)


def record_usage(input_tokens: int, output_tokens: int, cost_usd: float) -> None:
    """Attach token usage to the innermost open span (called by the LLM client)."""
    s = _current_span.get()
    if s is not None:
        s.input_tokens += input_tokens
        s.output_tokens += output_tokens
        s.cost_usd += cost_usd


def current_trace() -> Trace | None:
    return _current_trace.get()


def _export_langfuse(trace: Trace) -> None:
    from docsentry.config import get_settings

    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return
    try:  # pragma: no cover - needs network + langfuse account
        from langfuse import Langfuse

        lf = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        with lf.start_as_current_span(name=trace.name) as root:
            root.update(metadata={"docsentry_trace_id": trace.trace_id})
            for s in trace.spans:
                child = root.start_span(name=s.name, metadata=json.loads(json.dumps(s.attributes, default=str)))
                child.update(
                    output={"status": s.status, "latency_ms": s.latency_ms},
                    metadata={"input_tokens": s.input_tokens, "output_tokens": s.output_tokens,
                              "cost_usd": s.cost_usd},
                )
                child.end()
        lf.flush()
    except Exception as exc:  # never let tracing break the pipeline
        log.warning("Langfuse export failed: %s", exc)

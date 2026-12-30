"""Wiring: build dependencies from settings and run one claim through the graph."""

from __future__ import annotations

import uuid
from typing import Any

from docsentry.agent.graph import Deps, build_graph
from docsentry.config import Settings
from docsentry.embeddings import build_embedder
from docsentry.llm import LLM, build_llm
from docsentry.store.vectorstore import InMemoryStore, PgVectorStore, VectorStore
from docsentry.tracing import start_trace
from docsentry.verify.external import ExternalVerifier


def build_deps(settings: Settings, *, store: VectorStore | None = None, llm: LLM | None = None,
               live_verification: bool | None = None) -> Deps:
    embedder = build_embedder(settings)
    if store is None:
        store = PgVectorStore(settings.database_url, embedder) if settings.database_url else InMemoryStore(embedder)
    return Deps(settings=settings, llm=llm or build_llm(settings), store=store,
                verifier=ExternalVerifier(settings, live=live_verification))


class ClaimPipeline:
    def __init__(self, deps: Deps):
        self.deps = deps
        self.graph = build_graph(deps)

    def run(self, files: list[str], policy_slug: str, policy_context: dict,
            claim_id: str | None = None) -> dict[str, Any]:
        claim_id = claim_id or str(uuid.uuid4())
        with start_trace("claim", trace_id=claim_id) as trace:
            state = self.graph.invoke({
                "claim_id": claim_id, "policy_slug": policy_slug, "files": files,
                "policy_context": policy_context, "documents": [], "errors": [],
            })
        return {
            "claim_id": claim_id,
            "route": state.get("route"),
            "decision": state.get("decision"),
            "route_reasons": state.get("route_reasons", []),
            "fields": state.get("fields"),
            "facts": state.get("facts"),
            "checks": state.get("checks"),
            "findings": state.get("findings"),
            "reasoned": state.get("reasoned"),
            "retrieved": [{k: v for k, v in r.items() if k != "content"} | {"excerpt": r["content"][:400]}
                          for r in state.get("retrieved", [])],
            "documents": state.get("documents"),
            "errors": state.get("errors", []),
            "trace": trace.summary(),
        }

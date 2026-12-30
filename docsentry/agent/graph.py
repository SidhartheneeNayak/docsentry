"""The claim-adjudication graph (LangGraph).

    START
      -> classify_documents ──(fan-out: one Send per document)──> extract_document  (parallel)
      -> merge_fields
      -> verify                (deterministic rules + PIN / IFSC lookups)
      -> retrieve_clauses      (multi-query hybrid RAG over the policy wording)
      -> reason                (LLM adjudication with clause citations)
            ├── citations invalid & attempts left ──> reason   (self-correction loop)
            └── otherwise ──> route
      -> route                 (agreement gate: automate only if code and model agree)
      -> END

Every node runs inside a tracing span, so each claim result carries per-step latency,
token usage and cost.
"""

from __future__ import annotations

import json
import logging
import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from docsentry.agent.prompts import REASON_SYSTEM, REASON_USER
from docsentry.config import Settings
from docsentry.extraction.classify import classify
from docsentry.extraction.extract import extract_with_llm
from docsentry.extraction.schemas import (
    ClaimFields,
    PolicyContext,
    ReasonedDecision,
    RuleFinding,
    VerificationCheck,
)
from docsentry.ingest.pdf import load_document, page_images
from docsentry.llm import LLM, LLMError
from docsentry.store.vectorstore import VectorStore
from docsentry.tracing import span
from docsentry.verify.external import ExternalVerifier
from docsentry.verify.rules import evaluate_rules, retrieval_queries

log = logging.getLogger("docsentry.graph")
MAX_REASON_ATTEMPTS = 2


class ClaimState(TypedDict, total=False):
    claim_id: str
    policy_slug: str
    files: list[str]
    policy_context: dict
    documents: Annotated[list[dict], operator.add]  # reducer: parallel extract results are appended
    fields: dict
    checks: list[dict]
    findings: list[dict]
    facts: dict
    retrieved: list[dict]
    reasoned: dict | None
    reason_attempts: int
    reason_feedback: str
    route: str
    decision: str
    route_reasons: list[str]
    errors: Annotated[list[str], operator.add]


@dataclass
class Deps:
    settings: Settings
    llm: LLM
    store: VectorStore
    verifier: ExternalVerifier


def _norm_id(s: str) -> str:
    return " ".join(s.strip().strip("[]").lower().split())


def build_graph(deps: Deps):
    s = deps.settings

    # ---------------------------------------------------------------------------------------
    def classify_documents(state: ClaimState) -> dict:
        # classification happens per document inside extract_document; this node just validates input
        with span("node.classify_documents", n_files=len(state["files"])):
            return {"documents": [], "errors": []}

    def fan_out(state: ClaimState) -> list[Send]:
        return [Send("extract_document", {"path": p}) for p in state["files"]]

    def extract_document(payload: dict) -> dict:
        path = payload["path"]
        with span("node.extract_document", path=path.split("/")[-1]) as sp:
            doc = load_document(path)
            try:
                if doc.is_scanned:
                    doc_type, conf, method = "scanned", 1.0, "no_text_layer"
                    fields = extract_with_llm(deps.llm, "unknown (scanned)", images=page_images(path))
                else:
                    doc_type, conf, method = classify(doc.text, s, deps.llm)
                    fields = extract_with_llm(deps.llm, doc_type, text=doc.text)
            except (LLMError, ValueError) as exc:
                return {"documents": [{"path": path, "error": str(exc)}], "errors": [f"extract {path}: {exc}"]}
            sp.attributes.update(doc_type=doc_type, method=method, scanned=doc.is_scanned)
            return {"documents": [{"path": path, "doc_type": doc_type, "classifier_confidence": conf,
                                   "classifier_method": method, "scanned": doc.is_scanned,
                                   "fields": fields.model_dump(mode="json")}]}

    def merge_fields(state: ClaimState) -> dict:
        with span("node.merge_fields"):
            # claim form first: it is the claimant's own declaration; bills fill gaps
            order = {"claim_form": 0, "scanned": 1, "discharge_summary": 2, "hospital_bill": 3}
            docs = sorted([d for d in state["documents"] if "fields" in d],
                          key=lambda d: order.get(d["doc_type"], 9))
            merged = ClaimFields()
            for d in docs:
                merged = merged.merge(ClaimFields(**d["fields"]))
            return {"fields": merged.model_dump(mode="json")}

    def verify(state: ClaimState) -> dict:
        with span("node.verify"):
            f = ClaimFields(**state["fields"])
            p = PolicyContext(**state["policy_context"])
            findings, checks, facts = evaluate_rules(f, p)
            checks += [deps.verifier.check_pincode(f.hospital_pincode), deps.verifier.check_ifsc(f.bank_ifsc)]
            return {"findings": [x.model_dump() for x in findings], "checks": [c.model_dump() for c in checks],
                    "facts": facts}

    def retrieve_clauses(state: ClaimState) -> dict:
        with span("node.retrieve_clauses") as sp:
            f = ClaimFields(**state["fields"])
            findings = [RuleFinding(**x) for x in state["findings"]]
            queries = retrieval_queries(f, findings)
            seen: dict[str, dict] = {}
            per_query = max(3, s.retrieval_top_k // 2)
            for q in queries:
                for r in deps.store.search(state["policy_slug"], q, k=per_query, mode=s.retrieval_mode,
                                           strategy=s.chunking_strategy):
                    if r.chunk_id not in seen or r.score > seen[r.chunk_id]["score"]:
                        seen[r.chunk_id] = {"chunk_id": r.chunk_id, "citation_id": r.citation_id,
                                            "content": r.content, "pages": f"{r.page_start}-{r.page_end}",
                                            "score": round(r.score, 4), "query": q}
            # keep a bounded, diverse context: best chunk per citation id, capped
            by_cite: dict[str, dict] = {}
            for r in sorted(seen.values(), key=lambda x: -x["score"]):
                by_cite.setdefault(r["citation_id"], r)
            retrieved = list(by_cite.values())[: s.retrieval_top_k]
            # Rule-anchored retrieval: when code already knows which clause a finding depends on,
            # fetch it by id so the model can verify it, instead of hoping similarity search finds it.
            have = {r["citation_id"] for r in retrieved}
            anchored = 0
            for f_ in findings:
                if f_.clause_hint in have:
                    continue
                parts = deps.store.get_by_citation(state["policy_slug"], f_.clause_hint, strategy=s.chunking_strategy)
                if parts:
                    content = "\n".join(p.content for p in parts)
                    retrieved.append({"chunk_id": parts[0].chunk_id, "citation_id": parts[0].citation_id,
                                      "content": content, "pages": f"{parts[0].page_start}-{parts[-1].page_end}",
                                      "score": 1.0, "query": f"anchored:{f_.rule}"})
                    have.add(f_.clause_hint)
                    anchored += 1
            sp.attributes.update(n_queries=len(queries), n_retrieved=len(retrieved), n_anchored=anchored)
            return {"retrieved": retrieved, "reason_attempts": 0, "reason_feedback": ""}

    def reason(state: ClaimState) -> dict:
        attempt = state.get("reason_attempts", 0) + 1
        with span("node.reason", attempt=attempt) as sp:
            clauses = "\n\n".join(f"[{r['citation_id']}] (pages {r['pages']})\n{r['content'][:1800]}"
                                  for r in state["retrieved"])
            user = REASON_USER.format(
                facts=json.dumps({**state["fields"], **state["facts"]}, indent=1, default=str),
                policy=json.dumps(state["policy_context"], default=str),
                rules=json.dumps(state["findings"], indent=1) if state["findings"] else "none fired",
                clauses=clauses or "(none retrieved)",
            )
            if state.get("reason_feedback"):
                user += f"\n\nCORRECTION NEEDED: {state['reason_feedback']}"
            try:
                raw = deps.llm.complete_json(REASON_SYSTEM, user, task="reason")
                decision = ReasonedDecision(**raw)
            except (LLMError, ValueError) as exc:
                return {"reasoned": None, "reason_attempts": attempt, "errors": [f"reason: {exc}"]}

            valid = {_norm_id(r["citation_id"]) for r in state["retrieved"]}
            bad = [c for c in decision.cited_clause_ids if _norm_id(c) not in valid]
            feedback = ""
            if bad:
                feedback = f"You cited {bad}, which are not among the retrieved clause ids. Cite only ids shown."
            elif decision.decision == "reject" and not decision.cited_clause_ids:
                feedback = "A reject must cite at least one retrieved clause id."
            sp.attributes.update(decision=decision.decision, confidence=decision.confidence, invalid_citations=bad)
            return {"reasoned": decision.model_dump(), "reason_attempts": attempt, "reason_feedback": feedback}

    def after_reason(state: ClaimState) -> str:
        if state.get("reason_feedback") and state.get("reason_attempts", 0) < MAX_REASON_ATTEMPTS:
            return "reason"
        return "route"

    def route(state: ClaimState) -> dict:
        with span("node.route") as sp:
            result = decide_route(state, s.auto_decision_min_confidence)
            sp.attributes.update(route=result["route"], reasons=result["route_reasons"])
            return result

    g = StateGraph(ClaimState)
    g.add_node("classify_documents", classify_documents)
    g.add_node("extract_document", extract_document)
    g.add_node("merge_fields", merge_fields)
    g.add_node("verify", verify)
    g.add_node("retrieve_clauses", retrieve_clauses)
    g.add_node("reason", reason)
    g.add_node("route", route)
    g.add_edge(START, "classify_documents")
    g.add_conditional_edges("classify_documents", fan_out, ["extract_document"])
    g.add_edge("extract_document", "merge_fields")
    g.add_edge("merge_fields", "verify")
    g.add_edge("verify", "retrieve_clauses")
    g.add_edge("retrieve_clauses", "reason")
    g.add_conditional_edges("reason", after_reason, {"reason": "reason", "route": "route"})
    g.add_edge("route", END)
    return g.compile()


def decide_route(state: dict[str, Any], min_conf: float) -> dict:
    """Agreement gate. Pure function so it can be unit-tested exhaustively."""
    reasons: list[str] = []
    checks = [VerificationCheck(**c) for c in state.get("checks", [])]
    findings = [RuleFinding(**f) for f in state.get("findings", [])]
    reasoned = state.get("reasoned")

    for c in checks:
        if c.passed is False and c.severity == "review":
            reasons.append(f"check failed: {c.name} ({c.detail})")
        elif c.passed is None:
            reasons.append(f"could not verify: {c.name} ({c.detail})")
    reasons += [f"rule requires review: {f.rule}" for f in findings if f.effect == "review"]
    if state.get("errors"):
        reasons.append("pipeline errors: " + "; ".join(state["errors"])[:300])
    if reasoned is None:
        reasons.append("no valid model decision")
    elif state.get("reason_feedback"):
        reasons.append(f"model output failed validation: {state['reason_feedback']}")

    if not reasons and reasoned is not None:
        model_dec, conf = reasoned["decision"], reasoned["confidence"]
        cited = {_norm_id(c) for c in reasoned.get("cited_clause_ids", [])}
        rule_rejects = {_norm_id(f.clause_hint) for f in findings if f.effect == "reject"}
        if model_dec == "needs_review":
            reasons.append("model requested review")
        elif conf < min_conf:
            reasons.append(f"model confidence {conf:.2f} < {min_conf}")
        elif rule_rejects:
            if model_dec == "reject" and cited & rule_rejects:
                return {"route": "auto_reject", "decision": "reject", "route_reasons": ["rules and model agree"]}
            reasons.append(f"disagreement: rules point to {sorted(rule_rejects)}, model said {model_dec} "
                           f"citing {sorted(cited)}")
        elif model_dec == "approve":
            return {"route": "auto_approve", "decision": "approve", "route_reasons": ["no exclusion found by rules or model"]}
        else:
            reasons.append("model found an exclusion the rules did not model")
    return {"route": "human_review", "decision": "needs_review", "route_reasons": reasons}

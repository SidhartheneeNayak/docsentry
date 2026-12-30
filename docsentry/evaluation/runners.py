"""Evaluation runners. Each writes a JSON report (machine-readable, for regression gates) and a
Markdown report (for humans and the README) into eval/reports/.

  retrieval   chunking strategy x search mode ablation on 30 policy questions  (no LLM needed)
  extraction  regex baseline vs the LLM/VLM extractor, per field and per layout
  e2e         full graph on 40 labelled claims: decision accuracy, automation rate, safety of
              automated decisions, citation accuracy, cost and latency
  compare     diff two reports and fail if a metric regressed beyond a tolerance
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from docsentry.config import Settings
from docsentry.embeddings import build_embedder
from docsentry.evaluation.metrics import field_match, norm, summary_stats
from docsentry.evaluation.synth import DOC_FIELDS

POLICY_PATH = "data/policies/icici_group_health_floater.pdf"
POLICY_SLUG = "icici-ghf"


def _load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _config(settings: Settings) -> dict:
    from docsentry.agent.prompts import PROMPT_VERSION

    return {"llm_provider": settings.llm_provider, "llm_model": settings.llm_model,
            "extract_model": settings.model_for("extract"), "reason_model": settings.model_for("reason"),
            "vlm_model": settings.vlm_model,
            "embeddings": f"{settings.embeddings_provider}:{settings.embeddings_model}",
            "chunking": settings.chunking_strategy, "retrieval_mode": settings.retrieval_mode,
            "top_k": settings.retrieval_top_k,
            "min_conf": settings.auto_decision_min_confidence, "prompt_version": PROMPT_VERSION}


def _write(report: dict, md: str, out_dir: str | Path, name: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (out / f"{name}_{stamp}.json").write_text(json.dumps(report, indent=1, default=str))
    (out / f"{name}_latest.json").write_text(json.dumps(report, indent=1, default=str))
    (out / f"{name}_latest.md").write_text(md)
    return out / f"{name}_latest.md"


# =================================================================================================
# Retrieval
# =================================================================================================
def run_retrieval(settings: Settings, out_dir: str, queries_path: str = "data/eval/retrieval_queries.jsonl",
                  k: int = 5, store_kind: str = "memory") -> Path:
    from docsentry.store.vectorstore import InMemoryStore, PgVectorStore, ingest_policy

    embedder = build_embedder(settings)
    if store_kind == "pg":
        store = PgVectorStore(settings.database_url, embedder)
    else:
        store = InMemoryStore(embedder)
    strategies = ["naive", "naive_clean", "structure"]
    for st in strategies:
        ingest_policy(store, embedder, POLICY_PATH, POLICY_SLUG, st, title="ICICI Group Health Floater")
    queries = _load_jsonl(queries_path)

    results: dict[str, Any] = {}
    per_query: dict[str, dict] = defaultdict(dict)
    for st in strategies:
        for mode in ["keyword", "dense", "hybrid"]:
            hits, rr, prec = 0, 0.0, 0.0
            for q in queries:
                res = store.search(POLICY_SLUG, q["query"], k=k, mode=mode, strategy=st)
                rel = [any(norm(g) in norm(r.content) for g in q["gold_phrases"]) for r in res]
                first = next((i for i, x in enumerate(rel) if x), None)
                hits += first is not None
                rr += 1 / (first + 1) if first is not None else 0
                prec += sum(rel) / k
                per_query[q["qid"]][f"{st}/{mode}"] = first + 1 if first is not None else None
            n = len(queries)
            results[f"{st}/{mode}"] = {"strategy": st, "mode": mode, f"recall@{k}": round(hits / n, 3),
                                        "mrr": round(rr / n, 3), f"precision@{k}": round(prec / n, 3)}

    report = {"kind": "retrieval", "config": _config(settings) | {"embedder": embedder.name, "k": k},
              "n_queries": len(queries), "results": results, "per_query_rank": per_query}
    rows = "\n".join(f"| {r['strategy']} | {r['mode']} | {r[f'recall@{k}']:.2f} | {r['mrr']:.2f} | "
                     f"{r[f'precision@{k}']:.2f} |" for r in results.values())
    md = (f"# Retrieval eval\n\nEmbedder: `{embedder.name}` · {len(queries)} questions · k={k}\n\n"
          f"| chunking | search | recall@{k} | MRR | precision@{k} |\n|---|---|---|---|---|\n{rows}\n\n"
          "A retrieved chunk is relevant if it contains the gold clause's signature phrase.\n")
    return _write(report, md, out_dir, "retrieval")


# =================================================================================================
# Extraction
# =================================================================================================
def _expected_fields(gt: dict) -> dict:
    present = set()
    for doc_type in gt["documents"].values():
        present |= set(DOC_FIELDS[doc_type])
    return {k: v for k, v in gt["fields"].items() if k in present and v is not None}


def _layout_tag(gt: dict) -> str:
    lay = gt["layout"]
    return "scanned" if lay["scanned_claim_form"] else f"form_{lay['claim_form']}"


def score_fields(pred: dict, gt: dict) -> dict[str, bool]:
    return {k: field_match(k, (pred or {}).get(k), v) for k, v in _expected_fields(gt).items()}


def run_extraction_regex(gt_rows: list[dict]) -> dict[str, dict]:
    from docsentry.extraction.extract import extract_with_regex
    from docsentry.ingest.pdf import load_document

    out = {}
    for gt in gt_rows:
        cdir = Path("data/eval/claims") / gt["claim_id"]
        text = "\n".join(load_document(cdir / f).text for f in sorted(gt["documents"]))
        out[gt["claim_id"]] = extract_with_regex(text).model_dump(mode="json")
    return out


def extraction_table(preds: dict[str, dict], gt_rows: list[dict]) -> dict:
    by_field, by_layout = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for gt in gt_rows:
        for f, ok in score_fields(preds.get(gt["claim_id"], {}), gt).items():
            by_field[f][0] += ok
            by_field[f][1] += 1
            by_layout[_layout_tag(gt)][0] += ok
            by_layout[_layout_tag(gt)][1] += 1
    tot = [sum(v[0] for v in by_field.values()), sum(v[1] for v in by_field.values())]
    return {"overall": round(tot[0] / max(1, tot[1]), 3),
            "by_field": {k: round(a / b, 3) for k, (a, b) in sorted(by_field.items())},
            "by_layout": {k: round(a / b, 3) for k, (a, b) in sorted(by_layout.items())}}


# =================================================================================================
# End-to-end
# =================================================================================================
def run_e2e(settings: Settings, out_dir: str, limit: int | None = None, ids: list[str] | None = None,
            live_verification: bool = False) -> Path:
    from docsentry.pipeline import ClaimPipeline, build_deps
    from docsentry.store.vectorstore import ingest_policy

    gt_rows = _load_jsonl("data/eval/ground_truth.jsonl")
    if ids:
        gt_rows = [g for g in gt_rows if g["claim_id"] in ids]
    if limit:
        gt_rows = gt_rows[:limit]

    deps = build_deps(settings, live_verification=live_verification)
    ingest_policy(deps.store, deps.store.embedder, POLICY_PATH, POLICY_SLUG, settings.chunking_strategy,
                  title="ICICI Group Health Floater")
    pipe = ClaimPipeline(deps)

    rows, preds = [], {}
    t0 = time.time()
    for gt in gt_rows:
        cdir = Path("data/eval/claims") / gt["claim_id"]
        files = [str(cdir / f) for f in sorted(gt["documents"])]
        try:
            r = pipe.run(files, POLICY_SLUG, gt["policy_context"], claim_id=None)
        except Exception as exc:  # keep going; count as failure
            r = {"route": "error", "decision": "error", "fields": {}, "reasoned": None, "trace": {},
                 "errors": [str(exc)], "route_reasons": [str(exc)], "retrieved": []}
        preds[gt["claim_id"]] = r.get("fields") or {}
        cited = (r.get("reasoned") or {}).get("cited_clause_ids", [])
        retrieved_ids = [x["citation_id"] for x in r.get("retrieved", [])]
        rows.append({
            "claim_id": gt["claim_id"], "note": gt["note"], "layout": _layout_tag(gt),
            "expected": gt["expected_decision"], "got": r["decision"], "route": r["route"],
            "correct": r["decision"] == gt["expected_decision"],
            "gold_clauses": gt["gold_clauses"], "cited": cited,
            "gold_retrieved": all(g in retrieved_ids for g in gt["gold_clauses"]) if gt["gold_clauses"] else None,
            "citation_ok": (any(g in cited for g in gt["gold_clauses"]) if gt["expected_decision"] == "reject"
                            else None),
            "latency_ms": (r.get("trace") or {}).get("total_latency_ms"),
            "cost_usd": (r.get("trace") or {}).get("cost_usd"),
            "tokens": ((r.get("trace") or {}).get("input_tokens", 0) or 0)
                      + ((r.get("trace") or {}).get("output_tokens", 0) or 0),
            "route_reasons": r.get("route_reasons", [])[:3],
            "errors": r.get("errors", []),
        })

    n = len(rows)
    auto = [x for x in rows if x["route"] in ("auto_approve", "auto_reject")]
    labels = ["approve", "reject", "needs_review"]
    confusion = {e: {g: sum(1 for x in rows if x["expected"] == e and x["got"] == g) for g in labels + ["error"]}
                 for e in labels}
    rejects = [x for x in rows if x["expected"] == "reject"]
    gold_ret = [x for x in rows if x["gold_retrieved"] is not None]
    exp_auto = [x for x in rows if x["expected"] != "needs_review"]
    def ratio(num: float, den: int) -> float | None:
        """None (shown as n/a) when there is nothing to measure, so an empty category never reads as 0%."""
        return round(num / den, 3) if den else None

    needs_review = [x for x in rows if x["expected"] == "needs_review"]
    metrics = {
        "n_claims": n,
        "decision_accuracy": ratio(sum(x["correct"] for x in rows), n),
        "automation_rate": ratio(len(auto), n),
        "automated_decision_precision": ratio(sum(x["correct"] for x in auto), len(auto)),
        "unsafe_automations": sum(1 for x in auto if not x["correct"]),
        "missed_automation": ratio(sum(1 for x in exp_auto if x["route"] == "human_review"), len(exp_auto)),
        "review_recall": ratio(sum(1 for x in needs_review if x["got"] == "needs_review"), len(needs_review)),
        "citation_accuracy_on_rejects": ratio(sum(bool(x["citation_ok"]) for x in rejects), len(rejects)),
        "gold_clause_retrieved": ratio(sum(bool(x["gold_retrieved"]) for x in gold_ret), len(gold_ret)),
        "failed_by_rate_limit_or_api": sum(1 for x in rows if any("LLM" in e for e in x["errors"])),
        "latency_ms": summary_stats([x["latency_ms"] for x in rows if x["latency_ms"]]),
        "cost_usd_per_claim": summary_stats([x["cost_usd"] for x in rows if x["cost_usd"] is not None]),
        "tokens_per_claim": summary_stats([x["tokens"] for x in rows]),
        "wall_clock_s": round(time.time() - t0, 1),
    }
    llm_extraction = extraction_table(preds, gt_rows)
    regex_extraction = extraction_table(run_extraction_regex(gt_rows), gt_rows)
    by_layout_acc = {k: round(sum(x["correct"] for x in rows if x["layout"] == k) /
                              max(1, sum(1 for x in rows if x["layout"] == k)), 3)
                     for k in sorted({x["layout"] for x in rows})}
    report = {"kind": "e2e", "config": _config(settings), "metrics": metrics, "confusion": confusion,
              "decision_accuracy_by_layout": by_layout_acc,
              "extraction": {"pipeline": llm_extraction, "regex_baseline": regex_extraction}, "rows": rows}

    warn = ""
    if settings.llm_provider == "fake":
        warn = ("> **Offline smoke run (`LLM_PROVIDER=fake`).** The fake model is a label parser + rule mirror "
                "and cannot read scanned pages. These numbers test the plumbing; they are not model results.\n\n")
    m = metrics

    def pct(v):
        return "n/a" if v is None else f"{v:.1%}"

    fields = sorted(set(llm_extraction["by_field"]) | set(regex_extraction["by_field"]))
    field_rows = "\n".join(f"| {f} | {regex_extraction['by_field'].get(f, 0):.2f} | {llm_extraction['by_field'].get(f, 0):.2f} |"
                           for f in fields)
    layout_rows = "\n".join(f"| {k} | {regex_extraction['by_layout'].get(k, 0):.2f} | "
                            f"{llm_extraction['by_layout'].get(k, 0):.2f} | {by_layout_acc.get(k, 0):.2f} |"
                            for k in sorted(by_layout_acc))
    conf_rows = "\n".join(f"| **{e}** | " + " | ".join(str(confusion[e][g]) for g in labels + ["error"]) + " |"
                          for e in labels)
    wrong = "\n".join(f"| {x['claim_id']} | {x['note'] or '-'} | {x['expected']} | {x['got']} | "
                      f"{'; '.join(x['route_reasons'])[:140]} |" for x in rows if not x["correct"]) or "| - | - | - | - | - |"
    md = f"""# End-to-end eval

{warn}Config: `{json.dumps(_config(settings))}`

| metric | value |
|---|---|
| claims | {m['n_claims']} |
| decision accuracy | {pct(m['decision_accuracy'])} |
| automation rate (no human needed) | {pct(m['automation_rate'])} |
| precision of automated decisions | {pct(m['automated_decision_precision'])} |
| unsafe automations (auto-decided wrongly) | {m['unsafe_automations']} |
| claims hit by LLM/API errors (rate limits, retired models) | {m['failed_by_rate_limit_or_api']} |
| claims that needed review and got it | {pct(m['review_recall'])} |
| correct clause cited on rejects | {pct(m['citation_accuracy_on_rejects'])} |
| gold clause present in retrieved context | {pct(m['gold_clause_retrieved'])} |
| latency per claim p50 / p95 | {m['latency_ms']['p50']/1000:.1f}s / {m['latency_ms']['p95']/1000:.1f}s |
| cost per claim (mean) | ${m['cost_usd_per_claim']['mean']:.5f} |
| tokens per claim (mean) | {m['tokens_per_claim']['mean']:.0f} |

## Confusion (rows = expected, cols = got)

| | approve | reject | needs_review | error |
|---|---|---|---|---|
{conf_rows}

## Extraction: regex baseline vs pipeline (field accuracy)

Overall: regex **{regex_extraction['overall']:.1%}** vs pipeline **{llm_extraction['overall']:.1%}**

| layout | regex fields | pipeline fields | decision accuracy |
|---|---|---|---|
{layout_rows}

| field | regex | pipeline |
|---|---|---|
{field_rows}

## Misses

| claim | scenario | expected | got | router reasons |
|---|---|---|---|---|
{wrong}
"""
    return _write(report, md, out_dir, "e2e")


# =================================================================================================
# Regression gate
# =================================================================================================
HIGHER_IS_BETTER = ["decision_accuracy", "automated_decision_precision", "automation_rate", "review_recall",
                    "citation_accuracy_on_rejects", "gold_clause_retrieved"]


def compare(baseline_path: str, candidate_path: str, tolerance: float = 0.02) -> tuple[bool, str]:
    b = json.loads(Path(baseline_path).read_text())["metrics"]
    c = json.loads(Path(candidate_path).read_text())["metrics"]
    lines, ok = ["| metric | baseline | candidate | delta |", "|---|---|---|---|"], True
    for k in HIGHER_IS_BETTER:
        if b.get(k) is None or c.get(k) is None:
            lines.append(f"| {k} | {b.get(k)} | {c.get(k)} | n/a |")
            continue
        d = c[k] - b[k]
        flag = " ❌" if d < -tolerance else ""
        ok &= d >= -tolerance
        lines.append(f"| {k} | {b[k]:.3f} | {c[k]:.3f} | {d:+.3f}{flag} |")
    if c["unsafe_automations"] > b["unsafe_automations"]:
        ok = False
        lines.append(f"| unsafe_automations | {b['unsafe_automations']} | {c['unsafe_automations']} | worse ❌ |")
    bc, cc = b["cost_usd_per_claim"]["mean"], c["cost_usd_per_claim"]["mean"]
    lines.append(f"| cost_usd_per_claim | {bc:.5f} | {cc:.5f} | {cc - bc:+.5f} |")
    return ok, "\n".join(lines)


def counts(rows: list[dict]) -> Counter:
    return Counter(r["route"] for r in rows)

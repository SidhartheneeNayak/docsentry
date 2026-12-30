# Interview guide: what you should be able to explain

Interviewers will pick one decision and go deep on it. For each question: open the file, read the code, run the
command, and say the answer out loud without notes. If you can't, that's the part to study next.

## System design

1. **Walk me through what happens when a claim is uploaded.**
   API → `claims` row → worker `SKIP LOCKED` → graph → JSONB result → review UI.
   (`api/app.py`, `store/queue.py`, `worker.py`, `agent/graph.py`)
2. **Why is processing async?** LLM latency and rate limits; HTTP timeouts; retries; independent scaling.
3. **Why a Postgres queue and not Redis/SQS?** One system; transactional with the data; `SKIP LOCKED` semantics;
   when you'd switch. Know what happens if a worker crashes mid-claim (lease timeout, `attempts`).
4. **50 documents arrive at once. What breaks first?** The provider's rate limit, not the database. Know the levers
   (`docs/ARCHITECTURE.md` → Scaling).
5. **Why pgvector over Pinecone?** Relational + vector + full-text + queue in one place; joins and filters; HNSW;
   the scale at which a dedicated vector DB starts to pay off.

## RAG

6. **Why did naive chunking fail on this policy?** Repeated letterhead; mid-clause cuts; exception separated from rule.
   Show `docsentry chunks ... --strategy naive` next to `structure`.
7. **How does your segmenter tell "I." the 9th exclusion apart from "I." a roman sub-item?** Sequence-aware list
   detection (`ingest/chunking.py::_segment`).
8. **What is RRF and why use it instead of averaging scores?** Rank-based, so no score calibration is needed; the
   constant 60; what each retriever catches that the other misses.
9. **What is rule-anchored retrieval?** Why fetch a clause by id when code already knows it's relevant; what similarity
   search is still for.
10. **How do you measure retrieval?** recall@k / MRR / precision@k; why precision@5 has a ceiling of about 0.2 here
    (one relevant clause per question); how relevance is judged fairly across chunkings (signature phrases).

## Agents and LLMs

11. **Why LangGraph instead of a chain?** Parallel fan-out with `Send` + reducer; the conditional self-correction loop;
    typed state; each node testable on its own.
12. **Why does code compute dates instead of the LLM?** LLMs are unreliable at date arithmetic; determinism; testability.
13. **Explain the agreement gate.** Why "precision of automated decisions" matters more than accuracy here; what
    `unsafe_automations` counts; how the confidence threshold trades automation against safety. Have your own numbers ready.
14. **What happens when the model cites a clause it wasn't shown?** Validation → feedback → one retry → human.
15. **How do you get reliable JSON from the model?** JSON mode, fence-tolerant parsing, a repair round-trip,
    Pydantic, dropping bad fields individually (`llm.py`, `extraction/extract.py`).
16. **Scanned documents?** No text layer detected → render → JPEG (why JPEG) → VLM. What happens with no VLM available.

## Evaluation and LLMOps

17. **How was the eval set built, and what are its limits?** Synthetic, why (health data), what varies (layouts, dates,
    scans), what it can't capture.
18. **Regex baseline vs LLM extraction: where does each fail?** By layout (`eval/reports/e2e_latest.md`).
19. **How do you stop a prompt change from silently making things worse?** Versioned prompts, report configs,
    `eval compare`, the CI gate.
20. **How do you know what a claim cost?** Spans → tokens × price; `/stats`; Langfuse. If cost tripled, where do you look first?

## Things to do yourself (so the answers are real)

- [ ] Run `make eval-retrieval` and explain the best and worst cell in the table.
- [ ] Run `make eval-e2e`, open every miss in the UI, and categorise it (extraction / retrieval / reasoning / routing).
- [ ] Change one thing (chunking, model, threshold, a prompt) and use `eval compare` to show the effect.
- [ ] Break something on purpose (wrong API key, unplug the VLM, invalid PIN) and watch where the claim ends up.
- [ ] Add one new rule end to end (e.g. Excl09 hazardous sports): rule → test → scenario in `synth.py` → eval.

## Resume bullets (fill in the blanks from your own reports only)

- Built a LangGraph-orchestrated, multi-step claim adjudication pipeline (classify → extract → verify → hybrid RAG →
  reason → route) over pgvector, with human-in-the-loop review and an audit trail.
- Designed clause-aware chunking for insurance policy wordings, improving clause recall@5 from __ to __ over fixed-size
  chunking on a 30-question retrieval benchmark (hybrid dense + full-text search with RRF).
- Implemented an agreement gate between deterministic rules and LLM reasoning that automated __% of claims at __%
  precision with __ unsafe automations on a 40-claim labelled set, including scanned documents via a vision model.
- Built an evaluation harness (retrieval ablation, field-level extraction vs regex baseline at __ → __, decision metrics,
  cost/latency) with a CI regression gate; tracked per-node tokens and cost with Langfuse.

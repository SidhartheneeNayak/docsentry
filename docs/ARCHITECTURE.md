# Architecture and design decisions

## Request lifecycle

1. `POST /claims` stores the files, inserts a `claims` row with `status='queued'`, and returns `202` immediately.
   Document processing takes seconds to minutes (LLM calls, rate limits), so it never runs inside the HTTP request.
2. A worker claims the job with `UPDATE … WHERE claim_id = (SELECT … FOR UPDATE SKIP LOCKED LIMIT 1)`. With N workers,
   each claim goes to exactly one of them. A worker that dies mid-job releases the claim after a 10-minute lease.
   A failing claim is retried up to 3 times and then marked `failed` with the traceback.
3. The worker runs the LangGraph graph (below) inside a trace and writes the full result (decision, citations,
   fields, checks, per-node spans) to `claims.result` as JSONB.
4. Claims routed to `human_review` show up in the UI. Reviewer decisions go to `reviews`, which is the audit trail
   and, over time, labelled data for the next eval set.

## The graph

| Node | Input → output | Notes |
|---|---|---|
| `classify_documents` | files | fan-out with `Send`: one `extract_document` per file, in parallel |
| `extract_document` | file → typed `ClaimFields` | text layer → classify (keywords, then LLM on low margin) → LLM extraction. No text layer → render pages → VLM |
| `merge_fields` | per-doc fields → one record | claim form wins on conflicts (claimant's declaration); bills fill gaps; line items unioned |
| `verify` | fields + policy context → findings, checks, facts | deterministic: waiting periods, exclusions, filing delay, bill totals, date order; PIN + IFSC lookups |
| `retrieve_clauses` | fields + findings → clauses | one query about the medical event + one per fired rule, hybrid search, dedupe per clause; then **rule-anchored** fetch of any flagged clause the search missed |
| `reason` | everything → decision + citations | citations must be retrieved ids. Otherwise it loops back once with the error as feedback |
| `route` | everything → route | the agreement gate (`decide_route`, a pure function with its own tests) |

### Why an agreement gate instead of "the LLM decides"

Each signal fails differently. Rules are exact but only cover what was encoded. The model reads
clauses well but can be confidently wrong. Automating only when they agree on both the outcome and the clause turns
two imperfect signals into a high-precision automatic path, and sends disagreements to a human. The eval reports
**precision of automated decisions** and **unsafe automations**, not just accuracy, because those are the numbers a
claims operation actually cares about. The confidence threshold (`AUTO_DECISION_MIN_CONFIDENCE`) is the knob that
trades automation rate against safety.

### Why rule-anchored retrieval *and* similarity search

When code has already decided a clause is relevant (say `Excl02` for a cataract at month 6), fetching it by id is
strictly better than hoping cosine similarity ranks it in the top k. Similarity search is still needed for what code
doesn't model: the model may spot an exclusion that no rule covers. In that case the gate sends the claim to a human
rather than auto-rejecting.

## Chunking

| Strategy | What | Why it fails or works |
|---|---|---|
| `naive` | 1000-char windows, 150 overlap, raw text | ~15% of every chunk is the repeated letterhead, and clauses get cut mid-sentence |
| `naive_clean` | same windows, letterhead removed | isolates the effect of cleaning |
| `structure` | one chunk per definition / exclusion / add-on / condition, with breadcrumb + `Excl` code | an exception stays in the same chunk as its rule, and every chunk has a citable id |

The segmenter is **sequence-aware**. A line starting `I.` is accepted as a new lettered exclusion only if `I` is the
next expected letter. Otherwise it's a roman sub-item and stays inside its parent. This one rule handles the nested
lists in the policy (e.g. definition 22 "Illness" contains its own `1.`–`5.` list).

## Retrieval

Hybrid = pgvector cosine (`<=>`, HNSW index) + Postgres full-text (`ts_rank_cd`, GIN index), fused with
**Reciprocal Rank Fusion** (`Σ 1/(60 + rank)`). RRF works on ranks, so the two incomparable score scales never need
calibrating. Keyword search catches exact tokens like "Excl02", "IFSC" or "cataract". Dense search catches paraphrases
like "eye lens surgery". Measured in `make eval-retrieval`.

Embeddings: `BAAI/bge-small-en-v1.5` (384-d) via fastembed (ONNX on CPU, free). Every chunk row records which
embedder produced it, so switching models never mixes vector spaces.

## Failure handling

| Failure | Behaviour |
|---|---|
| Free-tier rate limits | client-side sliding-window limiter per model (requests/min + tokens/min, estimate corrected by reported usage) and a concurrency cap, so requests wait *before* hitting the limit |
| LLM 429/5xx anyway | exponential backoff honouring `retry-after`, then error → claim goes to human review |
| Model retired by provider (404) | explicit error naming the model to change → claim goes to human review |
| Model returns invalid JSON | one repair round-trip with the parser error, then Pydantic validation; bad fields are dropped individually |
| Model cites a clause it wasn't shown | one self-correction loop; if still invalid → human review |
| Provider doesn't support JSON mode | automatically retried without `response_format` |
| PIN/IFSC API down | `passed=None` ("could not verify") → human review, never an automatic rejection |
| Scanned page, no vision model | extraction empty → required fields missing → human review |
| Worker crash | lease expiry re-queues the claim, max 3 attempts |

## Scaling: "what if 50 documents arrive at once?"

The API stays fast because it only writes files and a row. The queue absorbs the burst. Throughput is
`workers × (1 / seconds per claim)`, and in practice the ceiling is the **LLM provider's rate limit**, not CPU.
Levers, in order:
1. add workers (`docker compose up --scale worker=N`)
2. skip LLM calls that aren't needed: keyword classification, the cache, merging small documents
3. route easy documents to a smaller/faster model
4. move the queue to SQS/Redis only if Postgres becomes the contention point (it won't at thousands of claims a day)

Vector search is not the bottleneck: ~170 chunks per policy. HNSW keeps it flat into the millions of rows.

## Observability

Every node runs in a span (`tracing.py`) that records latency, token counts and cost. Spans are stored with the
claim, shown in the review UI, aggregated by `/stats`, and exported to Langfuse when keys are set. The first question
when costs triple is "which node's tokens grew?", and the per-node table answers it.

## Evaluation

| Runner | Measures |
|---|---|
| `eval retrieval` | recall@k, MRR, precision@k for 3 chunkings × 3 search modes on 30 questions. A chunk counts as relevant if it contains the gold clause's signature phrase, which is fair across chunkings |
| `eval e2e` | decision accuracy, confusion matrix, automation rate, precision of automated decisions, unsafe automations, review recall, citation accuracy, gold-clause-in-context, field accuracy (pipeline vs regex baseline, by layout), cost and latency p50/p95 |
| `eval compare` | diffs two reports and exits non-zero on regression. CI runs it against `eval/baselines/` |

Reports record the full config (model, prompt version, embedder, chunking, threshold), so results stay comparable
across runs.

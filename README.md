# DocSentry

**An agentic pipeline that checks Indian health insurance claims against the policy wording.**
It reads claim documents (typed, scanned or photographed), extracts the facts, verifies them
against real-world data, retrieves the clauses that apply, and decides to approve, reject, or
send to a human, citing the clause behind every decision.

Built on the publicly available ICICI Lombard *Group Health (Floater)* policy wording, with a
synthetic, fully labelled claims dataset, so every number in this repo can be reproduced.

```
claim form + hospital bill + discharge summary  ──►  route: auto_approve | auto_reject | human_review
(PDF, scan, photo)                                     + cited clauses, rationale, per-step cost/latency
```

---

## Why this problem

Claim adjudication has three properties that make naive "chat with your PDF" RAG fail:

1. **The rules are in long, nested legal text.** An exclusion and its exception ("excluded within
   30 days… *except claims arising due to an accident*") can sit far apart once a PDF is chunked naively.
2. **The facts are in messy documents.** Different hospitals, different form layouts, scanned pages
   with no text layer.
3. **Mistakes are asymmetric.** Wrongly rejecting a valid claim is a regulatory and human problem, so
   the system has to know when *not* to decide.

## Architecture

```mermaid
flowchart LR
    U[Upload API] -->|202 + claim_id| Q[(Postgres queue<br/>SKIP LOCKED)]
    Q --> W1[Worker] & W2[Worker]
    subgraph G[LangGraph: one claim]
      direction LR
      C[classify] -->|Send per doc| X[extract<br/>text→LLM · scan→VLM]
      X --> M[merge] --> V[verify<br/>rules + PIN/IFSC APIs]
      V --> R[retrieve<br/>hybrid RAG + rule-anchored]
      R --> L[reason<br/>LLM + citations]
      L -->|invalid citation| L
      L --> RT[route<br/>agreement gate]
    end
    W1 --> G
    RT -->|auto| DB[(claims + audit)]
    RT -->|human_review| UI[Review UI]
    UI -->|decision| DB
    P[(pgvector + FTS<br/>policy chunks)] --- R
```

| Stage | What it does | Where |
|---|---|---|
| Ingest policy | Strips repeated letterheads; **clause-aware chunking** (one chunk per definition/exclusion/condition, with section breadcrumb + IRDAI code `Excl01…`) | `docsentry/ingest/` |
| Classify | Keyword scoring first, LLM (or HF zero-shot `bart-large-mnli`) only on low margin | `extraction/classify.py` |
| Extract | Typed extraction with Pydantic validation; scanned pages rendered and sent to a vision model | `extraction/extract.py` |
| Verify | Code computes all dates/amounts and flags which clause *should* apply; India Post PIN + RBI IFSC lookups | `verify/` |
| Retrieve | Multi-query **hybrid search** (pgvector cosine + Postgres full-text, fused with RRF), plus fetching rule-flagged clauses by id | `store/vectorstore.py` |
| Reason | LLM adjudicates with citations; invalid citations trigger a self-correction loop | `agent/graph.py` |
| Route | **Agreement gate:** auto-decide only when code and model agree on the outcome *and* the clause; everything else goes to a human | `agent/graph.py::decide_route` |
| Serve | FastAPI, Postgres job queue, horizontally scalable workers, review UI with audit trail | `api/`, `worker.py`, `store/queue.py` |
| Observe | Per-node spans with latency, tokens and cost on every claim; optional Langfuse export | `tracing.py` |
| Evaluate | Retrieval ablation, extraction vs regex baseline, end-to-end decision metrics, CI regression gate | `evaluation/` |

![Review UI](docs/img/review_ui.png)
*Review UI: routing reasons, model decision with cited clause, rule findings, external checks, extracted fields and a per-step trace (shown here with offline demo data).*

## Design decisions (the short version, more in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md))

- **Code does arithmetic, the model reads clauses.** Days-since-inception, filing delays and bill totals are
  computed deterministically. The LLM's job is to confirm the clause says what the rule assumes.
- **Two independent signals must agree before anything is automated.** A wrong automated decision is
  costlier than a human review, so the router optimises *precision of automated decisions*, not raw accuracy.
- **Third-party outages never reject a claim.** If the PIN/IFSC API is down, the check is "could not verify"
  and the claim goes to a human.
- **Postgres does three jobs:** relational data, vector search (pgvector + HNSW) and the job queue
  (`FOR UPDATE SKIP LOCKED`). One system to run, back up and reason about at this scale.
- **Provider-agnostic LLM client.** Any OpenAI-compatible endpoint (Groq, HF router, Together, Fireworks…),
  JSON-mode with fallback, retries with backoff, and a content-addressed cache that makes eval re-runs free.

## Results

Evaluation set: **40 labelled claims** (two claim-form layouts, two bill layouts, narrative discharge summaries,
10 scanned forms) covering every rule: 30-day/12-month/36-month waiting periods and their exceptions, permanent
exclusions, late filing, invalid PIN/IFSC, bill mismatches. Plus **30 policy questions** for retrieval.

> Results with a real model go here after `make eval-retrieval` and `make eval-e2e`
> (reports land in `eval/reports/*_latest.md`). Fill this table from your own runs only.

| | value |
|---|---|
| Retrieval recall@5: naive chunks → clause-aware chunks (hybrid, bge-small) | _ → _ |
| Field extraction: regex baseline → LLM/VLM pipeline | _ → _ |
| Decision accuracy (40 claims) | _ |
| Automation rate · precision of automated decisions | _ · _ |
| Unsafe automations | _ |
| Cost / latency per claim (p50) | _ / _ |

Offline plumbing check (`LLM_PROVIDER=fake`, hashing embeddings, runs in CI): the harness runs end to end, 0 unsafe
automations, and scanned documents correctly fall back to human review when no vision model is available. Those
numbers test the wiring, not a model, and are not reported as results.

## Quick start

Everything runs in a GitHub Codespace, so nothing needs to be installed locally. Full walkthrough: **[docs/RUNBOOK.md](docs/RUNBOOK.md)**.

```bash
make install          # package + local embedding model
make db ingest        # tables + index the policy (Postgres runs inside the dev container)
make test             # 48 tests, offline
make eval-retrieval   # chunking × search ablation, no LLM needed
make eval-e2e         # needs LLM_API_KEY (Groq free tier works)
make serve            # API + review UI on :8000   (in another terminal: make demo)
```

## Repo map

```
docsentry/
  ingest/        pdf loading, boilerplate stripping, naive vs clause-aware chunking
  extraction/    schemas, classifier, LLM/VLM extractor, regex baseline
  verify/        deterministic rules, PIN/IFSC verification
  store/         schema.sql, pgvector hybrid store, Postgres job queue
  agent/         LangGraph graph, prompts, routing gate
  api/           FastAPI app + review UI
  evaluation/    synthetic data generator, runners, metrics, offline oracle
data/policies/   policy wording (public document)
data/eval/       40 synthetic claims + ground truth, 30 retrieval questions
eval/            reports and the CI regression baseline
tests/           unit + Postgres integration tests
```

## Limitations and next steps

- **Synthetic claims.** Real claim documents are health data. The generator varies layout, wording, date formats
  and scan quality, but real-world noise is wider. A next step would be a small set of consented, redacted real documents.
- **One policy's rules are encoded in code** (`verify/rules.py`). For many policies, extract waiting periods and
  lists into a per-policy config table, using an LLM, with a human approving each one.
- **Visual retrieval over the policy** (ColPali/ColQwen) would help for scanned policy wordings and tables. The
  `VectorStore` interface is the seam for it. It needs a GPU (Modal/Colab) to index.
- **Uploads live on local disk**, so the API and workers need a shared volume. In production that would be S3 or
  Supabase Storage.

## Data and licensing

The policy PDF is ICICI Lombard's publicly published product wording, included for research and education only. All
people, hospitals and policy numbers in `data/eval` are fictional. The PIN codes are real city head-office codes.

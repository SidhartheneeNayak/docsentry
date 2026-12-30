# Runbook: getting DocSentry running in your Codespace

Everything below happens inside GitHub Codespaces in your browser. Nothing is installed on your laptop.
Commands go in the Codespace terminal (**Terminal → New Terminal** if it isn't open).

---

## 0. One-time: secrets

**Groq API key (free, no card).** Sign in at https://console.groq.com/keys with your personal email and create a key.
It starts with `gsk_`.

**Add it as a Codespaces secret.** On github.com go to **Settings → Codespaces → New secret**:

| Name | Value |
|---|---|
| `LLM_API_KEY` | your `gsk_...` key |

Under *Repository access*, pick `docsentry`. You already have `HF_TOKEN` there, so leave it.

> Never paste keys into code, chat, or a committed file. `.env` is gitignored if you prefer a local file
> (copy `.env.example` to `.env`). Codespaces secrets are cleaner.

## 1. Get the code and rebuild the container

```bash
cd /workspaces/docsentry
git pull
```

The repo ships a dev container with **Postgres + pgvector running next to your editor**, so you don't need
Supabase to start. To switch your Codespace to it:

**Ctrl/Cmd + Shift + P → "Codespaces: Rebuild Container"** (takes 2–4 minutes).

When it comes back, check:

```bash
echo $DATABASE_URL       # postgresql://docsentry:docsentry@db:5432/docsentry
echo ${LLM_API_KEY:0:4}  # gsk_   (prints only the first 4 characters)
```

If `pip install` didn't finish during the rebuild, run `make install`.

## 2. Smoke test (no API calls)

```bash
make test                         # 48 tests: chunking, rules, router, LLM client, queue, API
make db ingest                    # create tables, chunk + embed + index the policy
make chunks | less                # see the clause-aware chunks (q to quit)
docsentry chunks data/policies/icici_group_health_floater.pdf --show 92   # full text of one chunk
```

The first `make ingest` downloads the embedding model (~130 MB) once.

## 3. Retrieval evaluation (no LLM, free)

```bash
make eval-retrieval
```

This compares three chunking strategies (`naive`, `naive_clean`, `structure`) × three search modes (`keyword`,
`dense`, `hybrid`) on 30 policy questions. The report is in `eval/reports/retrieval_latest.md`.
**This is your first real result.** Read which question IDs fail in `retrieval_latest.json → per_query_rank` and
look at why.

## 4. End-to-end evaluation (uses your LLM key)

Start small. Free tiers rate-limit.

```bash
docsentry eval e2e --limit 5      # 5 claims, about 20 LLM calls
docsentry eval e2e                # all 40 claims
```

- Results: `eval/reports/e2e_latest.md` (and a timestamped JSON per run).
- LLM responses are **cached** in `.cache/llm/`, so re-running the same config costs nothing. Delete the
  folder to force fresh calls.
- `--live-verification` calls the real India Post / Razorpay IFSC APIs instead of format checks only.

**Experiments worth running and recording** (each is a line in your README / an interview story):

| Experiment | How |
|---|---|
| Chunking effect on final decisions | `CHUNKING_STRATEGY=naive docsentry eval e2e` vs default |
| Dense vs hybrid search inside the pipeline | `RETRIEVAL_MODE=dense docsentry eval e2e` vs default (retrieval eval favoured dense) |
| Bigger vs smaller model | `LLM_MODEL=openai/gpt-oss-120b docsentry eval e2e` |
| Model per step | `LLM_EXTRACT_MODEL=openai/gpt-oss-120b LLM_REASON_MODEL=openai/gpt-oss-20b docsentry eval e2e` |
| Automation/safety trade-off | `AUTO_DECISION_MIN_CONFIDENCE=0.9 docsentry eval e2e` |
| Regression gate | `docsentry eval compare eval/reports/e2e_<old>.json eval/reports/e2e_latest.json` |

## 5. Run the service and the review UI

```bash
make serve            # terminal 1: API + review UI + an in-process worker
make demo             # terminal 2: queues 6 sample claims
```

Open the **Ports** tab → port 8000 → globe icon. The UI shows the review queue. Click a claim to see the
routing reasons, the model's rationale, the cited clauses, extracted fields and a per-step cost/latency trace.
Approve or reject to create an audit record. **New claim** uploads your own PDFs.

Scaling the workers: run `docsentry worker` in more terminals. `SKIP LOCKED` ensures no claim is processed twice.
The interactive API docs are at `/docs`.

## 6. Optional: Supabase instead of the local database

Supabase dashboard → **Connect** → **Session pooler** connection string (IPv4-compatible). URL-encode special
characters in the password. Add it as a Codespaces secret `DATABASE_URL` (it overrides the dev-container value),
rebuild or restart the Codespace, then `make db ingest`. The vector extension you enabled earlier is what the schema needs.

## 7. Optional: Langfuse tracing

Free account at https://cloud.langfuse.com → project → API keys. Add `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` as Codespaces secrets. Every claim then shows up as a trace with one span per graph node.

## 8. Optional: deploy

Any container host that runs a Dockerfile (Render, Railway, Fly.io): use Supabase as `DATABASE_URL`, set
`LLM_API_KEY`, and start command `docsentry serve --with-worker --port $PORT`. Then run
`docsentry ingest-policy ...` once (from your Codespace against the same `DATABASE_URL` is fine). Uploads are on
the container's disk, which is fine for a demo. Production would use object storage.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `LLM HTTP 429` / slow runs | Free-tier rate limit. The client now paces itself (`LLM_RPM`, `LLM_TPM`, `LLM_MAX_CONCURRENCY`). Set these to the numbers on your provider's Limits page. Lower `LLM_TPM` if 429s persist. `rate limiter: waiting` log lines are expected. |
| Hit the *daily* token limit | Nothing to tune: wait for the reset, or point `LLM_MODEL` at another model (each model has its own quota). Cached calls are never re-sent. |
| `LLM HTTP 404 model not found` / deprecation | Providers retire models. Check your provider's models page and set `LLM_MODEL` / `VLM_MODEL`. |
| Scanned claims always go to review | `VLM_MODEL` unset or not vision-capable on your provider. That's the safe fallback working. |
| `Could not load model BAAI/bge-small...` | Network hiccup on first download: rerun. Or `EMBEDDINGS_PROVIDER=hf` (uses `HF_TOKEN`). |
| `connection refused` to `db` | The container wasn't rebuilt with the dev container. Redo step 1. |
| Changed embedding model, search returns nothing | Embeddings are stored per embedder name. Re-run `make ingest`. |
| Need the offline mode | `LLM_PROVIDER=fake` runs everything with a rule-mirroring fake model. Plumbing only, not results. |

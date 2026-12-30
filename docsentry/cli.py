"""Command line entry point: `docsentry <command>`.

  docsentry db-init                         create tables + pgvector extension
  docsentry ingest-policy PATH --slug S     chunk, embed and index a policy wording
  docsentry run-claim FILES... --policy-start YYYY-MM-DD [--sync]
  docsentry worker                          process queued claims
  docsentry serve [--with-worker]           HTTP API + review UI
  docsentry gen-data                        regenerate the synthetic labelled claims
  docsentry eval retrieval|e2e|compare ...  evaluation harness
  docsentry chunks PATH --strategy S        inspect how a policy gets chunked
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from docsentry.config import get_settings


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="docsentry")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("db-init")

    p = sub.add_parser("ingest-policy")
    p.add_argument("path")
    p.add_argument("--slug", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--strategy", default=None, help="naive | naive_clean | structure (default: CHUNKING_STRATEGY)")

    p = sub.add_parser("chunks")
    p.add_argument("path")
    p.add_argument("--strategy", default="structure")
    p.add_argument("--show", type=int, default=0, help="print the full text of chunk N")

    p = sub.add_parser("run-claim")
    p.add_argument("files", nargs="+")
    p.add_argument("--policy", default="icici-ghf")
    p.add_argument("--policy-start", required=True)
    p.add_argument("--prior-cover-months", type=int, default=0)
    p.add_argument("--sum-insured", type=float, default=500000)
    p.add_argument("--addons", default="")
    p.add_argument("--sync", action="store_true", help="run in-process instead of enqueueing")

    sub.add_parser("worker")

    p = sub.add_parser("serve")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--with-worker", action="store_true")

    p = sub.add_parser("gen-data")
    p.add_argument("--out", default="data/eval")

    p = sub.add_parser("eval")
    esub = p.add_subparsers(dest="eval_cmd", required=True)
    e = esub.add_parser("retrieval")
    e.add_argument("--out", default="eval/reports")
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--store", choices=["memory", "pg"], default="memory")
    e = esub.add_parser("e2e")
    e.add_argument("--out", default="eval/reports")
    e.add_argument("--limit", type=int)
    e.add_argument("--ids", nargs="*")
    e.add_argument("--live-verification", action="store_true", help="call the real PIN/IFSC APIs")
    e = esub.add_parser("compare")
    e.add_argument("baseline")
    e.add_argument("candidate")
    e.add_argument("--tolerance", type=float, default=0.02)

    args = ap.parse_args(argv)
    _setup_logging(args.verbose)
    s = get_settings()

    if args.cmd == "db-init":
        from docsentry.store.db import init_db

        _need_db(s)
        init_db(s.database_url)
        print("database ready")

    elif args.cmd == "ingest-policy":
        from docsentry.embeddings import build_embedder
        from docsentry.store.db import init_db
        from docsentry.store.vectorstore import PgVectorStore, ingest_policy

        _need_db(s)
        init_db(s.database_url)
        emb = build_embedder(s)
        n = ingest_policy(PgVectorStore(s.database_url, emb), emb, args.path, args.slug,
                          args.strategy or s.chunking_strategy, title=args.title or args.slug)
        print(f"indexed {n} chunks for {args.slug} ({args.strategy or s.chunking_strategy}, {emb.name})")

    elif args.cmd == "chunks":
        from docsentry.ingest.chunking import chunk_policy

        chunks = chunk_policy(args.path, "policy", args.strategy)
        if args.show:
            print(chunks[args.show].text)
            return 0
        for i, c in enumerate(chunks):
            print(f"{i:>3} p{c.page_start:<3} {len(c.body):>5}ch  {c.citation_id:<38} {c.title[:60]}")
        print(f"\n{len(chunks)} chunks")

    elif args.cmd == "run-claim":
        ctx = {"policy_start_date": args.policy_start, "prior_continuous_cover_months": args.prior_cover_months,
               "sum_insured": args.sum_insured, "addons": [a for a in args.addons.split(",") if a]}
        files = [str(__import__("pathlib").Path(f).resolve()) for f in args.files]
        if args.sync:
            from docsentry.pipeline import ClaimPipeline, build_deps

            result = ClaimPipeline(build_deps(s)).run(files, args.policy, ctx)
            print(json.dumps({k: result[k] for k in ("route", "decision", "route_reasons", "reasoned", "facts",
                                                     "findings", "checks")} |
                             {"trace": {k: v for k, v in result["trace"].items() if k != "spans"}},
                             indent=2, default=str))
        else:
            from docsentry.store import queue
            from docsentry.store.db import connect

            _need_db(s)
            conn = connect(s.database_url)
            print("queued", queue.enqueue(conn, args.policy, files, ctx))

    elif args.cmd == "worker":
        from docsentry.worker import run_worker

        _need_db(s)
        run_worker(s)

    elif args.cmd == "serve":
        import os

        import uvicorn

        if args.with_worker:
            os.environ["RUN_WORKER_IN_API"] = "1"
        uvicorn.run("docsentry.api.app:app", host=args.host, port=args.port)

    elif args.cmd == "gen-data":
        from docsentry.evaluation.synth import generate

        print("wrote", generate(args.out))

    elif args.cmd == "eval":
        from docsentry.evaluation import runners

        if args.eval_cmd == "retrieval":
            if args.store == "pg":
                _need_db(s)
            path = runners.run_retrieval(s, args.out, k=args.k, store_kind=args.store)
            print(path.read_text())
        elif args.eval_cmd == "e2e":
            path = runners.run_e2e(s, args.out, limit=args.limit, ids=args.ids,
                                   live_verification=args.live_verification)
            print(path.read_text())
        else:
            ok, table = runners.compare(args.baseline, args.candidate, args.tolerance)
            print(table)
            print("\nPASS" if ok else "\nREGRESSION")
            return 0 if ok else 1
    return 0


def _need_db(s) -> None:
    if not s.database_url:
        sys.exit("DATABASE_URL is not set (see .env.example)")


if __name__ == "__main__":
    sys.exit(main())

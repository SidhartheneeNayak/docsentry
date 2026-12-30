"""Background worker: pulls claims from the Postgres queue and runs the graph.

Run as many as you like (`docsentry worker` in several terminals/containers): SKIP LOCKED
guarantees each claim is processed by exactly one of them at a time.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
import traceback

from docsentry.config import Settings
from docsentry.pipeline import ClaimPipeline, build_deps
from docsentry.store import queue
from docsentry.store.db import connect

log = logging.getLogger("docsentry.worker")


class Worker:
    def __init__(self, settings: Settings, poll_interval: float = 1.0):
        if not settings.database_url:
            raise RuntimeError("The worker needs DATABASE_URL")
        self.settings = settings
        self.poll_interval = poll_interval
        self.stop_event = threading.Event()
        self.pipeline = ClaimPipeline(build_deps(settings))
        self.conn = connect(settings.database_url)

    def run_once(self) -> bool:
        job = queue.claim_next(self.conn)
        if job is None:
            return False
        cid = str(job["claim_id"])
        log.info("processing claim %s (attempt %s)", cid, job["attempts"])
        try:
            result = self.pipeline.run(job["files"], job["policy_slug"], job["policy_context"], claim_id=cid)
            queue.complete(self.conn, cid, result)
            log.info("claim %s -> %s (%s)", cid, result["route"], result["decision"])
        except Exception as exc:  # a bad claim must not kill the worker
            log.error("claim %s failed: %s", cid, exc)
            queue.fail(self.conn, cid, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")
        return True

    def run_forever(self) -> None:
        log.info("worker started")
        idle = self.poll_interval
        while not self.stop_event.is_set():
            if self.run_once():
                idle = self.poll_interval
            else:
                self.stop_event.wait(idle)
                idle = min(idle * 1.5, 10.0)  # back off when the queue is empty
        log.info("worker stopped")


def run_worker(settings: Settings) -> None:
    w = Worker(settings)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: w.stop_event.set())
    w.run_forever()


def start_background_worker(settings: Settings) -> Worker:
    """Run a worker thread inside the API process (handy for single-container free-tier deploys)."""
    w = Worker(settings)
    threading.Thread(target=w.run_forever, name="docsentry-worker", daemon=True).start()
    time.sleep(0.1)
    return w

"""Durable workflow dispatch. The database outbox is the set of unfinished jobs."""

import asyncio
import contextlib
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

from prometheus_client import Counter, Histogram, start_http_server
from temporalio import activity
from temporalio.client import Client
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.worker import Worker

from sft.config import Settings
from sft.control import Controller
from sft.workflows import FineTune

QUEUE = "slurm-sft-v1"
DURATION = Histogram("sft_reconcile_seconds", "Time spent advancing a job")
ERRORS = Counter("sft_reconcile_errors_total", "Failed reconciliation attempts")
LOG = logging.getLogger(__name__)


class Activities:
    def __init__(self, cfg):
        self.controller = Controller(cfg)

    @activity.defn(name="sft.advance")
    def advance(self, job_id: str) -> bool:
        with DURATION.time(), ERRORS.count_exceptions():
            return self.controller.advance(job_id)


async def serve(acts, cfg):
    client = await Client.connect(
        cfg.temporal,
        namespace=os.getenv("SFT_TEMPORAL_NAMESPACE", "default"),
        tls=os.getenv("SFT_TEMPORAL_TLS") == "1",
    )
    with ThreadPoolExecutor(max_workers=16) as pool:
        async with Worker(
            client,
            task_queue=QUEUE,
            workflows=[FineTune],
            activities=[acts.advance],
            activity_executor=pool,
            max_concurrent_activities=16,
        ):
            seen = set()
            refresh = time.monotonic() + 60
            while True:
                jobs = set(await asyncio.to_thread(acts.controller.outstanding))
                seen.intersection_update(jobs)
                if time.monotonic() >= refresh:
                    seen.clear()
                    refresh = time.monotonic() + 60
                for id_ in jobs - seen:
                    with contextlib.suppress(WorkflowAlreadyStartedError):
                        await client.start_workflow(
                            FineTune.run,
                            id_,
                            id=id_,
                            task_queue=QUEUE,
                            id_reuse_policy=WorkflowIDReusePolicy.ALLOW_DUPLICATE_FAILED_ONLY,
                        )
                    seen.add(id_)
                await asyncio.sleep(2)


def main():
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO)
    cfg = Settings.env()
    if port := os.getenv("SFT_METRICS_PORT"):
        start_http_server(int(port), addr="127.0.0.1")
    acts = Activities(cfg)
    if cfg.temporal:
        asyncio.run(serve(acts, cfg))
    elif cfg.local:
        acts.controller.db.create()
        while True:
            for id_ in acts.controller.outstanding():
                try:
                    acts.advance(id_)
                except Exception:
                    LOG.exception("Could not reconcile %s", id_)
            time.sleep(0.2)
    else:
        raise RuntimeError("Slurm requires Temporal")


if __name__ == "__main__":
    main()

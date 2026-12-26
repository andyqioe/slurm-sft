"""Idempotent transitions, shared by the Temporal and offline runners."""

import json
import shutil
import time
from importlib.metadata import version

from sqlalchemy import select

from sft import billing
from sft.artifacts import pack, verify
from sft.config import GPUS, MIN_SECONDS, PAUSE_TTL, canonical, sha
from sft.db import Artifact, Attempt, Database, Dataset, Job, owned, uid
from sft.scheduler import Local, Slurm
from sft.storage import Store, atomic, read_json, write_json

TERMINAL = {"succeeded", "failed", "expired", "cancelled"}


def pause(job, reason):
    job.status = "paused"
    job.reason = reason
    job.pause_until = time.time() + PAUSE_TTL


def runtime_versions():
    return {
        p: version(p) for p in ["torch", "peft", "transformers", "trl", "accelerate", "datasets"]
    }


class Controller:
    def __init__(self, cfg, scheduler=None):
        self.cfg = cfg
        self.db = Database(cfg)
        self.store = Store(**cfg.storage)
        self.gateway = scheduler or (Local(cfg) if cfg.local else Slurm(cfg))

    def outstanding(self):
        with self.db.session() as s:
            return list(s.scalars(select(Job.id).where(Job.status.not_in(TERMINAL) | ~Job.cleaned)))

    def prepare(self, s, j, attempt, path):
        spec = j.spec
        hashes = {}
        for split in ["train", "validation"]:
            ds = owned(
                s,
                Dataset,
                j.tenant,
                spec["training_dataset" if split == "train" else "validation_dataset"],
            )
            payload = self.store.get(ds.prefix + "processed.jsonl")
            if sha(payload) != ds.digest:
                raise ValueError("Corrupt dataset")
            hashes[split] = ds.digest
            atomic(path.parent / "input" / f"{split}.jsonl", payload)
        profile = {
            "model": spec["base_model"],
            "revision": j.revision,
            "adapter": spec["adapter"],
            "training": spec["training"],
            "hashes": hashes,
            "versions": runtime_versions(),
            "world": self.cfg.local_world if self.cfg.local else GPUS,
            "local": self.cfg.local,
        }
        if profile["model"] != self.cfg.model or profile["revision"] != self.cfg.revision:
            raise ValueError("Changed model revision")
        write_json(
            path / "run.json",
            {
                **profile,
                "fingerprint": sha(canonical(profile)),
                "model_path": str(self.cfg.model_path),
                "storage": self.cfg.storage,
                "prefix": j.prefix,
                "attempt": attempt.id,
                "wall_seconds": attempt.wall_seconds,
                "checkpoint_seconds": self.cfg.checkpoint_seconds,
                "require_checkpoint": j.step > 0 and j.reason != "recovering",
            },
        )

    def finish(self, s, j, a, state, path):
        result = read_json(path / "result.json", {})
        phase = state.phase
        infrastructure = phase == "infra"
        billing.settle(s, j, a, state.elapsed, infrastructure)
        if j.status == "cancelling" or result.get("status") == "cancelled":
            j.status = "cancelled"
        elif j.status == "pausing" and phase == "cancelled":
            pause(j, "manual")
        elif infrastructure and j.retries < 3:
            j.retries += 1
            j.status = "queued"
            j.reason = "recovering"
        elif phase == "timeout":
            if j.cap - j.used < MIN_SECONDS * GPUS:
                pause(j, "budget")
            else:
                j.status = "queued"
                j.reason = "wall_time"
        elif phase != "completed" or result.get("status") not in {"paused", "succeeded"}:
            j.status = "failed"
            j.reason = "worker_error" if phase == "completed" else phase
        elif result["status"] == "paused":
            j.step = result["step"]
            if (
                result["reason"] == "budget"
                and a.wall_seconds == self.cfg.wall_minutes * 60
                and j.cap - j.used >= MIN_SECONDS * GPUS
            ):
                j.status = "queued"
                j.reason = "wall_time"
            else:
                pause(j, result["reason"])
        else:
            j.status = "exporting"
            j.step = result["step"]
            j.metrics = result["metrics"]
            j.export_attempt = a.id
        # Durable checkpoints and the node epilog own recovery and scratch cleanup.
        for folder in ("restore", "checkpoints", "hf"):
            if (path / folder).is_dir():
                shutil.rmtree(path / folder)

    def advance(self, id_):
        with self.db.session(write=True) as s:
            j = s.scalar(select(Job).filter_by(id=id_).with_for_update())
            if not j:
                return True
            if (j.price == 0) != self.cfg.local:
                raise RuntimeError("Refusing to switch billing profiles on an existing job")
            work = j.path(self.cfg)
            if j.status in TERMINAL:
                if not j.cleaned:
                    self.store.clear(j.prefix + "/checkpoints/")
                    if work.exists():
                        shutil.rmtree(work)
                    j.cleaned = True
                return True
            if j.status == "paused":
                if j.pause_until <= time.time():
                    j.status = "expired"
                return False
            if j.status == "exporting" and not j.active:
                try:
                    data = pack(work / j.export_attempt / "export")
                    files = verify(data)
                    meta = json.loads(files["manifest.json"])
                    if (
                        meta["base_model_id"] != j.spec["base_model"]
                        or meta["base_model_revision"] != j.revision
                        or meta["test_only"] is not self.cfg.local
                    ):
                        raise ValueError("Wrong base model")
                except (OSError, KeyError, ValueError):
                    j.status = "failed"
                    j.reason = "invalid_export"
                    return False
                item = Artifact(
                    id="ad_" + j.id.removeprefix("ft_"),
                    tenant=j.tenant,
                    job=j.id,
                    digest=sha(data),
                    size=len(data),
                )
                self.store.put(item.key, data)
                s.add(item)
                j.artifact = item.id
                j.status = "succeeded"
                j.reason = ""
                return False
            if not j.active:
                if j.status == "cancelling":
                    j.status = "cancelled"
                elif j.status == "pausing":
                    pause(j, "manual")
                else:
                    wall = billing.wall_limit(j, self.cfg.wall_minutes)
                    if wall < MIN_SECONDS:
                        pause(j, "budget")
                    else:
                        a = Attempt(id=uid("at"), job=j.id, wall_seconds=wall)
                        s.add(a)
                        j.active = a.id
                        j.status = "provisioning"
                return False
            a = s.get(Attempt, j.active)
            path = work / a.id
            if a.phase == "new" and j.status in {"pausing", "cancelling"}:
                a.phase = "settled"
                j.active = None
                if j.status == "pausing":
                    pause(j, "manual")
                else:
                    j.status = "cancelled"
                return False
            if a.phase == "new":
                # Persist the immutable input bundle before interacting with Slurm.
                try:
                    self.prepare(s, j, a, path)
                except (ValueError, FileNotFoundError):
                    j.status = "failed"
                    j.reason = "invalid_inputs"
                    j.active = None
                    return False
                a.phase = "prepared"
                return False
            if a.phase == "prepared":
                a.scheduler_id = self.gateway.submit(a, path)
                a.phase = "held"
                return False
            if a.phase == "held" and (self.cfg.local or j.status not in {"pausing", "cancelling"}):
                if (
                    self.cfg.local
                    and j.status in {"pausing", "cancelling"}
                    and not (path / "launched.json").exists()
                ):
                    # Local launch can race with a retry. Its control file is checked on entry.
                    write_json(
                        path / "control.json",
                        {"action": "pause" if j.status == "pausing" else "cancel"},
                    )
                self.gateway.release(a, path)
                a.phase = "released"
                return False
            state = self.gateway.status(a, path)
            a.elapsed = state.elapsed
            if state.phase not in {"queued", "running", "pending_accounting", "held"}:
                self.finish(s, j, a, state, path)
                return False
            if j.status in {"cancelling", "pausing"}:
                cancel = j.status == "cancelling"
                request = {"action": "cancel" if cancel else "pause"}
                if read_json(path / "control.json") != request:
                    write_json(path / "control.json", request)
                if cancel or state.phase in {"held", "queued"}:
                    self.gateway.cancel(a)
            elif state.phase == "running":
                progress = read_json(path / "progress.json", {})
                j.status = progress.get("status", "loading")
                j.step = max(j.step, progress.get("step", 0))
                if "loss" in progress:
                    j.metrics = {**j.metrics, "loss": progress["loss"]}
            elif state.phase == "held":
                self.gateway.release(a, path)
            return False

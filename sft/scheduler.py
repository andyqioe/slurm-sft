"""Private Slurm gateway. Workers receive server-generated instructions, never customer scripts."""

import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from sft.config import GPUS
from sft.storage import read_json

THREADS_PER_RANK = 2
CPUS_PER_LAUNCHER = GPUS * THREADS_PER_RANK


@dataclass(frozen=True)
class State:
    phase: str
    elapsed: int = 0


def seconds(value):
    days, _, clock = value.rpartition("-")
    parts = [int(n) for n in clock.split(":")]
    return int(days or 0) * 86400 + sum(n * 60**i for i, n in enumerate(reversed(parts)))


def command(*argv):
    return subprocess.run(
        argv, check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip()


def batch_script(path: Path):
    # --export=NIL omits the submit host environment, including control-plane secrets.
    python = shlex.quote(sys.executable)
    folder = shlex.quote(str(path))
    return f"""#!/bin/bash
set -euo pipefail
umask 077
export PATH=/usr/local/bin:/usr/bin:/bin
export SLURM_EXPORT_ENV=ALL
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS={THREADS_PER_RANK}
export HOME=/run/slurm-sft/"${{SLURM_JOB_ID}}"
test -d "$HOME" && test -O "$HOME" || exit 77
export HF_HOME="$HOME/hf-cache" XDG_CACHE_HOME="$HOME/cache" TMPDIR="$HOME/tmp"
export AWS_SHARED_CREDENTIALS_FILE="$HOME/credentials"
export AWS_EC2_METADATA_DISABLED=true
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
: "${{SLURM_JOB_END_TIME:?Slurm allocation end time required}}"
exec srun --nodes=1 --ntasks=1 --cpus-per-task={CPUS_PER_LAUNCHER} --kill-on-bad-exit=1 {python} -m torch.distributed.run --standalone --nproc-per-node={GPUS} -m sft.train {folder}
"""


class Slurm:
    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def name(attempt):
        return "sft-" + attempt.id

    def submit(self, attempt, path):
        name = self.name(attempt)
        # Repair a crash between sbatch and saving the returned job id.
        found = command("squeue", "-h", "--name", name, "-o", "%i|%j")
        ids = [line.split("|")[0] for line in found.splitlines() if line.endswith("|" + name)]
        if len(ids) > 1:
            raise RuntimeError("Multiple allocations for one attempt")
        if ids:
            return ids[0]
        result = subprocess.run(
            [
                "sbatch",
                "--parsable",
                "--hold",
                "--no-requeue",
                "--export=NIL",
                "--job-name",
                name,
                "--partition",
                self.cfg.partition,
                "--exclusive",
                "--mem=0",
                "--nodes=1",
                "--ntasks-per-node=1",
                f"--cpus-per-task={CPUS_PER_LAUNCHER}",
                f"--gpus-per-node=h100:{GPUS}",
                "--time",
                str(attempt.wall_seconds // 60),
                "--chdir",
                str(path),
                "--output",
                str(path / "slurm-%j.log"),
            ],
            input=batch_script(path),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        job_id = result.stdout.strip().split(";")[0]
        if not job_id.isdigit():
            raise RuntimeError("Invalid sbatch reply")
        return job_id

    def release(self, attempt, path):
        if self.live(attempt) == State("held"):
            command("scontrol", "release", attempt.scheduler_id)

    def cancel(self, attempt):
        if self.live(attempt):
            command("scancel", attempt.scheduler_id)

    def live(self, attempt):
        result = command("squeue", "-h", "--name", self.name(attempt), "-o", "%i|%j|%T|%M|%r")
        for line in result.splitlines():
            job, name, state, duration, reason = line.split("|", 4)
            if job == attempt.scheduler_id and name == self.name(attempt):
                if state == "PENDING":
                    return State("held" if reason == "JobHeldUser" else "queued")
                return State("running", seconds(duration))
        return None

    def status(self, attempt, path):
        if current := self.live(attempt):
            return current
        # Absence in squeue is not a completion signal. Accounting can lag.
        result = command(
            "sacct",
            "-X",
            "-D",
            "-n",
            "-P",
            "-j",
            attempt.scheduler_id,
            "--format=JobIDRaw,JobName%64,State%48,ElapsedRaw,AllocTRES%256",
        )
        for line in reversed(result.splitlines()):
            job, name, state, elapsed, tres = line.split("|")[:5]
            if job != attempt.scheduler_id or name != self.name(attempt):
                continue
            state = state.split()[0].rstrip("+")
            if state in {"RUNNING", "PENDING", "REQUEUED", "COMPLETING", "CONFIGURING"}:
                return State("pending_accounting", attempt.elapsed)
            if int(elapsed) and not re.search(r"(?:^|,)gres/gpu(?::h100)?=8(?:,|$)", tres):
                raise RuntimeError("Unexpected GPU allocation reported by sacct")
            phase = {
                "COMPLETED": "completed",
                "CANCELLED": "cancelled",
                "TIMEOUT": "timeout",
                "PREEMPTED": "infra",
                "NODE_FAIL": "infra",
                "BOOT_FAIL": "infra",
                "OUT_OF_MEMORY": "oom",
            }.get(state, "failed")
            return State(phase, int(elapsed))
        return State("pending_accounting", attempt.elapsed)


class Local:
    """An isolated CPU subprocess with the same file contract as a Slurm allocation."""

    def __init__(self, cfg):
        self.children = {}
        self.threads = "1" if cfg.tiny else "4"

    def submit(self, attempt, path):
        return attempt.id

    def release(self, attempt, path):
        if (path / "launched.json").exists():
            return
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            in {
                "PATH",
                "LANG",
                "LD_LIBRARY_PATH",
                "HOME",
                "TMPDIR",
                "XDG_CACHE_HOME",
                "SSL_CERT_FILE",
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN",
                "AWS_DEFAULT_REGION",
            }
        }
        env.update(
            OMP_NUM_THREADS=self.threads,
            MKL_NUM_THREADS=self.threads,
            HF_HUB_OFFLINE="1",
            HF_HOME=str(path / "hf"),
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        with (path / "local.log").open("ab") as log:
            self.children[attempt.id] = subprocess.Popen(
                [sys.executable, "-m", "sft.local_run", str(path)],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )

    def cancel(self, attempt):
        # The runner observes the same durable control file as the training callback.
        pass

    def status(self, attempt, path):
        import time

        if (child := self.children.get(attempt.id)) and child.poll() is not None:
            self.children.pop(attempt.id)
        if end := read_json(path / "terminal.json"):
            return State(**end)
        if launch := read_json(path / "launched.json"):
            elapsed = int(time.time() - launch["start"])
            if elapsed > attempt.wall_seconds + 30:
                return State("infra", elapsed)
            return State("running", elapsed)
        return State("held")

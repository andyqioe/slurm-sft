"""One GPU-second is the accounting unit. Rates are integer USD micros per GPU-hour."""

from decimal import Decimal

from sft.config import GPUS, MIN_SECONDS
from sft.db import Attempt, Entry, Job


def wall_limit(job: Job, wall_minutes: int) -> int:
    # Round down. Slurm rounds second values up and treats zero as unlimited.
    remaining = job.cap - job.used
    return max(0, min(wall_minutes, remaining // (GPUS * 60)) * 60)


def check_budget(available: int):
    if available < MIN_SECONDS * GPUS:
        raise ValueError("At least 0.4 GPU-hours must remain for a new allocation")


def micros(seconds, rate):
    return int(Decimal(seconds * rate) / 3600)


def settle(s, job: Job, attempt: Attempt, elapsed: int, credit: bool):
    if attempt.phase == "settled":
        return
    if elapsed < 0:
        raise ValueError("Elapsed seconds must be non-negative")
    usage = min(elapsed * GPUS, job.cap - job.used, attempt.wall_seconds * GPUS)
    s.add(Entry(job=job.id, attempt=attempt.id, kind="allocation", gpu_seconds=usage))
    if credit:
        s.add(
            Entry(job=job.id, attempt=attempt.id, kind="infrastructure_credit", gpu_seconds=-usage)
        )
    else:
        job.used += usage
    attempt.phase = "settled"
    attempt.elapsed = elapsed
    job.active = None


def usage(job: Job, active: Attempt | None):
    live = min(job.cap - job.used, min(active.elapsed, active.wall_seconds) * GPUS) if active else 0
    return {
        "gpu_seconds": job.used,
        "unsettled_gpu_seconds": live,
        "max_gpu_seconds": job.cap,
        "remaining_gpu_seconds": job.cap - job.used - live,
        "rate_usd_micros": job.price,
        "cost_usd_micros": micros(job.used, job.price),
        "estimated_total_usd_micros": micros(job.used + live, job.price),
        "simulated": job.price == 0,
    }

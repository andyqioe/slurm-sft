from types import SimpleNamespace

import pytest
from transformers import TrainerControl

from sft.checkpoints import required
from sft.storage import write_json
from sft.train import Persistence


def callback(tmp_path, deadline):
    return Persistence(
        tmp_path,
        dict(
            prefix="tenants/demo/jobs/example",
            attempt="at_1",
            world=1,
            storage={"directory": str(tmp_path / "objects")},
            fingerprint="1",
            checkpoint_seconds=900,
        ),
        deadline,
        "cpu",
    )


def test_budget_boundary_produces_a_committed_checkpoint(tmp_path):
    cb = callback(tmp_path, 0)
    state = SimpleNamespace(global_step=3, max_steps=10)
    control = cb.on_step_end(None, state, TrainerControl())
    assert control.should_training_stop and control.should_save and cb.stop == "budget"
    folder = tmp_path / "checkpoint-3"
    folder.mkdir()
    for name in required(1):
        (folder / name).write_bytes(b"fixture")
    write_json(folder / "trainer_state.json", {"global_step": 3})
    cb.on_save(SimpleNamespace(output_dir=tmp_path), state, control)
    assert len(cb.ckpts.committed()) == 1
    assert cb.ckpts.restore(tmp_path).is_dir()


@pytest.mark.parametrize(
    "action,stop,save", [("pause", "manual", True), ("cancel", "cancel", False)]
)
def test_control_precedes_time_limit(tmp_path, action, stop, save):
    cb = callback(tmp_path, 0)
    write_json(tmp_path / "control.json", {"action": action})
    result = cb.on_step_end(None, SimpleNamespace(global_step=2, max_steps=3), TrainerControl())
    assert result.should_training_stop
    assert result.should_save == save and cb.stop == stop


def test_regular_checkpoint_does_not_stop_optimizer(tmp_path):
    cb = callback(tmp_path, float("inf"))
    cb.last -= 901
    result = cb.on_step_end(None, SimpleNamespace(global_step=2, max_steps=3), TrainerControl())
    assert result.should_save and not result.should_training_stop


def test_cpu_worker_refuses_paid_job(cfg, client, spec):
    from sft.control import Controller
    from sft.db import Job

    worker = Controller(cfg)
    job_id = client.post("/v1/fine-tuning/jobs", json=spec).json()["id"]
    with worker.db.session(write=True) as db:
        db.get(Job, job_id).price = 3_500_000
    with pytest.raises(RuntimeError, match="billing profiles"):
        worker.advance(job_id)
    with worker.db.session() as db:
        job = db.get(Job, job_id)
        assert job.active is None and job.used == 0


def test_nonzero_tariff_reconciliation_is_idempotent():
    from sft.billing import settle, usage

    entries = []
    session = SimpleNamespace(add=entries.append)
    job = SimpleNamespace(id="ft_test", cap=144_000, price=3_500_000, used=0, active="at_1")
    attempt = SimpleNamespace(id="at_1", phase="running", wall_seconds=3600, elapsed=1800)
    pending = usage(job, attempt)
    assert pending["cost_usd_micros"] == 0
    assert pending["estimated_total_usd_micros"] == 14_000_000
    for _ in range(2):
        settle(session, job, attempt, 1800, credit=False)
    result = usage(job, None)
    assert not result["simulated"]
    assert result["gpu_seconds"] == 14_400 and len(entries) == 1
    assert result["cost_usd_micros"] == 14_000_000 and job.active is None

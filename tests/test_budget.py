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

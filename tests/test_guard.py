import os

import pytest

from deploy.slurm.node_guard import guard


def test_node_scratch_requires_clean_exclusive_node(tmp_path):
    hooks = []

    def run(mode, job="123"):
        guard(tmp_path, job, os.getuid(), mode, lambda: hooks.append(mode))

    run("sft-prolog")
    (tmp_path / "123" / "private").write_text("private")
    assert (tmp_path / "123").stat().st_mode & 0o777 == 0o700
    with pytest.raises(RuntimeError):
        run("sft-prolog", "124")
    with pytest.raises(ValueError):
        run("sft-epilog", "../123")
    run("sft-epilog")
    assert list(tmp_path.iterdir()) == []
    assert hooks == ["sft-prolog", "sft-epilog"]
    (tmp_path / "123").symlink_to(tmp_path)
    with pytest.raises(PermissionError):
        run("sft-epilog")

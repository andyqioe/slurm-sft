from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from sft.artifacts import expected_shapes, pack, verify
from sft.cli import check_url, publish
from sft.config import ARTIFACT_FILES, QWEN, REVISION, TARGETS, TINY, sha
from sft.storage import write_json


class Hub:
    def __init__(self, private=True, occupied=False):
        self.private = private
        self.commits = []
        self.siblings = [
            SimpleNamespace(rfilename="adapter_model.safetensors" if occupied else ".gitattributes")
        ]

    def model_info(self, repo, revision):
        return SimpleNamespace(
            id=repo,
            private=self.private,
            sha="a" * 40 if revision == "main" else revision,
            siblings=self.siblings,
        )

    def create_commit(self, **kwargs):
        self.commits.append(kwargs)
        return SimpleNamespace(oid="b" * 40)


def example(path, test=False, unexpected=False, cpu=False):
    model = TINY if test else QWEN
    rev = "tiny-v1" if test else REVISION
    matrices = {k: torch.ones(shape) for k, shape in expected_shapes(model, 1).items()}
    if unexpected:
        matrices["base_model.model.lm_head.weight"] = torch.ones((2, 2))
    weights = save(matrices)
    (path / ARTIFACT_FILES[1]).write_bytes(weights)
    write_json(
        path / "adapter_config.json",
        dict(
            base_model_name_or_path=model,
            revision=rev,
            peft_type="LORA",
            target_modules=TARGETS,
            r=1,
        ),
    )
    write_json(
        path / "manifest.json",
        dict(
            base_model_id=model,
            base_model_revision=rev,
            test_only=test or cpu,
            trainable_parameters=sum(t.numel() for t in matrices.values()),
            weights_sha256=sha(weights),
        ),
    )
    write_json(path / "evaluation.json", {"loss": 1})
    (path / "README.md").write_text("sample")
    (path / "checksums.sha256").write_text(
        "".join(f"{sha((path / name).read_bytes())}  {name}\n" for name in ARTIFACT_FILES[:-1])
    )
    (path / "optimizer.pt").write_text("private file")
    return pack(path)


def test_private_publish(tmp_path):
    hub = Hub()
    result = publish(example(tmp_path), "org/adapter", api=hub)
    assert result["revision"] == "b" * 40
    assert len(hub.commits) == 1
    opts = hub.commits[0]
    assert opts["parent_commit"] == "a" * 40
    assert {o.path_in_repo for o in opts["operations"]} == set(ARTIFACT_FILES)


@pytest.mark.parametrize(
    "private,occupied,local", [(False, False, False), (True, True, False), (True, False, True)]
)
def test_no_unsafe_publish(private, occupied, local, tmp_path):
    hub = Hub(private, occupied)
    with pytest.raises(ValueError):
        publish(example(tmp_path, local), "org/adapter", api=hub)
    assert not hub.commits


def test_refuse_unexpected_weights_with_matching_checksums(tmp_path):
    hub = Hub()
    with pytest.raises(ValueError, match="Unexpected adapter tensors"):
        publish(example(tmp_path, unexpected=True), "org/adapter", api=hub)
    assert not hub.commits


def test_real_qwen_cpu_package_cannot_publish(tmp_path):
    hub = Hub()
    with pytest.raises(ValueError, match="production"):
        publish(example(tmp_path, cpu=True), "org/adapter", api=hub)
    assert not hub.commits


def test_altered_adapter(tmp_path):
    example(tmp_path)
    (tmp_path / "README.md").write_text("tampered")
    with pytest.raises(ValueError, match="checksums"):
        verify(pack(tmp_path))


def test_no_cleartext():
    with pytest.raises(ValueError):
        check_url("http://example.org/upload")

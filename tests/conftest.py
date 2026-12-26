from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sft.api import create_app
from sft.config import Settings, sha
from sft.models import provision


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    cfg = Settings(root, "sqlite://", {}, backend="local")
    provision(cfg)
    return cfg.model_path


@pytest.fixture
def cfg(tmp_path, model_dir):
    c = Settings(
        tmp_path,
        f"sqlite:///{tmp_path}/db",
        {"alice": sha(b"token-a"), "bob": sha(b"token-b")},
        backend="local",
        tokens_per_second=100,
    )
    c.model_path.parent.mkdir()
    c.model_path.symlink_to(model_dir, target_is_directory=True)
    return c


@pytest.fixture
def client(cfg):
    with TestClient(create_app(cfg), headers={"Authorization": "Bearer token-a"}) as client:
        yield client


def upload(client, body):
    ds = client.post("/v1/datasets").json()
    assert client.put(ds["upload_url"], content=body).status_code == 204
    res = client.post(f"/v1/datasets/{ds['id']}/complete")
    assert res.is_success, res.text
    return ds["id"]


@pytest.fixture
def spec(cfg, client):
    return {
        "base_model": cfg.model,
        "training_dataset": upload(client, Path("examples/train.jsonl").read_bytes()),
        "validation_dataset": upload(client, Path("examples/validation.jsonl").read_bytes()),
        "training": {"epochs": 2},
        "budget": {"max_gpu_hours": 2},
    }

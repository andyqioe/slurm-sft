import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sqlalchemy import select

from sft.api import create_app
from sft.config import MAX_UPLOAD
from sft.control import Controller
from sft.db import Job

JOBS = "/v1/fine-tuning/jobs"
BOB = {"Authorization": "Bearer token-b"}


def test_authentication_and_invalid_dataset(client):
    assert client.get("/v1/models", headers={"Authorization": "bad"}).status_code == 401
    assert client.get("/v1/models").json()[0]["gpus"] == 8
    ds = client.post("/v1/datasets").json()
    assert ds["max_bytes"] == MAX_UPLOAD
    assert client.put(ds["upload_url"], headers=BOB, content=b"secret").status_code == 404
    done = "/v1/datasets/" + ds["id"] + "/complete"
    assert client.post(done).status_code == 409
    assert client.put(ds["upload_url"], content=b"secret").status_code == 204
    response = client.post(done)
    assert response.status_code == 422 and "secret" not in response.text
    assert (
        client.put(ds["upload_url"], content=Path("examples/train.jsonl").read_bytes()).status_code
        == 204
    )
    assert client.post(done).json()["rows"] == 8
    assert client.post(done, headers=BOB).status_code == 404
    assert client.put(ds["upload_url"], content=b"other").status_code == 409
    assert client.post(done).json()["rows"] == 8


@pytest.mark.parametrize(
    "key,value",
    [
        ("adapter", {"rank": 0}),
        ("adapter", {"rank": 500}),
        ("adapter", {"type": "full"}),
        ("base_model", "tenant/repo"),
        ("training", {"epochs": 0}),
        ("training", {"max_sequence_length": 64}),
        ("budget", {"max_gpu_hours": 0.39}),
        ("training", {"learning_rate": 0}),
        ("command", "echo x"),
    ],
)
def test_params(client, spec, key, value):
    assert client.post(JOBS, json={**spec, key: value}).status_code == 422


def test_leakage_and_idempotency(client, spec, cfg):
    assert (
        client.post(JOBS, json={**spec, "training_dataset": spec["validation_dataset"]}).status_code
        == 422
    )
    assert client.post(JOBS, json=spec, headers=BOB).status_code == 404

    def post(_):
        return client.post(JOBS, headers={"Idempotency-Key": "one"}, json=spec).json()["id"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(post, range(4)))
    assert len(set(ids)) == 1
    different = {**spec, "training": {"epochs": 3}}
    assert client.post(JOBS, headers={"Idempotency-Key": "one"}, json=different).status_code == 409
    with client.app.state.db.session() as s:
        assert len(s.scalars(select(Job)).all()) == 1
    c = Controller(cfg)
    assert client.post(f"{JOBS}/{ids[0]}/cancel").status_code == 202
    c.advance(ids[0])
    assert client.get(f"{JOBS}/{ids[0]}").json()["status"] == "cancelled"


def test_pause_expiry_and_purge(client, cfg, spec):
    c = Controller(cfg)
    id_ = client.post(JOBS, json=spec).json()["id"]
    url = JOBS + "/" + id_
    assert client.post(url + "/pause", headers=BOB).status_code == 404
    assert client.post(url + "/pause").status_code == 202
    c.advance(id_)
    pause = client.get(url).json()
    assert abs(pause["pause_expires_at"] - time.time() - 604800) < 5
    with c.db.session(write=True) as s:
        j = s.get(Job, id_)
        j.pause_until = time.time() - 1
        key = j.prefix + "/checkpoints/step/optimizer.pt"
        c.store.put(key, b"private")
    assert client.post(url + "/resume", json={}).status_code == 409
    c.advance(id_)
    assert c.advance(id_)
    assert client.get(url).json()["status"] == "expired"
    assert not c.store.keys("tenants/alice/jobs/")


def test_corrupt_dataset(client, spec, cfg):
    job = client.post(JOBS, json=spec).json()
    c = Controller(cfg)
    c.store.put(
        "tenants/alice/datasets/" + spec["training_dataset"] + "/processed.jsonl", b"tampered"
    )
    c.advance(job["id"])
    c.advance(job["id"])
    assert client.get(JOBS + "/" + job["id"]).json()["reason"] == "invalid_inputs"


def test_bad_tokens(cfg):
    from dataclasses import replace

    with pytest.raises(ValueError):
        replace(cfg, tokens={"bad/name": "not a digest"})
    with pytest.raises(RuntimeError):
        create_app(replace(cfg, tokens={}))


def test_split_leakage_with_new_target(client, spec):
    from conftest import upload

    variant = (
        Path("examples/train.jsonl")
        .read_bytes()
        .splitlines()[0]
        .replace(b"Open your account and choose Order history.", b"Look on your profile page.")
    )
    validation = upload(client, variant)
    response = client.post(JOBS, json={**spec, "validation_dataset": validation})
    assert response.status_code == 422
    assert "overlapping" in response.json()["detail"]

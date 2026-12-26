import json
import os
import time
from dataclasses import replace

import pytest
from conftest import upload
from safetensors.torch import load

from sft.artifacts import verify
from sft.config import TINY, sha
from sft.control import Controller
from sft.db import Job

JOBS = "/v1/fine-tuning/jobs"
BOB = {"Authorization": "Bearer token-b"}


def drive(c, client, url, stop, timeout=150):
    end = time.monotonic() + timeout
    last = ""
    while time.monotonic() < end:
        c.advance(url.split("/")[-1])
        view = client.get(url).json()
        key = (view["status"], view["step"])
        if last != key:
            print("Job", *key, flush=True)
            last = key
        if stop(view):
            return view
        if view["status"] in {"failed", "cancelled", "expired"}:
            raise AssertionError(view)
        time.sleep(0.02 if view["status"] in {"training", "loading"} else 0.08)
    raise TimeoutError(last)


@pytest.mark.integration
@pytest.mark.parametrize("ranks", sorted({1, 2, int(os.getenv("SFT_TEST_RANKS", "2"))}))
def test_real_training_resume_and_download(cfg, client, spec, ranks):
    cfg = replace(cfg, local_world=ranks)
    # Run enough optimizer steps to observe and interrupt training even on fast CPUs.
    rows = [
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": f"Query {i}"},
                    {"role": "assistant", "content": f"Response {i}."},
                ]
            }
        )
        for i in range(64 * ranks)
    ]
    spec["training_dataset"] = upload(client, "\n".join(rows).encode())
    spec["training"]["epochs"] = 2
    c = Controller(cfg)
    estimate = client.post("/v1/fine-tuning/estimates", json=spec).json()
    assert estimate["simulated"] and estimate["tokens"] > 0
    url = JOBS + "/" + client.post(JOBS, json=spec).json()["id"]
    running = drive(c, client, url, lambda v: v["status"] == "training" and v["step"] > 0)
    assert client.post(url + "/pause").status_code == 202
    paused = drive(c, client, url, lambda v: v["status"] == "paused")
    assert paused["step"] >= running["step"] and paused["step"] < 128
    assert paused["billing"]["gpu_seconds"] > 0
    keys = c.store.keys("tenants/alice/jobs/")
    assert sum("/rng_state" in k for k in keys) == ranks
    assert sum(k.endswith("/COMMITTED") for k in keys) == 1
    assert client.get(url, headers=BOB).status_code == 404
    assert client.post(url + "/resume", json={}).status_code == 202
    c = Controller(cfg)
    final = drive(c, client, url, lambda v: v["status"] == "succeeded")
    assert final["step"] == 128
    assert final["billing"]["gpu_seconds"] > paused["billing"]["gpu_seconds"]
    assert final["billing"]["cost_usd_micros"] == 0
    stats = client.get(url + "/metrics").json()
    assert len(stats["ledger"]) == 2
    assert stats["metrics"]["adapter"]["tokens"] == stats["metrics"]["base"]["tokens"] > 0
    ad = "/v1/adapters/" + final["adapter_id"]
    meta = client.get(ad).json()
    data = client.get(ad + "/download").content
    assert sha(data) == meta["sha256"]
    files = verify(data)
    assert json.loads(files["adapter_config.json"])["base_model_name_or_path"] == TINY
    assert all("lora_" in t for t in load(files["adapter_model.safetensors"]))
    for route in (ad, ad + "/download", url + "/metrics"):
        assert client.get(route, headers=BOB).status_code == 404
    assert client.get("/v1/adapters", headers=BOB).json() == []
    assert client.delete(ad, headers=BOB).status_code == 404
    assert c.advance(final["id"])
    assert not c.store.keys("tenants/alice/jobs/")
    # Same initialization, optimizer and data order must reproduce all adapter tensors.
    other = JOBS + "/" + client.post(JOBS, json=spec).json()["id"]
    full = drive(c, client, other, lambda v: v["status"] == "succeeded")
    direct = verify(client.get("/v1/adapters/" + full["adapter_id"] + "/download").content)
    weights = load(files["adapter_model.safetensors"])
    baseline = load(direct["adapter_model.safetensors"])
    import torch

    for name, weight in weights.items():
        torch.testing.assert_close(weight, baseline[name], atol=0, rtol=0)
    assert client.delete(ad).status_code == 204
    assert client.get(ad + "/download").status_code == 404
    with c.db.session() as s:
        assert s.get(Job, final["id"]).cleaned

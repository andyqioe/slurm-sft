"""Explicit, billable acceptance run against an already configured private service."""

import argparse
import json
import os
import time
from pathlib import Path

from sft.artifacts import verify
from sft.cli import Customer
from sft.config import GPUS, QWEN, REVISION, sha
from sft.storage import atomic


def run(customer, args):
    api = customer.api
    (model,) = api.get("/v1/models").raise_for_status().json()
    if (model["id"], model["revision"], model["gpus"], model["test_only"]) != (
        QWEN,
        REVISION,
        GPUS,
        False,
    ):
        raise RuntimeError("Expected the production Qwen 7B profile")
    if args.output.exists():
        raise ValueError("Select a new directory")
    spec = {
        "base_model": QWEN,
        "training_dataset": customer.upload(args.train)["id"],
        "validation_dataset": customer.upload(args.validation)["id"],
        "training": {"epochs": args.epochs},
        "budget": {"max_gpu_hours": args.max_gpu_hours},
    }
    quote = api.post("/v1/fine-tuning/estimates", json=spec).raise_for_status().json()
    print("Estimate", quote, flush=True)
    if not args.submit:
        print("Estimate only. Provide --submit to start a billable allocation.")
        return
    job = (
        api.post("/v1/fine-tuning/jobs", headers={"Idempotency-Key": args.key}, json=spec)
        .raise_for_status()
        .json()
    )
    url = "/v1/fine-tuning/jobs/" + job["id"]
    print("Job", job["id"], flush=True)
    last = None
    requested = False
    resumed = False
    while True:
        info = api.get(url).raise_for_status().json()
        state = info["status"]
        if last != (state, info["step"]):
            last = (state, info["step"])
            print(*last, info["billing"], flush=True)
        if state == "succeeded":
            break
        if state in ("expired", "cancelled", "failed"):
            raise RuntimeError(info)
        if state == "paused":
            if not requested or info["reason"] != "manual" or resumed:
                raise RuntimeError(
                    "Job paused. Only this script's own manual pause can auto-resume."
                )
            api.post(url + "/resume", json={}).raise_for_status()
            resumed = True
        elif args.pause and not requested and state == "training" and info["step"] > 0:
            api.post(url + "/pause").raise_for_status()
            requested = True
        time.sleep(3)
    metrics = api.get(url + "/metrics").raise_for_status().json()
    usage = info["billing"]
    assert not usage["simulated"] and usage["rate_usd_micros"] > 0
    assert 0 < usage["gpu_seconds"] <= quote["max_gpu_seconds"]
    assert sum(e["gpu_seconds"] for e in metrics["ledger"]) == usage["gpu_seconds"]
    assert usage["cost_usd_micros"] <= quote["max_usd_micros"]
    data = customer.download(info["adapter_id"])
    files = verify(data)
    manifest = json.loads(files["manifest.json"])
    assert manifest["trainable_parameters"] == 20_185_088
    assert manifest["base_model_revision"] == REVISION and not manifest["test_only"]
    assert set(metrics["metrics"]) >= {"base", "adapter", "loss_delta"}
    args.output.mkdir(mode=0o700, parents=True)
    for name, content in files.items():
        atomic(args.output / name, content)
    print("Verified adapter", info["adapter_id"], sha(data))
    if args.pause and not resumed:
        raise RuntimeError(
            "Training finished before the pause request. Use a larger fixture to exercise recovery."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--max-gpu-hours", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--key", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pause", action="store_true", help="Request a single pause and resume under the same cap"
    )
    parser.add_argument("--submit", action="store_true", help="Submit a real, billable job")
    options = parser.parse_args()
    client = Customer(os.environ["SFT_URL"], os.environ["SFT_TOKEN"])
    with client.api:
        run(client, options)

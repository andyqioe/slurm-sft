"""Run the real HTTP API, CLI, worker and trainer on CPU without touching any production instance."""

import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import httpx

from sft.cli import Customer
from sft.config import QWEN, REVISION, TINY, sha


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run(root, services, ranks, snapshot, archive=None):
    if archive and archive.exists():
        raise FileExistsError(f"Refusing to overwrite {archive}")
    model_id = QWEN if snapshot else TINY
    token = secrets.token_hex(24)
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("SFT_", "AWS_", "HF_", "MLFLOW_"))
    }
    env.update(
        SFT_BACKEND="qwen-cpu" if snapshot else "local",
        SFT_LOCAL_WORLD=str(ranks),
        SFT_ROOT=str(root),
        HF_HUB_OFFLINE="1",
        SFT_TOKEN_HASHES=json.dumps({"demo": sha(token.encode())}),
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        SFT_TOKENS_PER_SECOND="100",
    )
    if services:
        import boto3

        password = os.environ["SFT_TEST_PASSWORD"]
        endpoint = "http://127.0.0.1:17654"
        bucket = "smoke-" + secrets.token_hex(8)
        env.update(
            SFT_DATABASE=f"postgresql+psycopg://sft:{password}@127.0.0.1:15432/sft",
            SFT_S3_ENDPOINT=endpoint,
            SFT_BUCKET=bucket,
            SFT_TEMPORAL="127.0.0.1:17233",
            AWS_DEFAULT_REGION="us-east-1",
            AWS_ACCESS_KEY_ID="testing",
            AWS_SECRET_ACCESS_KEY="testing",
        )
        s3 = boto3.client(
            "s3",
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            region_name="us-east-1",
            endpoint_url=endpoint,
        )
        s3.create_bucket(Bucket=bucket)
    python = sys.executable
    if snapshot:
        from sft.models import verify_weights

        if ranks != 1:
            raise ValueError("The full-model check must run with one process")
        verify_weights(snapshot)
        (root / "models").mkdir()
        (root / "models" / REVISION).symlink_to(snapshot.resolve(), target_is_directory=True)
        print("Verified pinned Qwen 7B model, using the non-billable CPU profile", flush=True)
    else:
        subprocess.run([python, "-m", "sft.cli", "init"], env=env, check=True)
    with ExitStack() as stack:
        sock = stack.enter_context(socket.socket())
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        api = subprocess.Popen(
            [
                python,
                "-m",
                "uvicorn",
                "sft.api:create_app",
                "--factory",
                "--fd",
                str(sock.fileno()),
                "--log-level",
                "warning",
            ],
            env=env,
            pass_fds=[sock.fileno()],
            start_new_session=True,
        )
        stack.callback(stop, api)
        customer = Customer(url, token)
        stack.enter_context(customer.api)
        for _ in range(200):
            try:
                if customer.api.get("/healthz").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError("API did not become ready")
        sock.close()
        # A new local database must be initialized before Temporal can dispatch jobs.
        worker = subprocess.Popen([python, "-m", "sft.worker"], env=env, start_new_session=True)
        stack.callback(stop, worker)
        client = {k: v for k, v in env.items() if not k.startswith(("AWS_", "SFT_"))}
        client.update(SFT_URL=url, SFT_TOKEN=token)

        def cli(*args):
            out = subprocess.check_output([python, "-m", "sft.cli", *args], env=client, text=True)
            return json.loads(out)

        data = [cli("upload", f"examples/{split}.jsonl") for split in ("train", "validation")]
        job = {
            "base_model": model_id,
            "training_dataset": data[0]["id"],
            "validation_dataset": data[1]["id"],
            "training": {"epochs": 1 if snapshot else 2},
            "budget": {"max_gpu_hours": 0.4 if snapshot else 2},
        }
        file = root / "request.json"
        file.write_text(json.dumps(job))
        print("Estimate", cli("estimate", file), flush=True)
        request = cli("submit", file, "--key", secrets.token_hex(10))
        assert request["billing"]["simulated"]
        last = None
        resumed = False
        until = time.monotonic() + (1500 if snapshot else 210)
        while time.monotonic() < until:
            info = (
                customer.api.get("/v1/fine-tuning/jobs/" + request["id"]).raise_for_status().json()
            )
            state = info["status"]
            if last != state:
                print(state, info["step"], flush=True)
                last = state
            if state == "succeeded":
                break
            if snapshot and state == "paused" and not resumed:
                assert info["reason"] == "budget" and info["step"] > 0
                print("Resuming simulated allocation at step", info["step"], flush=True)
                cli("resume", info["id"], "--gpu-hours", "4")
                resumed = True
                continue
            if state in ("failed", "paused", "expired", "cancelled") or worker.poll() is not None:
                for log in root.glob("jobs/demo/*/at_*/local.log"):
                    print(log.read_text()[-2500:], flush=True)
                raise RuntimeError(f"Smoke job did not complete: {info}")
            time.sleep(0.4)
        else:
            raise RuntimeError("Smoke job timed out")
        results = cli("metrics", info["id"])
        print("Results", results, flush=True)
        assert len(results["ledger"]) == 1 + int(resumed)
        assert (
            sum(entry["gpu_seconds"] for entry in results["ledger"])
            == info["billing"]["gpu_seconds"]
        )
        dest = root / "adapter"
        download = cli("adapters", "download", info["adapter_id"], "--output", dest)
        print("Download", download, flush=True)
        assert json.loads((dest / "evaluation.json").read_bytes()) == results["metrics"]
        assert results["metrics"]["base"]["tokens"] == results["metrics"]["adapter"]["tokens"] > 0
        meta = json.loads((dest / "manifest.json").read_bytes())
        assert meta["test_only"] and meta["base_model_id"] == model_id
        if snapshot:
            assert meta["trainable_parameters"] == 20_185_088 and info["step"] == 8
        assert info["billing"]["gpu_seconds"] > 0 and info["billing"]["cost_usd_micros"] == 0
        for _ in range(60):
            if not list((root / "jobs" / "demo").glob("ft_*")):
                break
            time.sleep(0.25)
        assert not list((root / "jobs" / "demo").glob("ft_*"))
        if services:
            contents = s3.list_objects_v2(Bucket=bucket, Prefix="tenants/demo/jobs/")
            assert not contents.get("Contents"), "Recovery objects survived cleanup"
        if archive:
            data = customer.download(info["adapter_id"])
            assert sha(data) == download["sha256"]
            archive.parent.mkdir(parents=True, exist_ok=True)
            with archive.open("xb") as out:
                out.write(data)
            print("Saved test adapter to", archive)
        print("PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--services", action="store_true", help="Use the local compose.test.yaml services"
    )
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Exercise the full, pinned Qwen model on CPU, with a simulated allocation cap",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Keep the verified test-only adapter ZIP at a new path after the smoke run",
    )
    options = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), options.services, options.ranks, options.snapshot, options.archive)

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
from sft.config import TINY, sha


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run(root, services, ranks):
    token = secrets.token_hex(24)
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("SFT_", "AWS_", "HF_", "MLFLOW_"))
    }
    env.update(
        SFT_BACKEND="local",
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
        worker = subprocess.Popen([python, "-m", "sft.worker"], env=env, start_new_session=True)
        stack.callback(stop, worker)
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
        client = {k: v for k, v in env.items() if not k.startswith(("AWS_", "SFT_"))}
        client.update(SFT_URL=url, SFT_TOKEN=token)

        def cli(*args):
            out = subprocess.check_output([python, "-m", "sft.cli", *args], env=client, text=True)
            return json.loads(out)

        data = [cli("upload", f"examples/{split}.jsonl") for split in ("train", "validation")]
        job = {
            "base_model": TINY,
            "training_dataset": data[0]["id"],
            "validation_dataset": data[1]["id"],
            "training": {"epochs": 2},
            "budget": {"max_gpu_hours": 2},
        }
        file = root / "request.json"
        file.write_text(json.dumps(job))
        print("Estimate", cli("estimate", file), flush=True)
        request = cli("submit", file, "--key", secrets.token_hex(10))
        assert request["billing"]["simulated"]
        last = None
        until = time.monotonic() + 210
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
            if state in ("failed", "paused", "expired", "cancelled") or worker.poll() is not None:
                raise RuntimeError(f"Smoke job did not complete: {info}")
            time.sleep(0.4)
        else:
            raise RuntimeError("Smoke job timed out")
        print("Results", cli("metrics", info["id"]), flush=True)
        dest = root / "adapter"
        print("Download", cli("adapters", "download", info["adapter_id"], "--output", dest))
        meta = json.loads((dest / "manifest.json").read_bytes())
        assert meta["test_only"] and meta["base_model_id"] == TINY
        assert info["billing"]["gpu_seconds"] > 0 and info["billing"]["cost_usd_micros"] == 0
        for _ in range(60):
            if not list((root / "jobs" / "demo").glob("ft_*")):
                break
            time.sleep(0.25)
        assert not list((root / "jobs" / "demo").glob("ft_*"))
        print("PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--services", action="store_true", help="Use the local compose.test.yaml services"
    )
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4, 8), default=1)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), options.services, options.ranks)

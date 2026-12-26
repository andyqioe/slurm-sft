"""Customer CLI. Hub credentials are read by the explicit publish command only."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import httpx

from sft.artifacts import verify
from sft.config import ARTIFACT_FILES, MAX_UPLOAD, QWEN, REVISION, Settings, sha
from sft.storage import atomic


def publish(data, repo, api=None):
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo)
    if repo.count("/") != 1:
        raise ValueError("Use owner/model-name")
    files = verify(data)
    manifest = json.loads(files["manifest.json"])
    if (
        manifest["test_only"]
        or manifest["base_model_id"] != QWEN
        or manifest["base_model_revision"] != REVISION
    ):
        raise ValueError("Publish requires a verified Qwen production adapter")
    api = api or HfApi(token=True, endpoint="https://huggingface.co")
    info = api.model_info(repo, revision="main")
    if info.private is not True or info.id != repo or not info.sha:
        raise ValueError("An existing private model repository with a main commit is required")
    if info.siblings is None or any(f.rfilename != ".gitattributes" for f in info.siblings):
        raise ValueError("Refusing to overwrite or mix artifacts in an occupied repository")
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=files[name])
        for name in ARTIFACT_FILES
    ]
    commit = api.create_commit(
        repo_id=repo,
        repo_type="model",
        revision="main",
        parent_commit=info.sha,
        operations=operations,
        commit_message="Publish verified Qwen LoRA adapter",
    )
    final = api.model_info(repo, revision=commit.oid)
    if not final.private or final.sha != commit.oid:
        raise RuntimeError("Check Hub visibility and commit immediately")
    return {"url": f"https://huggingface.co/{repo}/tree/{commit.oid}", "revision": commit.oid}


def check_url(url):
    target = httpx.URL(url)
    if target.scheme != "https" and not (
        target.scheme == "http" and target.host in {"localhost", "127.0.0.1", "::1"}
    ):
        raise ValueError("Use an HTTPS endpoint or loopback HTTP")
    return url


class Customer:
    def __init__(self, url, token):
        self.api = httpx.Client(
            base_url=check_url(url),
            headers={"Authorization": "Bearer " + token},
            timeout=300,
            follow_redirects=False,
        )

    def upload(self, file):
        if not 0 < file.stat().st_size <= MAX_UPLOAD:
            raise ValueError("Supply a nonempty JSONL file of up to 64 MiB")
        ds = self.api.post("/v1/datasets").raise_for_status().json()
        url = ds["upload_url"]
        if url == f"/v1/datasets/{ds['id']}/content":
            self.api.put(url, content=file.read_bytes()).raise_for_status()
        else:
            httpx.put(
                check_url(url), content=file.read_bytes(), headers=ds["headers"], timeout=300
            ).raise_for_status()
        return self.api.post(f"/v1/datasets/{ds['id']}/complete").raise_for_status().json()

    def download(self, adapter_id):
        if not re.fullmatch("ad_[a-f0-9]{32}", adapter_id):
            raise ValueError("Invalid adapter ID")
        route = "/v1/adapters/" + adapter_id
        expected = self.api.get(route).raise_for_status().json()["sha256"]
        response = self.api.get(route + "/download").raise_for_status()
        if response.headers["content-type"].startswith("application/json"):
            # Never forward the service bearer token to the object store.
            response = httpx.get(check_url(response.json()["url"]), timeout=300).raise_for_status()
        if sha(response.content) != expected:
            raise ValueError("Archive checksum mismatch")
        verify(response.content)
        return response.content


def dispatch(args):
    if args.action == "init":
        from sft.db import Database
        from sft.models import provision

        cfg = Settings.env()
        Database(cfg).create()
        provision(cfg)
        return {"base_model": cfg.model, "revision": cfg.revision, "directory": str(cfg.model_path)}
    if args.action == "token":
        import secrets

        token = secrets.token_urlsafe(32)
        return {"token": token, "sha256": sha(token.encode())}
    if not os.getenv("SFT_TOKEN"):
        raise ValueError("Set SFT_TOKEN in the client environment")
    customer = Customer(os.getenv("SFT_URL", "http://127.0.0.1:9000"), os.environ["SFT_TOKEN"])
    jobs = "/v1/fine-tuning/jobs"
    with customer.api as api:
        if args.action == "upload":
            return customer.upload(args.path)
        if args.action in ("submit", "estimate"):
            spec = json.loads(args.path.read_text())
            if args.action == "estimate":
                return api.post("/v1/fine-tuning/estimates", json=spec).raise_for_status().json()
            return (
                api.post(jobs, json=spec, headers={"Idempotency-Key": args.key})
                .raise_for_status()
                .json()
            )
        if args.action == "models":
            return api.get("/v1/models").raise_for_status().json()
        if args.action == "adapters":
            if args.cmd == "list":
                return api.get("/v1/adapters").raise_for_status().json()
            data = customer.download(args.id)
            if args.cmd == "publish":
                return publish(data, args.repo)
            args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
            for name, body in verify(data).items():
                atomic(args.output / name, body)
            return {"path": str(args.output), "sha256": sha(data)}
        if not re.fullmatch("ft_[a-f0-9]{32}", args.id):
            raise ValueError("Invalid job ID")
        route = jobs + "/" + args.id
        if args.action in {"status", "metrics"}:
            return (
                api.get(route + ("/metrics" if args.action == "metrics" else ""))
                .raise_for_status()
                .json()
            )
        payload = {}
        if args.action == "resume" and args.gpu_hours:
            payload = {"budget": {"max_gpu_hours": args.gpu_hours}}
        return api.post(route + "/" + args.action, json=payload).raise_for_status().json()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="sft", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ["init", "token", "models"]:
        commands.add_parser(name)
    for name in ["upload", "submit", "estimate"]:
        sub = commands.add_parser(name)
        sub.add_argument("path", type=Path)
        if name == "submit":
            sub.add_argument("--key", required=True, help="Unique idempotency key for this job")
    for name in ["status", "metrics", "pause", "cancel", "resume"]:
        sub = commands.add_parser(name)
        sub.add_argument("id")
        if name == "resume":
            sub.add_argument("--gpu-hours", help="New total cap, not an increment")
    adapters = commands.add_parser("adapters").add_subparsers(dest="cmd", required=True)
    adapters.add_parser("list")
    download = adapters.add_parser("download")
    download.add_argument("id")
    download.add_argument("--output", required=True, type=Path)
    pub = adapters.add_parser("publish")
    pub.add_argument("id")
    pub.add_argument("--repo", required=True)
    try:
        result = dispatch(parser.parse_args())
    except httpx.HTTPStatusError as e:
        message = (
            e.response.json().get("detail")
            if e.response.headers.get("content-type", "").startswith("application/json")
            else None
        )
        sys.exit(f"HTTP {e.response.status_code}: {message or 'Request failed'}")
    except httpx.HTTPError:
        sys.exit("Service or object store unreachable")
    except ValueError as e:
        sys.exit(str(e))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

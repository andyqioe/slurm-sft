"""Private, tenant-prefixed storage. Callers supply server-generated object keys."""

import json
import os
import tempfile
from pathlib import Path

from sft.config import canonical


def atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def write_json(path, data):
    atomic(path, canonical(data))


def read_json(path, default=None):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return default


class Store:
    def __init__(self, directory: str, bucket="", endpoint=""):
        self.root = Path(directory)
        self.bucket = bucket
        if bucket:
            import boto3
            from botocore.config import Config

            self.s3 = boto3.client(
                "s3", endpoint_url=endpoint or None, config=Config(signature_version="s3v4")
            )

    def put(self, key, data):
        if self.bucket:
            self.s3.put_object(
                Bucket=self.bucket, Key=key, Body=data, ServerSideEncryption="AES256"
            )
        else:
            atomic(self.root / key, data)

    def get(self, key, limit=None):
        if not self.bucket:
            path = self.root / key
            if limit and path.stat().st_size > limit:
                raise ValueError("Object too large")
            return path.read_bytes()
        try:
            r = self.s3.get_object(Bucket=self.bucket, Key=key)
        except self.s3.exceptions.NoSuchKey as exc:
            raise FileNotFoundError(key) from exc
        body = r["Body"]
        try:
            if limit and r["ContentLength"] > limit:
                raise ValueError("Object too large")
            return body.read()
        finally:
            body.close()

    def keys(self, prefix):
        if self.bucket:
            pages = self.s3.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=prefix
            )
            return [o["Key"] for page in pages for o in page.get("Contents", [])]
        return [
            str(p.relative_to(self.root)) for p in (self.root / prefix).rglob("*") if p.is_file()
        ]

    def delete(self, key):
        if self.bucket:
            self.s3.delete_object(Bucket=self.bucket, Key=key)
        else:
            (self.root / key).unlink(missing_ok=True)

    def clear(self, prefix):
        if not prefix.endswith("/"):
            raise ValueError("Prefix must end at a directory boundary")
        for k in self.keys(prefix):
            self.delete(k)

    def url(self, key, upload=False):
        params = {"Bucket": self.bucket, "Key": key}
        if upload:
            params["ServerSideEncryption"] = "AES256"
        return self.s3.generate_presigned_url(
            "put_object" if upload else "get_object", Params=params, ExpiresIn=300
        )

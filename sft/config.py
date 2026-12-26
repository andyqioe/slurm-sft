from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

QWEN = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
TINY = "local/tiny-qwen2"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
GPUS = 8
PAUSE_TTL = 7 * 86400
MAX_UPLOAD = 64 * 1024 * 1024
GUARD = 120
MIN_SECONDS = GUARD + 60
ARTIFACT_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "manifest.json",
    "evaluation.json",
    "README.md",
    "checksums.sha256",
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Adapter(Strict):
    type: str = Field(default="lora", pattern="^lora$")
    rank: int = Field(default=32, ge=1, le=64, strict=True)
    alpha: int = Field(default=64, ge=1, le=256, strict=True)
    dropout: float = Field(default=0.05, ge=0, le=0.3)


class Training(Strict):
    epochs: int = Field(default=3, ge=1, le=20, strict=True)
    learning_rate: float = Field(default=0.0002, gt=0, le=0.01)
    max_sequence_length: int = Field(default=4096, ge=64, le=4096, strict=True)


class Budget(Strict):
    max_gpu_hours: Decimal = Field(gt=0, le=100000, decimal_places=6)

    @property
    def seconds(self) -> int:
        return int(self.max_gpu_hours * 3600)


class JobSpec(Strict):
    base_model: str
    training_dataset: str = Field(pattern=r"^ds_[a-f0-9]{32}$")
    validation_dataset: str = Field(pattern=r"^ds_[a-f0-9]{32}$")
    adapter: Adapter = Field(default_factory=Adapter)
    training: Training = Field(default_factory=Training)
    budget: Budget


class Resume(Strict):
    budget: Budget | None = None


@dataclass(frozen=True)
class Settings:
    root: Path
    database: str = field(repr=False)
    tokens: dict[str, str] = field(repr=False)
    backend: str = "slurm"
    bucket: str = ""
    endpoint: str = ""
    partition: str = "h100"
    gpu_price_micros: int = 0
    tokens_per_second: int = 0
    local_world: int = 1
    temporal: str = ""
    wall_minutes: int = 1440
    checkpoint_seconds: int = 900

    @property
    def local(self):
        return self.backend in ("local", "qwen-cpu")

    @property
    def tiny(self):
        return self.backend == "local"

    @property
    def model(self):
        return TINY if self.tiny else QWEN

    @property
    def revision(self):
        return "tiny-v1" if self.tiny else REVISION

    @property
    def catalog(self):
        # Export rights are attached to an exact model revision and service profile.
        if self.tiny:
            license_id, license_url = None, None
        elif (self.model, self.revision) == (QWEN, REVISION):
            license_id = "apache-2.0"
            license_url = f"https://huggingface.co/{QWEN}/blob/{REVISION}/LICENSE"
        else:
            raise ValueError("Model revision has no export policy")
        return {
            "id": self.model,
            "revision": self.revision,
            "license": license_id,
            "license_url": license_url,
            "test_only": self.local,
            "exports": {
                "adapter_download": True,
                "private_hub": not self.local,
                "full_weights": False,
            },
            "adapter": "lora",
            "target_modules": TARGETS,
            "gpus": GPUS,
            "max_length": 4096,
            "rate_usd_micros_per_gpu_hour": self.gpu_price_micros,
        }

    @property
    def model_path(self):
        return self.root / "models" / self.revision

    @property
    def storage(self):
        return {
            "directory": str(self.root / "objects"),
            "bucket": self.bucket,
            "endpoint": self.endpoint,
        }

    def __post_init__(self):
        if self.backend not in ("local", "qwen-cpu", "slurm") or not self.root.is_absolute():
            raise ValueError("Use an absolute SFT_ROOT and local, qwen-cpu or slurm backend")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.partition):
            raise ValueError("Invalid Slurm partition")
        if self.local_world not in (1, 2, 4, 8) or not 3 <= self.wall_minutes <= 10080:
            raise ValueError("Invalid worker count or wall time")
        if self.gpu_price_micros > 10**12:
            raise ValueError("GPU price outside supported range")
        if self.gpu_price_micros < 0 or self.tokens_per_second < 0 or self.checkpoint_seconds < 1:
            raise ValueError("Invalid price, throughput or checkpoint interval")
        if self.backend == "qwen-cpu" and self.local_world != 1:
            raise ValueError("The full-model CPU smoke test requires one rank")
        if self.local and self.gpu_price_micros:
            raise ValueError("Local smoke tests must be free")
        if not self.local and (
            not self.database.startswith("postgresql+psycopg://")
            or not self.bucket
            or not self.temporal
            or not self.gpu_price_micros
        ):
            raise ValueError(
                "Slurm requires PostgreSQL, S3, Temporal and an explicit GPU-hour price"
            )
        if len(set(self.tokens.values())) != len(self.tokens):
            raise ValueError("Tenant credentials must be unique")
        for tenant, digest in self.tokens.items():
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", tenant) or not re.fullmatch(
                "[a-f0-9]{64}", digest
            ):
                raise ValueError("Use tenant names mapped to lowercase SHA-256 token digests")

    @classmethod
    def env(cls):
        e = os.environ
        root = Path(e.get("SFT_ROOT", "./var")).resolve()
        return cls(
            root=root,
            database=e.get("SFT_DATABASE", f"sqlite:///{root}/service.sqlite"),
            tokens=json.loads(e.get("SFT_TOKEN_HASHES", "{}")),
            backend=e.get("SFT_BACKEND", "slurm"),
            bucket=e.get("SFT_BUCKET", ""),
            endpoint=e.get("SFT_S3_ENDPOINT", ""),
            partition=e.get("SFT_PARTITION", "h100"),
            gpu_price_micros=int(e.get("SFT_GPU_PRICE_MICROS", "0")),
            tokens_per_second=int(e.get("SFT_TOKENS_PER_SECOND", "0")),
            local_world=int(e.get("SFT_LOCAL_WORLD", "1")),
            temporal=e.get("SFT_TEMPORAL", ""),
            wall_minutes=int(e.get("SFT_WALL_MINUTES", "1440")),
            checkpoint_seconds=int(e.get("SFT_CHECKPOINT_SECONDS", "900")),
        )

"""Publish recovery checkpoints only after all ranks have saved their RNG state."""

import json
import shutil
from pathlib import Path

from sft.config import canonical, sha
from sft.storage import Store, atomic


def required(world):
    rng = ["rng_state.pth"] if world == 1 else [f"rng_state_{i}.pth" for i in range(world)]
    return [
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        *rng,
    ]


class Checkpoints:
    def __init__(self, spec):
        self.store = Store(**spec["storage"])
        self.root = spec["prefix"] + "/checkpoints/"
        self.fingerprint = spec["fingerprint"]
        self.attempt = spec["attempt"]
        self.files = required(spec["world"])

    def committed(self):
        return sorted(
            (
                k.removesuffix("COMMITTED")
                for k in self.store.keys(self.root)
                if k.endswith("/COMMITTED")
            ),
            reverse=True,
        )

    def commit(self, folder: Path, step: int):
        prefix = f"{self.root}{step:012d}-{self.attempt}/"
        hashes = {}
        for name in self.files:
            data = (folder / name).read_bytes()
            if not data:
                raise ValueError(f"Empty checkpoint file: {name}")
            self.store.put(prefix + name, data)
            hashes[name] = sha(data)
        manifest = canonical(dict(step=step, fingerprint=self.fingerprint, files=hashes))
        self.store.put(prefix + "manifest.json", manifest)
        self.store.put(prefix + "COMMITTED", sha(manifest).encode())
        for old in self.committed()[3:]:
            self.store.clear(old)
        return prefix

    def restore(self, root: Path):
        checkpoints = self.committed()
        for prefix in checkpoints:
            dest = root / "restore"
            try:
                raw = self.store.get(prefix + "manifest.json")
                if sha(raw).encode() != self.store.get(prefix + "COMMITTED"):
                    raise ValueError("Incomplete checkpoint")
                manifest = json.loads(raw)
                if manifest["fingerprint"] != self.fingerprint:
                    raise RuntimeError("Training inputs or topology changed")
                for name in self.files:
                    data = self.store.get(prefix + name)
                    if sha(data) != manifest["files"][name]:
                        raise ValueError("Bad checksum")
                    atomic(dest / name, data)
                if (
                    json.loads((dest / "trainer_state.json").read_bytes())["global_step"]
                    != manifest["step"]
                ):
                    raise ValueError("Step mismatch")
                return dest
            except (KeyError, TypeError, ValueError, FileNotFoundError):
                shutil.rmtree(dest, ignore_errors=True)
        if checkpoints:
            raise RuntimeError("No intact recovery checkpoint")
        return None

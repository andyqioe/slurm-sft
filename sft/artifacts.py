"""The customer boundary only accepts a fixed, hash-checked set of portable files."""

import io
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from sft.config import ARTIFACT_FILES, QWEN, REVISION, TARGETS, TINY, sha
from sft.storage import atomic, write_json


def export(model, path: Path, spec: dict, scores: dict, params: int):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    config = json.loads((path / "adapter_config.json").read_bytes())
    config.update(
        base_model_name_or_path=spec["model"], revision=spec["revision"], inference_mode=True
    )
    write_json(path / "adapter_config.json", config)
    write_json(path / "evaluation.json", scores)
    write_json(
        path / "manifest.json",
        {
            "format": "peft-lora-v1",
            "base_model_id": spec["model"],
            "base_model_revision": spec["revision"],
            "trainable_parameters": params,
            "test_only": spec["local"],
            "versions": spec["versions"],
            "weights_sha256": sha((path / "adapter_model.safetensors").read_bytes()),
        },
    )
    model_id = spec["model"]
    revision = spec["revision"]
    notice = (
        "**Test artifact.** This adapter exercises the training pipeline on CPU. "
        "It is for compatibility checks only.\n\n"
        if spec["local"]
        else ""
    )
    card = f"""---
base_model: {model_id}
library_name: peft
pipeline_tag: text-generation
tags: [lora, peft]
---
# LoRA adapter for {model_id}

{notice}Use Transformers and PEFT with the pinned base model and tokenizer at revision
`{revision}`. See manifest.json for the training runtime and evaluation.json
for validation metrics. This package contains adapter weights only.
Respect the base model license and your data use obligations.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
base = "{model_id}"
rev = "{revision}"
tokenizer = AutoTokenizer.from_pretrained(base, revision=rev)
model = AutoModelForCausalLM.from_pretrained(base, revision=rev, dtype="auto", device_map="auto")
model.load_adapter("./adapter", adapter_name="customer")
model.set_adapter("customer")
model.eval()
```
"""
    atomic(path / "README.md", card.encode())
    atomic(
        path / "checksums.sha256",
        "".join(f"{sha((path / n).read_bytes())}  {n}\n" for n in ARTIFACT_FILES[:-1]).encode(),
    )


def pack(path: Path):
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_STORED) as z:
        for name in ARTIFACT_FILES:
            z.write(path / name, name)
    return buf.getvalue()


def verify(data: bytes):
    with ZipFile(io.BytesIO(data)) as z:
        if (
            sorted(z.namelist()) != sorted(ARTIFACT_FILES)
            or sum(f.file_size for f in z.infolist()) > 256 * 1024 * 1024
        ):
            raise ValueError("Invalid adapter package")
        files = {name: z.read(name) for name in ARTIFACT_FILES}
    expected = "".join(f"{sha(files[n])}  {n}\n" for n in ARTIFACT_FILES[:-1])
    if files["checksums.sha256"].decode() != expected:
        raise ValueError("Invalid adapter checksums")
    meta = json.loads(files["manifest.json"])
    cfg = json.loads(files["adapter_config.json"])
    if (meta["base_model_id"], meta["base_model_revision"]) not in {
        (QWEN, REVISION),
        (TINY, "tiny-v1"),
    }:
        raise ValueError("Unknown base model")
    if (
        cfg["base_model_name_or_path"] != meta["base_model_id"]
        or cfg["revision"] != meta["base_model_revision"]
        or cfg["peft_type"] != "LORA"
        or set(cfg["target_modules"]) != set(TARGETS)
        or meta["weights_sha256"] != sha(files["adapter_model.safetensors"])
    ):
        raise ValueError("Adapter metadata mismatch")
    return files

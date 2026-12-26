"""Immutable model provisioning. This is the only code that downloads base weights."""

import fcntl
import hashlib
import os
from pathlib import Path

from sft.config import QWEN, REVISION, Settings, sha
from sft.storage import read_json, write_json

# Text-only, token-equivalent to the pinned Qwen2.5 template. Generation markers
# collect the assistant content and <|im_end|>, excluding the assistant prefix.
TEMPLATE = r"""{%- if messages[0]['role'] != 'system' -%}
{{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' -}}
{%- endif -%}
{%- for m in messages -%}
{{- '<|im_start|>' + m['role'] + '\n' -}}
{%- if m['role'] == 'assistant' -%}
{%- generation -%}{{- m['content'] + '<|im_end|>' -}}{%- endgeneration -%}
{%- else -%}
{{- m['content'] + '<|im_end|>' -}}
{%- endif -%}
{{- '\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}"""

PINNED = {
    "config.json": "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
}


def tokenizer(path, tiny=False):
    from transformers import AutoTokenizer

    if not tiny:
        for name, digest in PINNED.items():
            if sha((Path(path) / name).read_bytes()) != digest:
                raise ValueError("Model metadata does not match approved revision")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if not tiny and (tok.eos_token_id, tok.pad_token_id) != (151645, 151643):
        raise ValueError("Unexpected Qwen special tokens")
    return tok


def tiny_model(path):
    """A deterministic two-layer Qwen2 for offline integration tests, never for production."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    vocab = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        *sorted(pre_tokenizers.ByteLevel.alphabet()),
    ]
    backend = Tokenizer(models.BPE({v: i for i, v in enumerate(vocab)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=vocab[0],
        eos_token=vocab[2],
        additional_special_tokens=[vocab[1]],
        chat_template=TEMPLATE,
        model_max_length=4096,
    )
    tok.save_pretrained(path)
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=4096,
            bos_token_id=0,
            pad_token_id=0,
            eos_token_id=2,
        )
    )
    model.save_pretrained(path, safe_serialization=True)


# SHA-256 of the pinned license, generation settings, tensor index and published LFS shards.
WEIGHT_DIGESTS = {
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "generation_config.json": "3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f",
    "model.safetensors.index.json": "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028",
    "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
    "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
    "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
    "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",
}


def verify_weights(path):
    if (path / "model.safetensors").exists():
        # Transformers would prefer this unverified file over the approved sharded snapshot.
        raise ValueError("Unexpected standalone model file")
    for name, digest in WEIGHT_DIGESTS.items():
        if not (path / name).is_file():
            raise ValueError(f"Cannot verify Qwen checksum for missing {name}")
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Qwen checksum mismatch in {name}")


def provision(cfg: Settings):
    cfg.model_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (cfg.model_path.parent / ".provision.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _provision(cfg)


def _provision(cfg):
    from huggingface_hub import snapshot_download

    dest = cfg.model_path
    expected = {"model": cfg.model, "revision": cfg.revision}
    if dest.exists():
        if read_json(dest / "READY.json") != expected:
            raise ValueError("Incomplete model cache")
        tokenizer(dest, cfg.tiny)
        if not cfg.tiny:
            verify_weights(dest)
        return
    # A stable staging path permits the Hub client to resume interrupted downloads.
    stage = dest.with_suffix(".partial")
    if cfg.tiny:
        tiny_model(stage)
    else:
        snapshot_download(
            repo_id=QWEN,
            revision=REVISION,
            local_dir=stage,
            allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"],
        )
        verify_weights(stage)
    tokenizer(stage, cfg.tiny)
    write_json(stage / "READY.json", expected)
    os.rename(stage, dest)

"""Immutable model provisioning. This is the only code that downloads base weights."""

import os
import tempfile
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


def provision(cfg: Settings):
    from huggingface_hub import snapshot_download

    dest = cfg.model_path
    expected = {"model": cfg.model, "revision": cfg.revision}
    if dest.exists():
        if read_json(dest / "READY.json") != expected:
            raise ValueError("Incomplete model cache")
        tokenizer(dest, cfg.local)
        return
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "model"
        if cfg.local:
            tiny_model(stage)
        else:
            snapshot_download(
                repo_id=QWEN,
                revision=REVISION,
                local_dir=stage,
                allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"],
            )
            index = read_json(stage / "model.safetensors.index.json")
            if not all((stage / file).is_file() for file in set(index["weight_map"].values())):
                raise ValueError("Incomplete Qwen model")
        tokenizer(stage, cfg.local)
        write_json(stage / "READY.json", expected)
        os.rename(stage, dest)

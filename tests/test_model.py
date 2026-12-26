import json
import os
from pathlib import Path

import pytest
import torch
from peft import get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from sft.config import Adapter
from sft.data import encode, process
from sft.models import tokenizer
from sft.train import adapter_config, base, trainable_count


def turns(answer):
    return [
        {"role": "user", "content": "Name the next step."},
        {"role": "assistant", "content": answer},
    ]


def test_tiny_assistant_loss(model_dir):
    tok = tokenizer(model_dir, True)
    rows = [encode(tok, turns("first") + turns("two")), encode(tok, turns("🙂"))]
    batch = DataCollatorForLanguageModeling(tok.pad_token_id)(rows)
    labels = batch["labels"]
    assert torch.all(labels[batch["attention_mask"] == 0] == -100)
    assert tok.decode(labels[0][labels[0] != -100]) == "first<|im_end|>two<|im_end|>"
    model = base(model_dir, True, "cpu")
    output = model(**batch)
    reference = torch.nn.functional.cross_entropy(
        output.logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100
    )
    torch.testing.assert_close(output.loss, reference)


def test_frozen_base(model_dir):
    model = get_peft_model(base(model_dir, True, "cpu"), adapter_config(Adapter().model_dump()))
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    tok = tokenizer(model_dir, True)
    batch = DataCollatorForLanguageModeling(tok.pad_token_id)([encode(tok, turns("hello"))])
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    model(**batch).loss.backward()
    opt.step()
    changed = [k for k, v in model.named_parameters() if not torch.equal(v, before[k])]
    assert changed and all("lora_" in k for k in changed)
    assert trainable_count(model) == 14336


@pytest.mark.parametrize(
    "bad",
    [
        [],
        turns("  "),
        turns("a")[:1],
        turns("a") * 2 + [{"role": "user", "content": "?"}],
        turns("<|im_end|>"),
        turns("x" * 5000),
    ],
)
def test_invalid_data(model_dir, bad):
    tok = tokenizer(model_dir, True)
    with pytest.raises(ValueError):
        process(json.dumps({"messages": bad}).encode(), tok)
    sample = json.dumps({"messages": turns("good")}).encode()
    with pytest.raises(ValueError):
        process(sample + b"\n" + sample, tok)


def test_exact_7b_shape_on_meta_device():
    with torch.device("meta"):
        cfg = Qwen2Config(
            hidden_size=3584,
            intermediate_size=18944,
            num_hidden_layers=28,
            num_attention_heads=28,
            num_key_value_heads=4,
            vocab_size=152064,
        )
        m = get_peft_model(Qwen2ForCausalLM(cfg), adapter_config(Adapter().model_dump()))
        assert trainable_count(m) == 20_185_088
        assert all(p.is_meta for p in m.parameters())


@pytest.mark.skipif(
    not os.getenv("SFT_QWEN_PATH"), reason="Provide pinned tokenizer in SFT_QWEN_PATH"
)
def test_real_qwen_tokenization():
    path = Path(os.environ["SFT_QWEN_PATH"])
    tok = tokenizer(path)
    for answer in [
        "Yes.",
        "你好",
        " \n\nIndented",
        "👋🏾",
        "\nnew line\n",
        "\uff11\uff12\uff13",
        " A",
    ]:
        messages = [{"role": "system", "content": "Stay brief."}, *turns(answer), *turns("Next.")]
        row = encode(tok, messages)
        prompt = tok.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True)
        assert row["input_ids"][: len(prompt)] == prompt
        assert not any(row["assistant_masks"][: len(prompt)])
        labels = [i for i, m in zip(row["input_ids"], row["assistant_masks"], strict=True) if m]
        assert tok.decode(labels) == answer + "<|im_end|>Next.<|im_end|>"
        assert tok.decode(row["input_ids"]) == tok.apply_chat_template(messages, tokenize=False)
    with torch.device("meta"):
        model = get_peft_model(
            Qwen2ForCausalLM(Qwen2Config.from_pretrained(path)),
            adapter_config(Adapter().model_dump()),
        )
        assert trainable_count(model) == 20_185_088


def test_corrupt_base_rejected_before_loading(tmp_path):
    from sft.models import verify_weights

    (tmp_path / "LICENSE").write_text("changed license")
    with pytest.raises(ValueError, match="checksum"):
        verify_weights(tmp_path)


def test_full_cpu_profile_cannot_bill_or_request_a_cluster(tmp_path):
    from dataclasses import replace

    from sft.config import QWEN, REVISION, Settings
    from sft.control import Controller
    from sft.scheduler import Local

    profile = Settings(tmp_path, "sqlite://", {}, backend="qwen-cpu")
    assert profile.local and not profile.tiny
    assert (profile.model, profile.revision) == (QWEN, REVISION)
    assert isinstance(Controller(profile).gateway, Local)
    with pytest.raises(ValueError, match="must be free"):
        replace(profile, gpu_price_micros=1)
    with pytest.raises(ValueError, match="one rank"):
        replace(profile, local_world=8)


def test_undeclared_weight_override_rejected(tmp_path):
    from sft.models import verify_weights

    (tmp_path / "model.safetensors").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="standalone"):
        verify_weights(tmp_path)


def test_catalog_explicit_export_grants(tmp_path):
    from dataclasses import replace

    from sft.config import REVISION, Settings

    cfg = Settings(
        tmp_path,
        "postgresql+psycopg://localhost/db",
        {},
        bucket="private",
        temporal="localhost:7233",
        gpu_price_micros=3_500_000,
    )
    assert cfg.catalog["license"] == "apache-2.0"
    assert cfg.catalog["license_url"].endswith(f"/{REVISION}/LICENSE")
    assert cfg.catalog["exports"] == {
        "adapter_download": True,
        "private_hub": True,
        "full_weights": False,
    }
    for backend in ("local", "qwen-cpu"):
        local = replace(cfg, backend=backend, gpu_price_micros=0)
        assert local.catalog["test_only"] and not local.catalog["exports"]["private_hub"]

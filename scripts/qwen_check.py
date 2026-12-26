"""One real 7B CPU optimizer step and clean adapter reload with bounded memory.

This test loads the approved snapshot twice, sequentially. It never submits an
allocation or publishes anything. Use slow local SSD-backed memory mapping if needed.
"""

import argparse
import gc
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from datasets import Dataset
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from sft.artifacts import export, pack, verify
from sft.config import QWEN, REVISION, Adapter
from sft.control import runtime_versions
from sft.data import encode
from sft.models import tokenizer
from sft.train import adapter_config, base, trainable_count


def step(path, tok, root, row):
    opts = SFTConfig(
        output_dir=str(root / "work"),
        max_steps=1,
        use_cpu=True,
        bf16=True,
        fp16=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=0.0002,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=42,
        data_seed=42,
        assistant_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        save_strategy="no",
        logging_steps=1,
        optim="adamw_torch",
        disable_tqdm=True,
        dataloader_pin_memory=False,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=base(path, False, "cpu"),
        args=opts,
        peft_config=adapter_config(Adapter().model_dump()),
        processing_class=tok,
        train_dataset=Dataset.from_list([row]),
    )
    params = trainable_count(trainer.model)
    assert params == 20_185_088
    print("trainable parameters", params, flush=True)
    result = trainer.train()
    assert math.isfinite(result.training_loss)
    model = trainer.model.eval()
    assert any(
        bool(torch.count_nonzero(p).item()) for k, p in model.named_parameters() if ".lora_B." in k
    )
    ids = torch.tensor([row["input_ids"]])
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False).logits[0, -1].float().clone()
    spec = {"model": QWEN, "revision": REVISION, "versions": runtime_versions(), "local": False}
    export(model, root / "adapter", spec, {"smoke_loss": result.training_loss}, params)
    print("saved optimizer step, loss", result.training_loss, flush=True)
    return out


def check(path):
    set_seed(42)
    tok = tokenizer(path)
    row = encode(
        tok, [{"role": "user", "content": "2 + 2?"}, {"role": "assistant", "content": "4"}]
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        before = step(path, tok, root, row)
        gc.collect()
        files = verify(pack(root / "adapter"))
        print("adapter bytes", len(files["adapter_model.safetensors"]), flush=True)
        clean = base(path, False, "cpu")
        clean.load_adapter(str(root / "adapter"), adapter_name="customer")
        clean.set_adapter("customer")
        clean.eval()
        with torch.no_grad():
            after = (
                clean(input_ids=torch.tensor([row["input_ids"]]), use_cache=False)
                .logits[0, -1]
                .float()
            )
        torch.testing.assert_close(before, after, atol=0.05, rtol=0.05)
        print(
            json.dumps({"max_logit_delta": (before - after).abs().max().item(), "reload": "passed"})
        )


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    check(parser.parse_args().snapshot)

"""One process per device, started using torchrun. The API never imports this module."""

import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from datasets import Dataset
from peft import LoraConfig, TaskType, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

from sft.artifacts import export
from sft.checkpoints import Checkpoints
from sft.config import GPUS, GUARD, TARGETS, TINY, sha
from sft.models import tokenizer
from sft.storage import read_json, write_json


def barrier():
    if dist.is_initialized():
        dist.barrier()


def base(path, tiny, device):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32 if tiny else torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    return model.to(device)


def adapter_config(opts):
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=opts["rank"],
        lora_alpha=opts["alpha"],
        lora_dropout=opts["dropout"],
        target_modules=list(TARGETS),
        bias="none",
    )


def trainable_count(model):
    trainable = [(k, v) for k, v in model.named_parameters() if v.requires_grad]
    if not trainable or any(".lora_" not in k for k, _ in trainable):
        raise RuntimeError("Expected only LoRA parameters to be trainable")
    return sum(p.numel() for _, p in trainable)


class AdapterTrainer(SFTTrainer):
    def _load_optimizer_and_scheduler(self, checkpoint):
        # Transformers 4.57 maps distributed optimizer state to args.device.
        # PyTorch accepts 'cpu' but cannot deserialize to an indexed 'cpu:0'.
        if not (checkpoint and self.args.use_cpu and self.args.world_size > 1):
            return super()._load_optimizer_and_scheduler(checkpoint)
        for component, filename in [
            (self.optimizer, "optimizer.pt"),
            (self.lr_scheduler, "scheduler.pt"),
        ]:
            state = torch.load(Path(checkpoint) / filename, map_location="cpu", weights_only=True)
            component.load_state_dict(state)


class Persistence(TrainerCallback):
    def __init__(self, path, spec, deadline, device):
        self.path = path
        self.spec = spec
        self.deadline = deadline
        self.device = device
        self.primary = int(os.environ.get("RANK", "0")) == 0
        self.ckpts = Checkpoints(spec) if self.primary else None
        self.last = time.monotonic()
        self.stop = ""
        self.step = 0

    def progress(self, status, **kw):
        if self.primary:
            write_json(self.path / "progress.json", dict(status=status, step=self.step, **kw))

    def check(self, allow_periodic=False):
        # All ranks must take identical control flow at optimizer boundaries.
        flag = torch.zeros(1, dtype=torch.int, device=self.device)
        if self.primary:
            request = read_json(self.path / "control.json", {})
            if request.get("action") == "cancel":
                flag[0] = 4
            elif request.get("action") == "pause":
                flag[0] = 3
            elif time.time() >= self.deadline:
                flag[0] = 2
            elif allow_periodic and time.monotonic() - self.last >= self.spec["checkpoint_seconds"]:
                flag[0] = 1
        if dist.is_initialized():
            dist.broadcast(flag, 0)
        code = flag.item()
        self.stop = {2: "budget", 3: "manual", 4: "cancel"}.get(code, "")
        return code

    def on_step_end(self, args, state, control, **kwargs):
        self.step = state.global_step
        code = self.check(True)
        control.should_save = code in (1, 2, 3) or (code != 4 and self.step == state.max_steps)
        if self.stop:
            control.should_training_stop = True
        self.progress(
            "checkpointing" if control.should_save else "training", total_steps=state.max_steps
        )
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.primary and logs and "loss" in logs:
            self.progress("training", total_steps=state.max_steps, loss=float(logs["loss"]))

    def on_save(self, args, state, control, **kwargs):
        barrier()
        if self.primary:
            self.ckpts.commit(
                Path(args.output_dir) / f"checkpoint-{state.global_step}", state.global_step
            )
        barrier()
        self.last = time.monotonic()
        return control


@torch.inference_mode()
def evaluate(model, validation, device, callback, world, rank):
    """Sum held-out assistant NLL and token count without padding the last group."""
    model.eval()
    metrics = {}
    for name in ("base", "adapter"):
        from contextlib import nullcontext

        with model.disable_adapter() if name == "base" else nullcontext():
            totals = torch.zeros(3, dtype=torch.float64, device=device)
            for start in range(0, len(validation), world):
                if callback.check() >= 2:
                    return {}
                i = start + rank
                if i >= len(validation):
                    continue
                row = validation[i]
                ids = torch.tensor(row["input_ids"], device=device).unsqueeze(0)
                mask = torch.tensor(row["assistant_masks"], device=device, dtype=torch.bool)[1:]
                logits = model(input_ids=ids, use_cache=False).logits[0, :-1][mask].float()
                labels = ids[0, 1:][mask]
                totals[0] += torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
                totals[1] += len(labels)
                totals[2] += (logits.argmax(-1) == labels).sum()
            if dist.is_initialized():
                dist.all_reduce(totals)
            nll, n, correct = totals.tolist()
            loss = nll / n
            if not math.isfinite(loss):
                raise ValueError("Non-finite validation loss")
            metrics[name] = {
                "loss": loss,
                "perplexity": math.exp(loss),
                "tokens": int(n),
                "token_accuracy": correct / n,
            }
    metrics["loss_delta"] = metrics["adapter"]["loss"] - metrics["base"]["loss"]
    return metrics


@torch.inference_mode()
def reload_check(model, tok, path, spec, device):
    """Check customer-facing Transformers loading against the in-memory adapter."""
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Give a short greeting."}],
        tokenize=True,
        add_generation_prompt=True,
    )
    ids = torch.tensor([prompt], device=device)
    before = model.eval()(input_ids=ids, use_cache=False).logits[:, -1].float()
    clean = base(spec["model_path"], spec["model"] == TINY, device)
    clean.load_adapter(str(path), adapter_name="customer")
    clean.set_adapter("customer")
    clean.eval()
    after = clean(input_ids=ids, use_cache=False).logits[:, -1].float()
    tol = 1e-5 if spec["model"] == TINY else 0.05
    torch.testing.assert_close(before, after, atol=tol, rtol=tol)
    generated = clean.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=4,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
    )
    if generated.shape[1] <= len(prompt):
        raise ValueError("Generation failed")


def run(path):
    spec = read_json(path / "run.json")
    local = spec["local"]
    tiny = spec["model"] == TINY
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    init_time = read_json(path / "launched.json", {}).get("start", time.time())
    end = int(os.environ.get("SLURM_JOB_END_TIME") or (init_time + spec["wall_seconds"]))
    if world != spec["world"] or (
        not local
        and (
            world != GPUS
            or torch.cuda.device_count() != GPUS
            or not os.environ.get("SLURM_JOB_ID")
            or not os.environ.get("SLURM_JOB_END_TIME")
        )
    ):
        raise RuntimeError("Expected the configured single-node Slurm allocation")
    device = torch.device("cpu" if local else f"cuda:{int(os.environ['LOCAL_RANK'])}")
    if not local:
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 required")
    if world > 1:
        dist.init_process_group("gloo" if local else "nccl")
    set_seed(42)
    cb = Persistence(path, spec, end - GUARD, device)
    if rank == 0:
        cb.progress("loading")
        resumed = cb.ckpts.restore(path)
        if not resumed and spec.get("require_checkpoint"):
            raise RuntimeError("Required checkpoint is missing")
        write_json(path / "resume.json", {"resume": resumed is not None})
    barrier()
    resume = path / "restore" if read_json(path / "resume.json")["resume"] else None
    if resume:
        cb.step = read_json(resume / "trainer_state.json")["global_step"]
    scores = {}
    if cb.check() < 2:
        mpath = Path(spec["model_path"])
        tok = tokenizer(mpath, tiny)
        inputs = {}
        for split, digest in spec["hashes"].items():
            data = (path.parent / "input" / f"{split}.jsonl").read_bytes()
            if sha(data) != digest:
                raise ValueError("Dataset checksum failed")
            inputs[split] = Dataset.from_list([json.loads(line) for line in data.splitlines()])
        options = spec["training"]
        cfg = SFTConfig(
            output_dir=str(path / "checkpoints"),
            use_cpu=local,
            bf16=not tiny,
            fp16=False,
            num_train_epochs=options["epochs"],
            max_length=options["max_sequence_length"],
            per_device_train_batch_size=1 if local else 2,
            gradient_accumulation_steps=1 if local else 8,
            learning_rate=options["learning_rate"],
            gradient_checkpointing=not tiny,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            seed=42,
            data_seed=42,
            # The tiny Gloo fixture checks bitwise recovery. Keep its gradient
            # buckets fixed across the first post-restore iteration. PyTorch 2.8
            # otherwise rebuilds them after step one, changing FP32 summation order.
            ddp_find_unused_parameters=tiny and world > 1,
            average_tokens_across_devices=True,
            assistant_only_loss=True,
            packing=False,
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            save_only_model=False,
            save_strategy="no",
            save_total_limit=2,
            logging_steps=1,
            logging_nan_inf_filter=False,
            report_to="none",
            push_to_hub=False,
            disable_tqdm=True,
            optim="adamw_torch",
            dataloader_pin_memory=not local,
        )
        trainer = AdapterTrainer(
            model=base(mpath, tiny, device),
            args=cfg,
            peft_config=adapter_config(spec["adapter"]),
            train_dataset=inputs["train"],
            processing_class=tok,
            callbacks=[cb],
        )
        model = trainer.model
        params = trainable_count(model)
        if not tiny and params != 630784 * spec["adapter"]["rank"]:
            raise ValueError("Unexpected trainable parameter count")
        finished = resume and cb.step >= read_json(resume / "trainer_state.json")["max_steps"]
        if finished:
            set_peft_model_state_dict(model, load_file(resume / "adapter_model.safetensors"))
        else:
            cb.progress("training")
            trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        if not cb.stop:
            cb.progress("evaluating")
            scores = evaluate(model, inputs["validation"], device, cb, world, rank)
        if not cb.stop and cb.check() < 2:
            if rank == 0:
                cb.progress("exporting")
                export(model, path / "export", spec, scores, params)
                reload_check(model, tok, path / "export", spec, device)
            barrier()
    if rank == 0:
        status = {"manual": "paused", "budget": "paused", "cancel": "cancelled", "": "succeeded"}[
            cb.stop
        ]
        write_json(
            path / "result.json", dict(status=status, reason=cb.stop, step=cb.step, metrics=scores)
        )
    barrier()


if __name__ == "__main__":
    os.umask(0o077)
    try:
        run(Path(sys.argv[1]))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

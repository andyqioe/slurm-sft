# Slurm SFT

A private fine-tuning service for [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28).
Upload conversational JSONL, reserve a GPU-hour budget, train an independent
PEFT LoRA adapter, compare it to the base model, and download a verified package.
The production profile schedules **one exclusive eight-H100 node per job**.

| Profile | Training | Control and storage | Billing |
| --- | --- | --- | --- |
| `local` | Offline two-layer Qwen2, CPU, 1–8 Gloo ranks | SQLite and files by default | Simulated allocation seconds, zero cost |
| `qwen-cpu` | Pinned Qwen 7B, one BF16 CPU process | Same as `local`, optional service stack | Simulated allocation seconds, zero cost |
| `slurm` | Pinned Qwen 7B, eight BF16 replicas, NCCL DDP | PostgreSQL, Temporal, S3 and shared scratch | Eight GPU-seconds per allocation second at a pinned rate |

Both CPU profiles mark exports as test-only and disable publishing. The
`local` profile has its own model identity. Use `qwen-cpu` to verify real
Qwen adapter compatibility without allocating a GPU.

## Run a complete CPU test

Use Linux x86-64, Python 3.12 and [uv](https://docs.astral.sh/uv/). Start in the
repository root. The first command installs the locked CPU dependencies.

```bash
uv sync --locked --extra cpu --extra dev
source .venv/bin/activate
python scripts/smoke.py --ranks 2
python -m pytest -q
```

The smoke test starts a loopback HTTP server and worker in a temporary directory.
It uploads the two example datasets, estimates usage, submits a real tiny-model
job, verifies evaluation and the usage ledger, downloads the adapter through the
customer CLI and checks cleanup. It exits after the test. Use `--ranks 8` to
exercise all eight processes on a machine with enough memory. No Hub login,
cluster or model download is needed for these tests.

With a [verified 7B snapshot](docs/verification.md#check-the-real-model-on-cpu)
on a BF16-capable CPU, the following command exercises the complete service
and keeps a test adapter. The ZIP contains six portable files. Extract them
into a directory named `adapter` to try the loading example below.

```bash
python scripts/smoke.py --snapshot "$SNAPSHOT" --archive var/demo.zip
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python scripts/qwen_check.py "$SNAPSHOT" --archive var/demo.zip
```

## Keep a local service running

Start the API in one terminal.

```bash
source .venv/bin/activate
export SFT_ROOT="$PWD/var" SFT_BACKEND=local
umask 077
sft token > .env.credentials
export SFT_TOKEN_HASHES="$(python -c 'import json; print(json.dumps({"demo":json.load(open(".env.credentials"))["sha256"]}))')"
sft init
uvicorn sft.api:create_app --factory --host 127.0.0.1 --port 9000
```

In a second terminal, start the worker from the same checkout.

```bash
source .venv/bin/activate
export SFT_ROOT="$PWD/var" SFT_BACKEND=local
sft-worker
```

In a third terminal, use the CLI. Interactive API documentation is available at
[localhost:9000/docs](http://127.0.0.1:9000/docs). The HTTP API uses
`Authorization: Bearer <token>` on all customer resources.

```bash
source .venv/bin/activate
export SFT_URL=http://127.0.0.1:9000
export SFT_TOKEN="$(python -c 'import json; print(json.load(open(".env.credentials"))["token"])')"
sft models
sft upload examples/train.jsonl > var/train.json
sft upload examples/validation.jsonl > var/validation.json
python - <<'PY'
import json
from pathlib import Path
job = json.loads(Path("examples/job.json").read_text())
job["base_model"] = "local/tiny-qwen2"
for split, field in [("train", "training_dataset"), ("validation", "validation_dataset")]:
    job[field] = json.loads(Path(f"var/{split}.json").read_text())["id"]
Path("var/job.json").write_text(json.dumps(job))
PY
sft estimate var/job.json
sft submit var/job.json --key demo-001
```

Use the returned IDs in these commands. The tiny job may finish quickly.

```bash
sft status "$JOB"
sft metrics "$JOB"
sft adapters list
sft adapters download "$ADAPTER" --output var/adapter
```

For a running job, request `sft pause "$JOB"` and wait for `paused`. Run
`sft resume "$JOB"` after a manual pause, or
`sft resume "$JOB" --gpu-hours 50` to raise the **total** cap after a budget
pause. A pause retains recovery state for seven days. `sft cancel "$JOB"`
is terminal. Expired, completed and cancelled jobs are cleaned up asynchronously.

## Data contract

Each line must be a JSON object with a `messages` list. An optional system
message precedes alternating user and assistant turns. The last message must be
an assistant answer. Examples containing reserved control tokens, empty content,
duplicate conversations, overlapping splits or excessive lengths are rejected.
The upload limit is 64 MiB per dataset, 128 KiB per line, 128 messages and
4,096 tokens per conversation. No silent truncation or sequence packing.

```json
{"messages":[{"role":"user","content":"How do I get a receipt?"},{"role":"assistant","content":"Open the order and choose Download receipt."}]}
```

The training template preserves Qwen's default system message and inference
prompt. Only assistant content and its `<|im_end|>` termination token contribute
to loss. The tokenizer is checked against the catalog hashes. The production
defaults are rank 32, alpha 64, dropout 0.05, three epochs, learning rate
0.0002, microbatch two, eight accumulation steps and eight ranks. Only the
attention `q_proj`, `k_proj`, `v_proj` and `o_proj` LoRA layers update.
This gives 20,185,088 trainable parameters and a nominal global batch of 128.

## Load a production adapter

Install the training dependencies on the inference machine and download
the adapter into a new directory named `adapter`. The runtime needs the
pinned base model from its cache or the public Hub.

```python
import json
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

path = Path("adapter")
manifest = json.loads((path / "manifest.json").read_text())
base, rev = manifest["base_model_id"], manifest["base_model_revision"]
tok = AutoTokenizer.from_pretrained(base, revision=rev)
model = AutoModelForCausalLM.from_pretrained(base, revision=rev, dtype="auto", device_map="auto")
model.load_adapter(str(path), adapter_name="customer")
model.set_adapter("customer")
model.eval()
```

The service and CLI validate the type, shape and name of each LoRA matrix.
The archive contains `adapter_model.safetensors`, `adapter_config.json`,
`manifest.json`, `evaluation.json`, `checksums.sha256` and a model card.
The trainer checks reload logits and short generation on a fresh base model
before releasing it. Evaluation reports token-weighted validation loss,
perplexity, next-token accuracy and the loss change against the frozen model.

## Optional private Hub publishing

Run `hf auth login` on the customer's client with a fine-grained write token
for an existing private model repository. The target must have a main commit
and contain at most `.gitattributes`. Run the following command only when
ready to share the verified production adapter with that repository.

```bash
sft adapters publish "$ADAPTER" --repo customer/private-adapter
```

The CLI validates the archive and destination, then creates one commit
conditional on the observed parent SHA and returns the immutable revision.
Keep the destination private during and after the upload. The service never
receives the Hub token. Deleting a service artifact does not withdraw copies
previously downloaded or pushed to the Hub.

## Deployment and verification

- [Production configuration and recovery](docs/operations.md)
- [HTTP endpoints, usage and job states](docs/api.md)
- [Test matrix and hardware acceptance](docs/verification.md)

The milestone is limited to text LoRA. It has no hosted inference endpoint,
arbitrary customer training scripts, full-model exports, payment collection,
or automatic publication. Evaluate adapters on your own tasks before use.

# Verification and deployment gates

## Automated suite

Run from a Linux x86-64 checkout with the locked CPU environment.

```bash
uv sync --locked --python 3.12 --extra cpu --extra dev
source .venv/bin/activate
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -m pytest -q
python scripts/smoke.py --ranks 2
```

The fast tests cover request validation, assistant masking, frozen base weights,
the 7B shape using PyTorch meta tensors, private access, Slurm argument and
accounting parsing, repeated job submission, ledger credits, budget cutoffs,
checkpoint integrity and retention, scratch cleanup, and Hub privacy checks.
The integration tests interrupt real tiny-model optimizers on one and two CPU
ranks, restart the controller and compare every adapter tensor with an
uninterrupted run at the same world size. `SFT_TEST_RANKS=8` adds an
eight-rank Gloo case. These tests require local sockets. Fixed CPU gradient
buckets preserve reduction order after restart. The numerical tolerance of
the production BF16/NCCL path requires hardware qualification.

The private-Hub unit tests use an in-memory client and never contact a customer
repository. A live write requires the explicit publishing command and a private
destination. Review repository visibility and the returned commit before using
it for downstream inference.

## Exercise PostgreSQL, Temporal and S3

The Compose services are disposable and bound to loopback. The S3 endpoint
uses Moto, which exercises the protocol but does not qualify production IAM.
Use a temporary password. Run the tests serially on a dedicated test stack.

```bash
export SFT_TEST_PASSWORD="$(python -c 'import secrets; print(secrets.token_hex(24))')"
docker compose -f compose.test.yaml up -d
docker compose -f compose.test.yaml ps
# After PostgreSQL, Temporal and S3 report ready
python scripts/smoke.py --services --ranks 8
docker compose -f compose.test.yaml down
```

If your container network prevents Temporal's dev server from reaching its own
front end, start only `db s3` with Compose and run
`temporal server start-dev --ip 127.0.0.1 --port 17233 --headless` in a
separate terminal. Stop that process after the smoke test. The Python worker
uses the same loopback address in either case.

## Check the real model on CPU

To verify the tokenizer, point `SFT_QWEN_PATH` to the pinned snapshot containing
`tokenizer.json`, `tokenizer_config.json` and `config.json`. Run the model tests
to exercise real multi-turn Qwen boundaries including leading whitespace.

```bash
SFT_QWEN_PATH="$SNAPSHOT" python -m pytest -q tests/test_model.py
```

For the optional full-model check, use the provisioned directory from
`sft init`, or download the public revision separately. The weights alone
occupy roughly 15 GB. Plan for activation, optimizer and OS memory in addition
to the weights. This is a short compatibility test.

```bash
export SNAPSHOT="$PWD/var/qwen-7b"
hf download Qwen/Qwen2.5-7B-Instruct \
  --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir "$SNAPSHOT"
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python scripts/qwen_check.py "$SNAPSHOT"
```

This trains one example with real BF16 Qwen weights on CPU. It verifies a
nonzero LoRA update, checks the 20,185,088 trainable parameters, exports to a
temporary directory, frees the original model and uses Transformers
`load_adapter()` on a fresh base. The temporary adapter is discarded.

To exercise the full API, worker, evaluation and private download with the
same snapshot, run the following command on a BF16-capable CPU.

```bash
python scripts/smoke.py --snapshot "$SNAPSHOT" --archive var/qwen-test.zip
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python scripts/qwen_check.py "$SNAPSHOT" --archive var/qwen-test.zip
```

The `qwen-cpu` test uses the pinned model, eight example conversations,
one rank, one epoch and one example per step. It starts with a simulated
0.4 GPU-hour cap. If the save margin is reached, the test observes the
budget pause and raises the simulated total to 4 GPU-hours to finish the
job. Fast machines may complete the fixture without pausing. Check the
printed step and ledger. The test checks that API metrics match the
downloaded evaluation, that ledger entries reconcile, and that the
recovery data is removed. Add `--services` to use the loopback test stack.
The optional `--archive` path must be new. The CLI blocks publishing this
test artifact. The second command independently verifies the tensor set and
snapshot digests, loads the adapter in a new Transformers process, reports the
change from base logits and checks greedy generation. The example dataset
is too small for quality conclusions.

## Slurm hardware acceptance

Install the [operator prerequisites](operations.md), check the partition,
and use a non-sensitive validation fixture. Set `SFT_URL` and `SFT_TOKEN` in
the client environment. The script uploads both datasets and prints an
estimate by default. Submitting a real allocation incurs GPU usage.

```bash
python scripts/slurm_accept.py --train examples/train.jsonl \
  --validation examples/validation.jsonl --max-gpu-hours 4 \
  --key qwen-accept-001 --output var/accepted
```

Add `--submit` for an authorized live run. Use a larger private fixture and
`--pause` to verify manual recovery before a short job finishes. The script
never increases the cap. If the client is interrupted, retrieve the printed job
with `sft status` and `sft metrics` rather than creating a second run.

Before rollout, verify all eight distinct local CUDA ranks, NCCL collectives,
the frozen base revision, token-weighted evaluation, adapter reload and one
ledger debit per allocation against `sacct -X`. Test a node failure and a
low-budget pause. Check that seven-day expiration removes recovery objects,
that failed cleanup drains the test node and that no previous tenant's processes,
credentials or private data are visible to the next allocation. Measure the
worst checkpoint duration and set the save margin and scheduling policy
accordingly. Keep the pilot private until these checks pass.

# Service operator guide

## Deployment contract

The API and workflow worker run on trusted hosts. Both use the same PostgreSQL
database, private object bucket and encrypted shared filesystem. Run the worker
on a Slurm submission host with access to the same absolute Python environment
and checkout paths as the compute nodes. The compute image must have the
appropriate NVIDIA driver, a working NCCL stack and a single eight-H100 topology.
The launcher requests 16 CPUs in the allocation and the job step, two per process.
The gateway uses `sbatch`, `squeue`, `scontrol`, `scancel`, `sacct` and `srun`.

```text
authenticated API ── PostgreSQL job and ledger ── Temporal worker ── Slurm
       │                                            │                │
       └── private S3 datasets and adapters ── shared inputs ── torchrun × 8
                                                    │                │
                                                    └── S3 recovery ─┘
```

Use Linux x86-64 with Python 3.12 and a private directory. Lock the checkout
and runtime revision for all in-flight jobs. Provision a persistent Temporal
namespace, PostgreSQL database and a private, encrypted S3 bucket before startup.

```bash
umask 077
uv sync --locked --python 3.12 --extra gpu
source .venv/bin/activate
export SFT_BACKEND=slurm
export SFT_ROOT=/mnt/sft
export SFT_PARTITION=h100
export SFT_DATABASE='postgresql+psycopg://sft@db.internal/sft?sslmode=verify-full'
export SFT_TEMPORAL='temporal.internal:7233'
export SFT_TEMPORAL_TLS=1
export SFT_TEMPORAL_NAMESPACE=training
export SFT_BUCKET=private-sft
export SFT_GPU_PRICE_MICROS=3500000
export SFT_WALL_MINUTES=1440
export SFT_CHECKPOINT_SECONDS=900
export SFT_METRICS_PORT=9108
```

The illustrative rate above is USD 3.50 per GPU-hour. Configure your own price.
Set `SFT_TOKENS_PER_SECOND` to a measured eight-GPU training throughput to enable
duration estimates. With no measurement, duration and projected training cost
are null. The hard spend limit is always returned. `SFT_S3_ENDPOINT` optionally
selects a compatible S3 endpoint. Use TLS and make sure signed URLs are reachable
by customers. `SFT_DATABASE` may contain credentials, so inject it through your
secrets manager. Use the standard AWS credential provider chain for the API and
worker, with independent, least-privilege policies.

Run `sft token` separately for each tenant, securely deliver the generated bearer
token, and set `SFT_TOKEN_HASHES` **on the API only** to a JSON object mapping
tenant slugs to the returned SHA-256 digests. Regenerate and restart to rotate.
Use high-entropy random tokens. Do not hash a human password as a token.

Run `sft init` once on the connected provisioning host. It creates missing tables
and stages the pinned model under `$SFT_ROOT/models/<revision>` with a readiness
marker. This is initial schema creation. Upgrades changing the schema require an
operator-managed database migration. Make the model cache read-only to trainers.
Serve the API and worker separately under service supervision.

```bash
uvicorn sft.api:create_app --factory --host 127.0.0.1 --port 9000
# In a separate process with the worker settings
sft-worker
```

Terminate HTTPS at a trusted ingress and apply request, queue and per-tenant
rate limits there. Keep internal logs, the PostgreSQL server, Temporal, shared
scratch and the metrics port private. The application enforces per-job budgets.
Account-level payment, organization quota administration and settlement with
an external provider are outside this milestone.

## Slurm prerequisites

- Use a dedicated partition with node exclusivity, no GPU sharing, no suspend
  preemption, `OverTimeLimit=0`, no forced requeue, and no independent competing
  retry policy. Validate the effective partition settings, including the GPU
  GRES name `h100`. Use cgroup v2 with CPU, device and memory constraints.
- Enable Slurm accounting for GPU TRES and allow the submit account to query
  its allocation records. Verify that `sacct -X` returns `ElapsedRaw` and
  `AllocTRES` with eight GPUs. A missing accounting record leaves settlement
  pending. A mismatched GPU count requires operator intervention.
- Install the trusted `deploy/slurm/node_guard.py` as two root-owned executables
  named `sft-prolog` and `sft-epilog`. Use them as the compute-node Prolog
  and Epilog in a dedicated SFT cluster or invoke them through a site wrapper
  for the SFT partition only. The scripts expect Linux, Python 3 and
  `/usr/bin/nvidia-smi`. Configure `PrologFlags=Alloc` and propagate hook failures
  to Slurm. Use a private node-local tmpfs under `/run` and size it for caches.
- The prolog checks that no previous scratch or GPU compute processes remain and
  creates `/run/slurm-sft/$SLURM_JOB_ID` owned by the job UID with mode 0700.
  The batch script directs home, caches and temporary files there. The epilog
  removes the allocation directory and checks idle GPUs. A nonzero compute
  epilog must drain the node. Validate failure handling on an isolated node
  before admitting customers. These hooks do not reset devices or attest
  hardware sanitization. Apply the site's required GPU reset, encrypted disk
  and network isolation policies.
- **Site integration required.** After the prolog, have the site's workload
  identity provider place a mode-0600 temporary AWS credentials file in
  `/run/slurm-sft/$SLURM_JOB_ID/credentials` or provide a refreshing credential
  provider using the job's private home. Grant the authorized job only
  `ListBucket` scoped to its checkpoint prefix and `GetObject`, `PutObject` and
  `DeleteObject` on that prefix. The worker records the job's prefix in the
  attempt's `run.json` under the trusted submission directory. Bind credentials
  to the verified Slurm job, tenant and allocation lifetime using site job
  metadata. Use an expiration longer than the allocation for static session
  files. Never give compute nodes the control-plane database or Hub credentials.
- Only trusted service code runs on nodes. Restrict the compute mount to
  read-only model weights and the job's input and attempt directories. Customers
  cannot supply scripts, launch flags, arbitrary models, remote code or
  serialized checkpoints. The service account and storage policies are part
  of the trust boundary. Do not allow interactive access to the submission UID.

## Capacity at 1,024 GPUs

The initial fleet has 128 eight-GPU nodes. Its physical ceiling is 128
simultaneous LoRA jobs or 24,576 GPU-hours per day. Holding 13 nodes for
maintenance and failure recovery leaves 115 concurrent slots and 22,080
GPU-hours per day before idle periods and cleanup. For mean allocated
runtime `H` hours and mean cleanup `C` hours, the steady-state upper bound
is `115 × 24 / (H + C)` completions per day. Measure these values by dataset
size and sequence length before advertising a completion time. Use Slurm
fair share and limits on the service account to keep within the pilot size.

| Bottleneck | Sizing check |
| --- | --- |
| Model loading | A BF16 snapshot occupies about 15.2 GB. A simultaneous cold read by 128 nodes is roughly 1.95 TB if the eight ranks share the node page cache. Without reuse it can approach 15.6 TB. Pre-stage the read-only snapshot or throttle starts. |
| Recovery storage | Rank 32 uses 20,185,088 FP32 trainable parameters. Parameters and two Adam moments total about 242 MB per save before metadata. Three saves for each of 128 jobs require about 93 GB. Add 0.73 GB for each paused job and reserve space for incomplete uploads. |
| Checkpoint bursts | A synchronized save across 128 nodes writes about 31 GB. Completing within 120 seconds requires more than 258 MB/s in aggregate, plus headroom for serialization, barriers and retries. Measure tail latency with concurrent restores and downloads. |
| Scheduler | A five-second activity interval implies approximately 26 live status calls per second for 128 running jobs. Include queued jobs and accounting lookups in load tests. Batch queries or reduce polling if the site RPC budget is lower. |

Start with one qualified node, then raise the partition limit in stages. Record
queue wait, time to first step, tokens per second, peak memory, checkpoint
duration, recovery time, cleanup failures and ledger discrepancies before each
increase. The figures above are planning bounds.

The broader 7–70B roadmap requires distinct qualified profiles. A dense 70B
model alone uses roughly 140 GB in BF16. Use sharded training across a
topology selected from measured memory and interconnect throughput for those
models. Full fine-tuning also needs optimizer sharding, distributed recovery,
a separate export rights decision and a verified, sharded full-weight format.
The current API rejects those requests.

## Recovery, usage and monitoring

A database row lock serializes job transitions. The worker creates an attempt,
submits it held with a unique name, stores the Slurm ID and releases it. Retries
adopt an existing held allocation by name. The Temporal dispatcher checks for
outstanding jobs and periodically reasserts their workflows. A job can continue
training through a temporary control-plane outage under its Slurm wall limit.

The worker stores durable checkpoints under
`tenants/<tenant>/jobs/<job>/checkpoints/`. After an optimizer step, all ranks
save RNG state, synchronize, and rank zero uploads the adapter, optimizer,
scheduler, trainer state and manifest. The commit marker is written last.
The newest three committed checkpoints are retained. Missing or invalid shards
cause fallback to the next intact checkpoint. A different base, tokenizer
revision, runtime, dataset checksum, training profile or rank count prevents
an incompatible restore. Restrict writes to these trusted objects, which include
PyTorch runtime state. They are never included in a customer package.

The trainer reserves 120 seconds for a final save and checks the budget at
optimizer and evaluation boundaries. Measure this margin under load. A hard
Slurm timeout can interrupt an in-progress save. Recovery then uses the latest
committed snapshot. The platform retries node failure, boot failure and
preemption up to three times and credits the corresponding allocations.
An allocation timeout or application error is a separate event. Inspect worker
and site logs for application failures. Keep all paths and credentials out of
customer responses.

Use `/healthz` for API and database reachability. The worker exposes Prometheus
reconciliation duration and error counters on loopback if `SFT_METRICS_PORT`
is configured. Alert on sustained errors, jobs with missing accounting,
overdue committed checkpoints, unhealthy GPU nodes and stalled queues.
Use site Slurm and DCGM telemetry for fleet utilization and hardware health.

The cleanup loop removes checkpoint prefixes and shared job scratch after
terminal settlement. A pause retains recovery data for seven days, after
which the job expires. The customer can delete the final archive through the API.
Configure storage lifecycle rules for unused incoming uploads, retained datasets,
noncurrent object versions and backups according to customer contracts. Signed
URLs last five minutes and should be handled like credentials.

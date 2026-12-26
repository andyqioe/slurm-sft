# HTTP and accounting contract

Use HTTPS with a per-tenant bearer token. See the generated OpenAPI schema at
`/openapi.json`. Unknown IDs and IDs from other tenants return 404. Invalid
request shapes return 422. State conflicts return 409.

| Method and path | Request or result |
| --- | --- |
| `GET /v1/models` | Active model, immutable revision, license, export rights, rate and profile |
| `POST /v1/datasets` | Get an ID, PUT URL, maximum size and upload headers |
| `PUT /v1/datasets/{id}/content` | Local raw JSONL upload only |
| `POST /v1/datasets/{id}/complete` | Freeze validated content, counts and assistant masks |
| `POST /v1/fine-tuning/estimates` | Cost cap, training-only estimate, token counts, eight-GPU reservation |
| `POST /v1/fine-tuning/jobs` | Submit a validated specification and optional Idempotency-Key |
| `GET /v1/fine-tuning/jobs/{id}` | State, billing, progress, retries, adapter ID |
| `GET /v1/fine-tuning/jobs/{id}/metrics` | Latest training loss or final metrics, plus the usage ledger |
| `POST /v1/fine-tuning/jobs/{id}/pause` | Request a coordinated stop at a checkpoint |
| `POST /v1/fine-tuning/jobs/{id}/resume` | Send an empty object or an increased total budget |
| `POST /v1/fine-tuning/jobs/{id}/cancel` | End the job and settle usage |
| `GET /v1/adapters` | Active private adapters |
| `GET /v1/adapters/{id}` | Job lineage, model, training configuration, archive SHA-256 and metrics |
| `GET /v1/adapters/{id}/download` | Local ZIP or JSON with signed URL and digest |
| `DELETE /v1/adapters/{id}` | Remove the private archive |

For S3, PUT the bytes directly to the signed URL with the returned headers.
Never forward the service bearer token to an object store or to the Hub.
Completion processes a snapshot. Reusing an upload URL cannot replace the
processed data. The example in `examples/job.json` gives the full submission
shape. Use separate ready dataset IDs, then use the exact same request body
for estimation and submission. Replaying a key returns its existing job.
Using that key for a different specification fails.

## Catalog and delivery

`GET /v1/models` returns the curated model revision, an immutable license link
and explicit `exports` flags. Qwen2.5-7B-Instruct is approved for
`adapter_download` and customer-initiated `private_hub` delivery in the
production profile. Both CPU profiles disable Hub publishing. No profile
allows `full_weights`. Only the pinned Qwen revision is accepted in
production. Provisioning checks the Apache 2.0 license and weight digests.
Review the license and data rights before approving any additional revision.

## Lifecycle

```text
queued → provisioning → loading → training ⇄ checkpointing
                                    ↓
                                evaluating → exporting → succeeded

pause request → pausing → paused → queued on resume
                            └──→ expired after seven days
cancel request → cancelling → cancelled
infrastructure interruption → queued with a new attempt or failed
```

Some transient states are shorter than a polling interval. A successful API
response to a pause request is an acknowledgement. Wait for `paused` before
resuming. The trainer can finish its final step before the pause takes effect.

## Billing example

A 40 GPU-hour cap means at most 144,000 GPU-seconds across all attempts,
equivalent to five hours of eight-GPU allocation. Queue and offline data
preparation do not count. Model loading, training, evaluation and export
verification inside the allocation count. The final settlement uses Slurm's
allocation record, excluding step records and clipping to the remaining cap.

The scheduler rounds remaining allocation time down to whole minutes and
requires at least three minutes (0.4 GPU-hours) to launch a new attempt. An
attempt cannot reserve more than the remaining budget or the configured wall
limit. The job can roll to a new attempt at the site wall limit. The customer
must increase the cap after a budget pause.

```json
{"budget":{"max_gpu_hours":50}}
```

The API stores prices as millionths of a US dollar per GPU-hour. With an
illustrative rate of 3,500,000, an eight-GPU allocation lasting 30 minutes costs
14,000,000 microdollars, or USD 14.00. Negative infrastructure-credit entries
offset failed allocations. The per-job ledger does not initiate financial
transactions. An adapter is downloadable after verification and settlement.

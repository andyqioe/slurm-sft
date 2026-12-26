"""Tenant-authorized training API. Raw examples are never interpolated into errors or logs."""

import hmac
import json
import math
import time
from functools import cache

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from sft import billing
from sft.config import GPUS, MAX_UPLOAD, TARGETS, JobSpec, Resume, Settings, canonical, sha
from sft.control import TERMINAL
from sft.data import process
from sft.db import Artifact, Attempt, Database, Dataset, Entry, Job, owned, uid
from sft.models import tokenizer
from sft.storage import Store


def require(row):
    if not row or getattr(row, "deleted", False):
        raise HTTPException(404, "Resource unavailable")
    return row


def create_app(cfg: Settings | None = None):
    cfg = cfg or Settings.env()
    if not cfg.tokens:
        raise RuntimeError("Set SFT_TOKEN_HASHES before serving")
    db = Database(cfg)
    if cfg.local:
        db.create()
    store = Store(**cfg.storage)
    app = FastAPI(title="Qwen SFT", version="1.0")
    app.state.db = db

    @cache
    def get_tokenizer():
        return tokenizer(cfg.model_path, cfg.local)

    def auth(authorization: str = Header("")):
        prefix, _, value = authorization.partition(" ")
        if value and prefix.lower() == "bearer":
            digest = sha(value.encode())
            for tenant, expected in cfg.tokens.items():
                if hmac.compare_digest(expected, digest):
                    return tenant
        raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(RequestValidationError)
    async def invalid_body(request, exc):
        return JSONResponse(
            status_code=422,
            content={"detail": [{"loc": e["loc"], "type": e["type"]} for e in exc.errors()]},
        )

    @app.get("/healthz")
    def health():
        with db.session() as s:
            s.execute(select(Job.id).limit(1))
        return {"status": "ok", "backend": cfg.backend}

    @app.get("/v1/models")
    def models(tenant=Depends(auth)):
        return [
            {
                "id": cfg.model,
                "revision": cfg.revision,
                "test_only": cfg.local,
                "adapter": "lora",
                "target_modules": TARGETS,
                "gpus": GPUS,
                "max_length": 4096,
                "rate_usd_micros_per_gpu_hour": cfg.gpu_price_micros,
            }
        ]

    @app.post("/v1/datasets", status_code=201)
    def create_dataset(tenant=Depends(auth)):
        ds = Dataset(id=uid("ds"), tenant=tenant)
        with db.session(write=True) as s:
            s.add(ds)
        url = (
            store.url(ds.prefix + "incoming", upload=True)
            if cfg.bucket
            else f"/v1/datasets/{ds.id}/content"
        )
        return {
            "id": ds.id,
            "upload_url": url,
            "max_bytes": MAX_UPLOAD,
            "headers": {"x-amz-server-side-encryption": "AES256"} if cfg.bucket else {},
        }

    @app.put("/v1/datasets/{id_}/content", status_code=204)
    async def upload(id_: str, request: Request, tenant=Depends(auth)):
        if cfg.bucket:
            raise HTTPException(404)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_UPLOAD:
                raise HTTPException(413, "Upload too large")
            body.extend(chunk)
        with db.session(write=True) as s:
            ds = require(owned(s, Dataset, tenant, id_, lock=True))
            if ds.status != "uploading":
                raise HTTPException(409, "Dataset is immutable")
            store.put(ds.prefix + "incoming", body)
        return Response(status_code=204)

    @app.post("/v1/datasets/{id_}/complete")
    def complete(id_: str, tenant=Depends(auth)):
        with db.session() as s:
            ds = require(owned(s, Dataset, tenant, id_))
            if ds.status == "ready":
                return {"id": ds.id, "status": ds.status, **ds.stats}
        try:
            data = store.get(ds.prefix + "incoming", MAX_UPLOAD)
        except FileNotFoundError as e:
            raise HTTPException(409, "Upload data first") from e
        except ValueError as e:
            raise HTTPException(413, "Upload too large") from e
        tok = get_tokenizer()
        try:
            processed, ids, stats = process(data, tok)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        with db.session(write=True) as s:
            ds = require(owned(s, Dataset, tenant, id_, lock=True))
            if ds.status == "uploading":
                store.put(ds.prefix + "processed.jsonl", processed)
                store.put(ds.prefix + "conversation_ids.json", canonical(ids))
                ds.stats = stats
                ds.digest = sha(processed)
                ds.status = "ready"
        store.delete(ds.prefix + "incoming")
        return {"id": ds.id, "status": ds.status, **ds.stats}

    def estimate(s, tenant, spec):
        if spec.base_model != cfg.model:
            raise HTTPException(422, "Model outside approved catalog")
        try:
            billing.check_budget(spec.budget.seconds)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        tr, va = [
            require(owned(s, Dataset, tenant, id_))
            for id_ in (spec.training_dataset, spec.validation_dataset)
        ]
        for ds in (tr, va):
            if ds.status != "ready":
                raise HTTPException(409, "Complete both datasets first")
            if ds.stats["longest"] > spec.training.max_sequence_length:
                raise HTTPException(422, "An example exceeds the selected context length")
        train_ids, valid_ids = [
            set(json.loads(store.get(d.prefix + "conversation_ids.json"))) for d in (tr, va)
        ]
        if train_ids & valid_ids:
            raise HTTPException(422, "Training and validation contain overlapping conversations")
        tokens = tr.stats["tokens"] * spec.training.epochs
        # Approximate training time only. Evaluation and model staging vary by cluster.
        seconds = math.ceil(tokens / cfg.tokens_per_second) if cfg.tokens_per_second else None
        return {
            "tokens": tokens,
            "validation_tokens": va.stats["tokens"],
            "gpus": GPUS,
            "exclusive_node": True,
            "estimated_training_seconds": seconds,
            "estimated_training_gpu_hours": seconds * GPUS / 3600 if seconds else None,
            "estimated_training_usd_micros": billing.micros(seconds * GPUS, cfg.gpu_price_micros)
            if seconds
            else None,
            "max_usd_micros": billing.micros(spec.budget.seconds, cfg.gpu_price_micros),
            "max_gpu_seconds": spec.budget.seconds,
            "simulated": cfg.local,
        }

    base = "/v1/fine-tuning"
    jobs = base + "/jobs"

    @app.post(base + "/estimates")
    def quote(spec: JobSpec, tenant=Depends(auth)):
        with db.session() as s:
            return estimate(s, tenant, spec)

    def view(s, j):
        a = s.get(Attempt, j.active) if j.active else None
        return {
            "id": j.id,
            "base_model": j.spec["base_model"],
            "revision": j.revision,
            "status": j.status,
            "reason": j.reason,
            "step": j.step,
            "adapter_id": j.artifact,
            "pause_expires_at": j.pause_until,
            "billing": billing.usage(j, a),
            "retries": j.retries,
        }

    @app.post(jobs, status_code=202)
    def submit(
        spec: JobSpec,
        tenant=Depends(auth),
        idempotency_key: str | None = Header(default=None, min_length=1, max_length=128),
    ):
        payload = spec.model_dump(mode="json")
        query = select(Job).filter_by(tenant=tenant, request_key=idempotency_key)

        def duplicate(s, j):
            if j.spec != payload:
                raise HTTPException(409, "Key already used with different settings")
            return view(s, j)

        try:
            with db.session(write=True) as s:
                if idempotency_key and (existing := s.scalar(query)):
                    return duplicate(s, existing)
                estimate(s, tenant, spec)
                j = Job(
                    id=uid("ft"),
                    tenant=tenant,
                    request_key=idempotency_key,
                    spec=payload,
                    cap=spec.budget.seconds,
                    price=cfg.gpu_price_micros,
                    revision=cfg.revision,
                )
                s.add(j)
                s.flush()
                return view(s, j)
        except IntegrityError:
            with db.session() as s:
                if idempotency_key and (existing := s.scalar(query)):
                    return duplicate(s, existing)
            raise

    @app.get(jobs + "/{id_}")
    def status(id_: str, tenant=Depends(auth)):
        with db.session() as s:
            return view(s, require(owned(s, Job, tenant, id_)))

    @app.get(jobs + "/{id_}/metrics")
    def metrics(id_: str, tenant=Depends(auth)):
        with db.session() as s:
            j = require(owned(s, Job, tenant, id_))
            return {
                "status": j.status,
                "step": j.step,
                "metrics": j.metrics,
                "ledger": [
                    {"kind": e.kind, "gpu_seconds": e.gpu_seconds, "time": e.created}
                    for e in s.scalars(select(Entry).filter_by(job=j.id).order_by(Entry.created))
                ],
            }

    def stop(id_, tenant, cancel):
        with db.session(write=True) as s:
            j = require(owned(s, Job, tenant, id_, lock=True))
            if j.status in TERMINAL or (not cancel and j.status in {"cancelling", "exporting"}):
                raise HTTPException(409, "Job cannot change state")
            if not cancel and j.status == "paused":
                return view(s, j)
            j.status = "cancelling" if cancel else "pausing"
            return view(s, j)

    @app.post(jobs + "/{id_}/pause", status_code=202)
    def pause(id_: str, tenant=Depends(auth)):
        return stop(id_, tenant, False)

    @app.post(jobs + "/{id_}/cancel", status_code=202)
    def cancel(id_: str, tenant=Depends(auth)):
        return stop(id_, tenant, True)

    @app.post(jobs + "/{id_}/resume", status_code=202)
    def resume(id_: str, body: Resume, tenant=Depends(auth)):
        with db.session(write=True) as s:
            j = require(owned(s, Job, tenant, id_, lock=True))
            if j.status != "paused" or j.pause_until <= time.time():
                raise HTTPException(409, "No unexpired paused job")
            cap = body.budget.seconds if body.budget else j.cap
            if cap < j.cap or (j.reason == "budget" and cap == j.cap):
                raise HTTPException(422, "Raise the total GPU-hour cap")
            try:
                billing.check_budget(cap - j.used)
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
            j.cap = cap
            j.status = "queued"
            j.pause_until = None
            j.reason = ""
            return view(s, j)

    def adapter_view(a):
        return {"id": a.id, "job": a.job, "sha256": a.digest, "size": a.size, "created": a.created}

    @app.get("/v1/adapters")
    def adapters(tenant=Depends(auth)):
        with db.session() as s:
            return [
                adapter_view(a)
                for a in s.scalars(select(Artifact).filter_by(tenant=tenant, deleted=False))
            ]

    @app.get("/v1/adapters/{id_}")
    def metadata(id_: str, tenant=Depends(auth)):
        with db.session() as s:
            a = require(owned(s, Artifact, tenant, id_))
            j = s.get(Job, a.job)
            return {
                **adapter_view(a),
                "base_model": j.spec["base_model"],
                "revision": j.revision,
                "adapter": j.spec["adapter"],
                "training": j.spec["training"],
                "evaluation": j.metrics,
            }

    @app.get("/v1/adapters/{id_}/download")
    def download(id_: str, tenant=Depends(auth)):
        with db.session() as s:
            a = require(owned(s, Artifact, tenant, id_))
            if cfg.bucket:
                return JSONResponse(
                    {"url": store.url(a.key), "sha256": a.digest},
                    headers={"Cache-Control": "private, no-store"},
                )
            return Response(
                store.get(a.key),
                media_type="application/zip",
                headers={
                    "Content-Disposition": f'attachment; filename="{a.id}.zip"',
                    "Cache-Control": "private, no-store",
                },
            )

    @app.delete("/v1/adapters/{id_}", status_code=204)
    def delete(id_: str, tenant=Depends(auth)):
        with db.session(write=True) as s:
            a = require(owned(s, Artifact, tenant, id_, lock=True))
            store.delete(a.key)
            a.deleted = True
        return Response(status_code=204)

    return app

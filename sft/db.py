"""Job state and append-only allocation ledger. Jobs are the unit of serialization."""

import time
from contextlib import contextmanager
from uuid import uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    Float,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from sft.config import Settings


def uid(kind):
    return f"{kind}_{uuid4().hex}"


class Base(DeclarativeBase):
    pass


class Owned:
    id: Mapped[str] = mapped_column(String(48), primary_key=True)
    tenant: Mapped[str] = mapped_column(String(48), index=True)
    created: Mapped[float] = mapped_column(Float, default=time.time)


class Dataset(Owned, Base):
    __tablename__ = "datasets"
    status: Mapped[str] = mapped_column(default="uploading")
    digest: Mapped[str] = mapped_column(default="")
    stats: Mapped[dict] = mapped_column(JSON, default=dict)

    @property
    def prefix(self):
        return f"tenants/{self.tenant}/datasets/{self.id}/"


class Job(Owned, Base):
    __tablename__ = "jobs"
    __table_args__ = (UniqueConstraint("tenant", "request_key"),)
    request_key: Mapped[str | None]
    status: Mapped[str] = mapped_column(index=True, default="queued")
    spec: Mapped[dict] = mapped_column(JSON)
    revision: Mapped[str]
    price: Mapped[int] = mapped_column(BigInteger)
    cap: Mapped[int] = mapped_column(BigInteger)
    used: Mapped[int] = mapped_column(BigInteger, default=0)
    active: Mapped[str | None]
    retries: Mapped[int] = mapped_column(default=0)
    pause_until: Mapped[float | None]
    reason: Mapped[str] = mapped_column(default="")
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    artifact: Mapped[str | None]
    step: Mapped[int] = mapped_column(default=0)
    export_attempt: Mapped[str | None]
    cleaned: Mapped[bool] = mapped_column(default=False)

    @property
    def prefix(self):
        return f"tenants/{self.tenant}/jobs/{self.id}"

    def path(self, cfg):
        return cfg.root / "jobs" / self.tenant / self.id


class Attempt(Base):
    __tablename__ = "attempts"
    id: Mapped[str] = mapped_column(primary_key=True)
    job: Mapped[str] = mapped_column(index=True)
    scheduler_id: Mapped[str | None]
    phase: Mapped[str] = mapped_column(default="new")
    wall_seconds: Mapped[int]
    elapsed: Mapped[int] = mapped_column(default=0)
    created: Mapped[float] = mapped_column(default=time.time)


class Entry(Base):
    __tablename__ = "ledger"
    attempt: Mapped[str] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(primary_key=True)
    job: Mapped[str] = mapped_column(index=True)
    gpu_seconds: Mapped[int] = mapped_column(BigInteger)
    created: Mapped[float] = mapped_column(default=time.time)


class Artifact(Owned, Base):
    __tablename__ = "adapters"
    job: Mapped[str] = mapped_column(unique=True)
    digest: Mapped[str]
    size: Mapped[int] = mapped_column(Integer)
    deleted: Mapped[bool] = mapped_column(default=False)

    @property
    def key(self):
        return f"tenants/{self.tenant}/adapters/{self.id}/adapter.zip"


class Database:
    def __init__(self, cfg: Settings):
        cfg.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.sqlite = cfg.database.startswith("sqlite:")
        self.engine = create_engine(
            cfg.database,
            pool_pre_ping=True,
            connect_args={"check_same_thread": False, "timeout": 60} if self.sqlite else {},
        )

    def create(self):
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self, write=False):
        with Session(self.engine, expire_on_commit=False) as s, s.begin():
            if self.sqlite and write:
                s.connection().exec_driver_sql("BEGIN IMMEDIATE")
            yield s


def owned(s, table, tenant, id_, lock=False):
    q = select(table).filter_by(id=id_, tenant=tenant)
    return s.scalar(q.with_for_update() if lock else q)

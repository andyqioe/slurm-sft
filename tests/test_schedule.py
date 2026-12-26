import subprocess
from types import SimpleNamespace

import pytest

import sft.scheduler as sched
from sft.billing import check_budget, micros, wall_limit
from sft.control import Controller
from sft.db import Attempt, Job
from sft.scheduler import Slurm, State
from sft.storage import write_json

JOBS = "/v1/fine-tuning/jobs"


def test_caps():
    job = Job(cap=40 * 3600, used=0)
    assert wall_limit(job, 1440) == 5 * 3600
    assert wall_limit(job, 120) == 7200
    job.used = 10
    assert wall_limit(job, 1440) == 299 * 60
    job.used = job.cap - 479
    assert wall_limit(job, 1440) == 0
    with pytest.raises(ValueError):
        check_budget(479)
    assert micros(8 * 3600, 3_500_000) == 28_000_000


def test_gateway(monkeypatch, cfg, tmp_path):
    class Record:
        def __init__(self):
            self.submissions = []

        def run(self, cmd, **kw):
            if cmd[0] == "sbatch":
                self.submissions.append((cmd, kw["input"]))
                return SimpleNamespace(stdout="48922;cluster\n")
            return SimpleNamespace(stdout="")

    rec = Record()
    gateway = Slurm(cfg)
    a = Attempt(id="at_ab", wall_seconds=3600, scheduler_id="48922")
    with monkeypatch.context() as m:
        m.setattr(subprocess, "run", rec.run)
        assert gateway.submit(a, tmp_path) == "48922"
    cmd, script = rec.submissions[0]
    assert {
        "--hold",
        "--no-requeue",
        "--exclusive",
        "--gpus-per-node=h100:8",
        "--cpus-per-task=16",
        "--export=NIL",
    }.issubset(cmd)
    assert cmd[cmd.index("--time") + 1] == "60"
    assert "--nproc-per-node=8" in script and "SFT_TOKEN" not in script
    assert "--cpus-per-task=16" in script and "OMP_NUM_THREADS=2" in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    commands = []

    def fake(*args):
        commands.append(args)
        if args[-1] == "%i|%j":
            return "48922|sft-at_ab"
        return "48922|sft-at_ab|PENDING|0:00|JobHeldUser" if args[0] == "squeue" else ""

    monkeypatch.setattr(sched, "command", fake)
    assert gateway.submit(a, tmp_path) == "48922"
    gateway.release(a, tmp_path)
    assert commands[-1] == ("scontrol", "release", "48922")
    gateway.cancel(a)
    assert commands[-1] == ("scancel", "48922")
    assert sched.seconds("1-02:03:04") == 93784
    monkeypatch.setattr(sched, "command", lambda *a: "")
    assert gateway.status(a, tmp_path).phase == "pending_accounting"
    monkeypatch.setattr(
        sched,
        "command",
        lambda *a: (
            ""
            if a[0] == "squeue"
            else "48922|sft-at_ab|COMPLETED|144|cpu=96,gres/gpu=8,mem=1T\n48922|old|NODE_FAIL|1|"
        ),
    )
    assert gateway.status(a, tmp_path) == State("completed", 144)
    monkeypatch.setattr(
        sched,
        "command",
        lambda *a: "" if a[0] == "squeue" else "48922|sft-at_ab|COMPLETED|144|gres/gpu=4",
    )
    with pytest.raises(RuntimeError):
        gateway.status(a, tmp_path)


class Fake:
    live = State("queued")

    def submit(self, a, path):
        self.path = path
        self.wall = a.wall_seconds
        return "123"

    def release(self, a, path):
        pass

    def status(self, a, path):
        return self.live

    def cancel(self, a):
        self.live = State("cancelled", self.live.elapsed)


def start(c, id_):
    for _ in range(4):
        c.advance(id_)


def test_settlement_credits_and_budget_pause(cfg, client, spec):
    gateway = Fake()
    c = Controller(cfg, gateway)
    id_ = client.post(JOBS, json=spec).json()["id"]
    url = JOBS + "/" + id_
    start(c, id_)
    assert gateway.wall == 900
    gateway.live = State("running", 5)
    c.advance(id_)
    assert client.get(url).json()["billing"]["unsettled_gpu_seconds"] == 40
    gateway.live = State("infra", 60)
    c.advance(id_)
    job = client.get(url).json()
    assert job["retries"] == 1 and job["billing"]["gpu_seconds"] == 0
    start(c, id_)
    gateway.live = State("completed", 790)
    write_json(gateway.path / "result.json", {"status": "paused", "reason": "budget", "step": 5})
    c.advance(id_)
    c.advance(id_)
    paused = client.get(url).json()
    assert paused["status"] == "paused" and paused["step"] == 5
    assert paused["billing"]["gpu_seconds"] == 6320
    assert client.post(url + "/resume", json={}).status_code == 422
    assert client.post(url + "/resume", json={"budget": {"max_gpu_hours": 3}}).status_code == 202
    assert client.post(url + "/resume", json={"budget": {"max_gpu_hours": 3}}).status_code == 409
    start(c, id_)
    assert gateway.wall == (10800 - 6320) // 480 * 60
    gateway.live = State("timeout", 50000)
    c.advance(id_)
    assert client.get(url).json()["billing"]["gpu_seconds"] <= 10800
    ledger = client.get(url + "/metrics").json()["ledger"]
    assert [e["gpu_seconds"] for e in ledger] == [480, -480, 6320, 4320]


def test_rendered_script_imports_no_service_secrets(tmp_path):
    script = sched.batch_script(tmp_path)
    assert "HOME=/run/slurm-sft/" in script
    assert "HF_HUB_OFFLINE=1" in script
    assert "SFT_DATABASE" not in script and "SFT_TOKEN" not in script
    assert "SLURM_JOB_END_TIME" in script


@pytest.mark.parametrize(
    "record,expected",
    [
        ("CANCELLED by 65534|0|", State("cancelled", 0)),
        ("COMPLETED|80|cpu=16,mem=937G,node=1,gres/gpu=8,gres/gpu:h100=8", State("completed", 80)),
        ("NODE_FAIL|30|cpu=16,gres/gpu:h100=8", State("infra", 30)),
        ("COMPLETING|42|cpu=16,gres/gpu=8", State("pending_accounting", 41)),
    ],
)
def test_slurmdbd_allocation_records(cfg, monkeypatch, record, expected):
    a = Attempt(id="at_123", scheduler_id="1", elapsed=41)

    def account(*args):
        if args[0] == "squeue":
            return ""
        assert args[:4] == ("sacct", "-X", "-D", "-n")
        return "1|sft-at_123|" + record

    monkeypatch.setattr(sched, "command", account)
    assert Slurm(cfg).status(a, None) == expected

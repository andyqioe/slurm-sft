import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from sft.storage import read_json, write_json


def main(path):
    os.umask(0o077)
    with (path / "runner.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (path / "launched.json").exists():
            return
        spec = read_json(path / "run.json")
        assert spec["local"]
        start = time.time()
        write_json(path / "launched.json", {"start": start})
        cmd = [sys.executable]
        if spec["world"] > 1:
            cmd += [
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={spec['world']}",
            ]
        child = subprocess.Popen([*cmd, "-m", "sft.train", str(path)], start_new_session=True)
        while child.poll() is None:
            if read_json(path / "control.json", {}).get("action") == "cancel":
                phase = "cancelled"
            elif time.time() - start >= spec["wall_seconds"]:
                phase = "timeout"
            else:
                time.sleep(0.1)
                continue
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            break
        else:
            phase = "completed" if child.returncode == 0 else "failed"
        write_json(path / "terminal.json", dict(phase=phase, elapsed=int(time.time() - start)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

#!/usr/bin/python3 -I
"""Install under two names on the dedicated, exclusive SFT partition.

The root-owned parent is never writable by a job. The epilog can return an
error to let Slurm drain the node if any process or scratch data survives.
"""

import os
import pwd
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/run/slurm-sft")


def guard(root, job, uid, mode, check_gpu):
    if not job.isascii() or not job.isdecimal() or int(job) <= 0:
        raise ValueError("Expected a Slurm allocation ID")
    if (
        root.is_symlink()
        or not root.is_dir()
        or root.stat().st_uid != os.geteuid()
        or root.stat().st_mode & 0o022
    ):
        raise PermissionError("Invalid scratch parent")
    target = root / job
    if mode == "sft-prolog":
        if any(root.iterdir()):
            raise RuntimeError("Dirty or occupied node")
        check_gpu()
        target.mkdir(mode=0o700)
        os.chown(target, uid, pwd.getpwuid(uid).pw_gid)
    elif mode == "sft-epilog":
        if target.is_symlink() or not shutil.rmtree.avoids_symlink_attacks:
            raise PermissionError("Unsafe cleanup")
        if target.exists():
            shutil.rmtree(target)
        if any(root.iterdir()):
            raise RuntimeError("Node scratch not empty")
        check_gpu()
    else:
        raise ValueError("Invoke as sft-prolog or sft-epilog")


def idle():
    pids = subprocess.check_output(
        ["/usr/bin/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=20,
    )
    if pids.strip():
        raise RuntimeError("GPU processes remain on dedicated node")


if __name__ == "__main__":
    if os.geteuid() != 0:
        raise PermissionError("Run through slurmd")
    os.umask(0o022)
    ROOT.mkdir(mode=0o711, exist_ok=True)
    guard(
        ROOT,
        os.environ["SLURM_JOB_ID"],
        int(os.environ["SLURM_JOB_UID"]),
        Path(sys.argv[0]).name,
        idle,
    )

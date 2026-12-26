import json

import boto3
import pytest
from moto import mock_aws

from sft.checkpoints import Checkpoints
from sft.storage import Store, write_json


@pytest.mark.parametrize("s3", [False, True])
@mock_aws
def test_checkpoint_protocol(tmp_path, s3):
    bucket = "test-checkpoints" if s3 else ""
    if bucket:
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket=bucket)
    spec = {
        "storage": {"directory": str(tmp_path / "objects"), "bucket": bucket},
        "prefix": "tenants/alice/jobs/1",
        "attempt": "at_1",
        "world": 2,
        "fingerprint": "hash",
    }
    cp = Checkpoints(spec)
    source = tmp_path / "staging"
    source.mkdir()
    for name in cp.files:
        (source / name).write_bytes(b"private")
    for step in range(1, 5):
        write_json(source / "trainer_state.json", {"global_step": step})
        latest = cp.commit(source, step)
    assert len(cp.committed()) == 3
    cp.store.put(cp.root + "000000000005-partial/trainer_state.json", b"orphan")
    cp.store.put(latest + "rng_state_1.pth", b"corrupted")
    restored = cp.restore(tmp_path)
    assert json.loads((restored / "trainer_state.json").read_bytes())["global_step"] == 3
    assert "rng_state_0.pth" in cp.files
    with pytest.raises(RuntimeError, match="topology"):
        Checkpoints({**spec, "fingerprint": "other"}).restore(tmp_path)
    for folder in cp.committed():
        cp.store.delete(folder + "optimizer.pt")
    with pytest.raises(RuntimeError, match="intact"):
        cp.restore(tmp_path)
    cp.store.clear(cp.root)
    assert cp.store.keys(cp.root) == []


@mock_aws
def test_s3_upload_scope(tmp_path):
    bucket = "test-upload"
    boto3.client("s3", region_name="us-east-1").create_bucket(Bucket=bucket)
    store = Store(str(tmp_path), bucket)
    url = store.url("tenants/a/datasets/x/incoming", True)
    assert "/tenants/a/datasets/x/incoming" in url and "X-Amz-Expires=300" in url
    store.put("sample", b"abc")
    with pytest.raises(ValueError):
        store.get("sample", 2)

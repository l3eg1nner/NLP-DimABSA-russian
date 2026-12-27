import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture
def linux():
    if sys.platform != "linux":
        pytest.skip("llm_sft.supervise uses /proc and prctl, Linux only")


@pytest.fixture
def disk():
    pytest.importorskip("requests")
    from fake_yadisk import FakeDisk
    d = FakeDisk()
    yield d
    d.server.shutdown()


@pytest.fixture
def store(disk):
    return make_store(disk)


def make_store(disk, **kw):
    from fake_yadisk import TOKEN
    from yadisk_store import YaDiskStore
    opts = dict(api_url=disk.url, backoff=0.01, verify_seconds=2, part_bytes=1000, log=lambda m: None)
    return YaDiskStore(TOKEN, "DimABSA/exp/run", **{**opts, **kw})

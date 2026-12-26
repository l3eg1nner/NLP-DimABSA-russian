"""Integration with the team REST client and the reference HTTP fixture."""
import pytest
import requests

from fake_yadisk import FakeDisk, TOKEN
from llm_sft import checkpoint as backend
from yadisk_store import YaDiskError, YaDiskStore


def test_native_disk_probe_checkpoint_and_results(tmp_path, monkeypatch):
    disk = FakeDisk()
    monkeypatch.setattr(requests.utils, "getproxies", lambda: {})
    root = "nlp-project-DimABSA"
    storage = YaDiskStore(TOKEN, root, api_url=disk.url, backoff=.01, verify_seconds=1)
    try:
        assert storage.self_check(need_bytes=1, probe_bytes=4096)["upload_mb_s"] > 0
        assert not any("_probe" in name for name in disk.files)
        checkpoints = tmp_path / "checkpoint"
        checkpoints.mkdir()
        (checkpoints / "adapter.safetensors").write_bytes(b"synthetic adapter")
        storage.part_bytes = 8
        relative = "01_teleai_baseline/test/checkpoints/baseline/step-000001"
        backend.upload_bundle(storage, checkpoints, relative)
        assert f"{root}/{relative}/MANIFEST.json" in disk.files
        restored = tmp_path / "restored"
        backend.restore_checkpoint(storage, restored, relative, backend.inventory(checkpoints))
        assert (restored / "adapter.safetensors").read_bytes() == b"synthetic adapter"
        assert not backend.fetch_optional(storage, tmp_path / "missing", "no-such-file")
        disk.fail_times("GET /v1/disk/resources", f"{root}/unavailable", "403", 1)
        with pytest.raises(YaDiskError, match="403"):
            backend.fetch_optional(storage, tmp_path / "lost", "unavailable")
        storage.part_bytes = 1024 * 1024
        report = tmp_path / "demo_run"
        report.mkdir()
        (report / "metrics.json").write_text("{}")
        backend.pack_results(report, f"{root}/test")
        assert f"{root}/test/COMPLETED.json" not in disk.files
        backend.publish_results(storage, report, "test")
        assert f"{root}/test/demo_run_results.zip" in disk.files
        assert f"{root}/test/COMPLETED.json" in disk.files
        assert all(header is None for header in disk.auth_on_href)
        assert TOKEN not in repr(storage)
    finally:
        disk.server.shutdown()
        disk.server.server_close()

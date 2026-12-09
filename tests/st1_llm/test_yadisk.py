"""Integration with the team REST client and the reference HTTP fixture."""
import pytest
import requests

from fake_yadisk import FakeDisk, TOKEN
from st1_llm import storage as backend
from yadisk_store import YaDiskError, YaDiskStore


def test_native_disk_probe_checkpoint_and_results(tmp_path, monkeypatch):
    disk = FakeDisk()
    monkeypatch.setenv("YANDEX_DISK_TOKEN", TOKEN)
    monkeypatch.setattr(requests.utils, "getproxies", lambda: {})
    root = "nlp-project-DimABSA/ST1_LLM"

    def client(token, folder):
        assert token == TOKEN and folder == root
        return YaDiskStore(token, folder, api_url=disk.url, backoff=.01, verify_seconds=1)

    monkeypatch.setattr(backend, "YaDiskStore", client)
    storage = backend.Storage(f"yadisk:{root}")
    try:
        assert storage.yadisk.self_check(need_bytes=1, probe_bytes=4096)["upload_mb_s"] > 0
        assert not any("_probe" in name for name in disk.files)
        checkpoints = tmp_path / "checkpoint"
        checkpoints.mkdir()
        (checkpoints / "adapter.safetensors").write_bytes(b"synthetic adapter")
        storage.yadisk.part_bytes = 8
        relative = "01_teleai_baseline/test/run/resume/slot1"
        storage.upload_checkpoint(checkpoints, relative)
        assert f"{root}/{relative}/MANIFEST.json" in disk.files
        restored = tmp_path / "restored"
        storage.restore_checkpoint(restored, relative, backend.inventory(checkpoints))
        assert (restored / "adapter.safetensors").read_bytes() == b"synthetic adapter"
        assert not storage.get_optional(tmp_path / "missing", "no-such-file")
        disk.fail_times("GET /v1/disk/resources", f"{root}/unavailable", "403", 1)
        with pytest.raises(YaDiskError, match="403"):
            storage.get_optional(tmp_path / "lost", "unavailable")
        storage.yadisk.part_bytes = 1024 * 1024
        report = tmp_path / "demo_run"
        report.mkdir()
        (report / "metrics.json").write_text("{}")
        storage.pack_results(report, "test")
        assert f"{root}/test/COMPLETED.json" not in disk.files
        storage.finish(report, "test")
        assert f"{root}/test/demo_run_results.zip" in disk.files
        assert f"{root}/test/COMPLETED.json" in disk.files
        assert all(header is None for header in disk.auth_on_href)
        assert TOKEN not in repr(storage.yadisk)
    finally:
        disk.server.shutdown()
        disk.server.server_close()

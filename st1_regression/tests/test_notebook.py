"""Contract checks for the direct adaptations of the two reference notebooks."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import nbformat
import pytest


FILES = sorted(Path("experiments").glob("*/notebook.ipynb"))


@pytest.mark.parametrize("file", FILES)
def test_archive_has_no_project_url_and_bootstrap_stops(file):
    notebook = nbformat.read(file, as_version=4)
    scope = {}
    exec(notebook.cells[2].source, scope)
    assert scope["REPO_URL"] is None
    assert scope["REPO_REF"] == "exp/st1-llm"
    assert scope["YADISK_DIR"] == "nlp-project-DimABSA"
    assert not scope["SMOKE_TEST"]
    with pytest.raises(RuntimeError, match="ZIP отсутствует GitHub URL"):
        exec(notebook.cells[4].source, scope)


@pytest.mark.parametrize("file", FILES)
@pytest.mark.parametrize("failure", ["secret", "probe"])
def test_missing_yandex_access_stops_before_training(file, failure, monkeypatch):
    notebook = nbformat.read(file, as_version=4)
    colab = ModuleType("google.colab")
    calls = []

    def get_secret(name):
        calls.append(name)
        if failure == "secret":
            raise ValueError("unavailable")
        return "fixture-token"

    class FakeStore:
        def __init__(self, token, folder):
            assert token == "fixture-token"
            assert folder.startswith("nlp-project-DimABSA/")

    def denied(cfgs, stores):
        calls.append("probe")
        raise RuntimeError("API denied")

    colab.userdata = SimpleNamespace(get=get_secret)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    scope = {"cfg": SimpleNamespace(remote_root="nlp-project-DimABSA/01_test/run"),
             "YaDiskStore": FakeStore, "runner": SimpleNamespace(check_disk_early=denied)}
    expected = "Секрет YANDEX_DISK_TOKEN" if failure == "secret" else "API denied"
    with pytest.raises(RuntimeError, match=expected):
        exec(notebook.cells[7].source, scope)
    assert calls == (["YANDEX_DISK_TOKEN"] if failure == "secret" else ["YANDEX_DISK_TOKEN", "probe"])


def test_reference_supervisor_runs_st1_module_and_uploads_log(tmp_path):
    from directory_disk import DirectoryDisk
    from llm_sft import runner

    cfg = SimpleNamespace(run_dir=tmp_path / "run", args=("--help",))
    disk = DirectoryDisk(tmp_path / "disk")
    runner.run_stage(sys.executable, Path("src").resolve(), "preflight", cfg, "test-credential", disk)
    log = next((disk.path / "logs").glob("preflight_*.log"))
    assert "--yadisk-dir" in log.read_text(encoding="utf-8")
    assert "test-credential" not in log.read_text(encoding="utf-8")

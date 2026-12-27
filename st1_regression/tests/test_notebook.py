"""Static checks of the notebooks and a run of the stage supervisor."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import nbformat
import pytest

from llm_sft.config import STAGES

PROJECT = Path(__file__).resolve().parents[1]
LAUNCH = sorted((PROJECT / "experiments").glob("*/notebook.ipynb"))
ANALYSIS = sorted((PROJECT / "experiments").glob("*/analysis.ipynb"))


def cells(file):
    return [cell.source for cell in nbformat.read(file, as_version=4).cells if cell.cell_type == "code"]


def cell_with(file, text):
    (source,) = [source for source in cells(file) if text in source]
    return source


def test_every_stage_has_both_notebooks():
    assert [f.parent.name for f in LAUNCH] == [f.parent.name for f in ANALYSIS] == sorted(STAGES.values())


@pytest.mark.parametrize("file", LAUNCH + ANALYSIS, ids=lambda f: f"{f.parent.name}/{f.stem}")
def test_notebook_schema_and_python(file):
    notebook = nbformat.read(file, as_version=4)
    nbformat.validate(notebook)
    for source in cells(file):
        compile(source, str(file), "exec")
    if file in LAUNCH:
        assert all(cell.get("outputs", []) == [] for cell in notebook.cells)


@pytest.mark.parametrize("file", LAUNCH, ids=lambda f: f.parent.name)
def test_launch_configuration(file):
    scope = {}
    exec(cell_with(file, "REPO_URL ="), scope)
    assert STAGES[scope["CONFIG"]["stage"]] == file.parent.name
    assert "@" not in scope["REPO_URL"]
    assert not scope["SMOKE_TEST"]


@pytest.mark.parametrize("file", LAUNCH, ids=lambda f: f.parent.name)
@pytest.mark.parametrize("failure", ["secret", "probe"])
def test_missing_yandex_access_stops_before_training(file, failure, monkeypatch):
    calls = []

    def get_secret(name):
        calls.append(name)
        if failure == "secret":
            raise ValueError("unavailable")
        return "fixture-token"

    def denied(cfgs, stores):
        calls.append("probe")
        raise RuntimeError("API denied")

    colab = ModuleType("google.colab")
    colab.userdata = SimpleNamespace(get=get_secret)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    scope = {"cfg": SimpleNamespace(remote_root="folder/01_test/run"),
             "YaDiskStore": lambda token, folder: None, "runner": SimpleNamespace(check_disk_early=denied)}
    with pytest.raises(RuntimeError, match="YANDEX_DISK_TOKEN" if failure == "secret" else "API denied"):
        exec(cell_with(file, "check_disk_early"), scope)
    assert calls == (["YANDEX_DISK_TOKEN"] if failure == "secret" else ["YANDEX_DISK_TOKEN", "probe"])


@pytest.mark.skipif(sys.platform != "linux", reason="llm_sft.supervise uses /proc and prctl, Linux only")
def test_supervisor_runs_the_module_and_uploads_a_log_without_the_token(tmp_path):
    from directory_disk import DirectoryDisk
    from llm_sft import runner

    cfg = SimpleNamespace(run_dir=tmp_path / "run", args=("--help",))
    disk = DirectoryDisk(tmp_path / "disk")
    runner.run_stage(sys.executable, PROJECT / "src", "preflight", cfg, "test-credential", disk)
    log = next((disk.path / "logs").glob("preflight_*.log"))
    assert "--yadisk-dir" in log.read_text(encoding="utf-8")
    assert "test-credential" not in log.read_text(encoding="utf-8")

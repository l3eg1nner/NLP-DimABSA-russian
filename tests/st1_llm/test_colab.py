"""Execute every notebook cell against an isolated, simulated Colab boundary."""
import csv
import json
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import zipfile

import nbformat
import pytest
import torch

from st1_llm.hardware import GIB, gpu_status, resolve_profile
from st1_llm.protocol import STAGES


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("storage", ["drive", "yandex", "unavailable-yandex", "denied-yandex", "mirror"])
def test_run_all_from_empty_runtime(stage, storage, tmp_path, monkeypatch):
    file = next(Path("notebooks").glob(f"st1_{stage:02d}_*.ipynb"))
    cells = [cell.source for cell in nbformat.read(file, as_version=4).cells if cell.cell_type == "code"]

    calls, downloads = [], []
    colab = ModuleType("google.colab")
    colab.drive = SimpleNamespace(mount=lambda path: calls.append(("mount", path)))
    colab.files = SimpleNamespace(download=lambda path: downloads.append(Path(path)))
    class MissingSecret(Exception):
        pass
    class DeniedDisk(RuntimeError):
        pass

    def get_secret(name):
        calls.append(("secret", name))
        if name == "YANDEX_DISK_TOKEN" and storage == "unavailable-yandex":
            raise MissingSecret(name)
        return {"GITHUB_TOKEN": "synthetic-credential", "YANDEX_DISK_TOKEN": "test-token"}[name]

    class Disk:
        def __init__(self, token, root):
            assert token == "test-token" and root == "nlp-project-DimABSA/ST1_LLM"

        def listdir(self, relative):
            assert relative.startswith(STAGES[stage] + "/")
            return []

        def self_check(self, need_bytes):
            if storage == "denied-yandex":
                raise DeniedDisk("simulated 403")
            assert need_bytes > 0
            return {"free": 30e9, "upload_mb_s": 17}

    colab.userdata = SimpleNamespace(get=get_secret, SecretNotFoundError=MissingSecret,
                                     NotebookAccessError=MissingSecret)

    def simulate_phase(python, code_dir, phase, args, logs, *, token, store, relative):
        del python, code_dir, logs
        output = Path(args[args.index("--output") + 1])
        run_id = args[args.index("--run-id") + 1]
        destination = args[args.index("--storage") + 1]
        calls.append((phase, destination))
        options = json.loads(Path(args[args.index("--options") + 1]).read_text())
        assert options["mode"] == "full"
        assert options["profile"] == ("cpu" if stage == 2 else "auto")
        assert relative == f"{STAGES[stage]}/{run_id}"
        assert (token == "test-token") == (storage == "yandex")
        assert (store is not None) == (storage == "yandex")
        if phase == "pack":
            complete = output / relative
            with (complete / "results.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(["split", "corpus", "model", "variant", "RMSE_VA"])
                writer.writerow(["test", "rus_restaurant", "fixture", "raw", 1])
            with zipfile.ZipFile(complete / f"{run_id}_results.zip", "w") as archive:
                archive.write(complete / "results.csv", "results.csv")
        if phase == "archive":
            assert downloads and zipfile.is_zipfile(downloads[0])

    # The notebook loads only files cloned into its new runtime, even in this simulation.
    fixture = ModuleType("st1_colab_fixture")
    from st1_llm import runner
    fixture.runner = SimpleNamespace(
        fetch_external=lambda path: calls.append(("pinned data", path)),
        install_env=lambda venv, requirements: sys.executable,
        freeze=lambda python: "torch==2.8.0",
        run_stage=simulate_phase,
        show_metrics=runner.show_metrics,
        save_results=runner.save_results,
        browser_download=colab.files.download,
    )
    fixture.YaDiskStore = Disk
    fixture.YaDiskError = DeniedDisk
    for name in tuple(sys.modules):
        if name.split(".")[0] in {"st1_llm", "yadisk_store"}:
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "st1_colab_fixture", fixture)
    monkeypatch.setitem(sys.modules, "google.colab", colab)

    def run(cmd, **kwargs):
        cmd = tuple(cmd)
        if cmd[:2] == ("git", "clone"):
            target = Path(cmd[-1])
            assert not target.exists()
            assert "exp/st1-llm" in cmd
            assert "synthetic-credential" not in repr(cmd)
            if storage == "mirror":
                assert "--no-local" in cmd and "env" not in kwargs
            else:
                assert kwargs["env"]["GIT_CONFIG_VALUE_0"].startswith("Authorization: Basic ")
            (target / "src/st1_llm").mkdir(parents=True)
            (target / "src/st1_llm/__init__.py").touch()
            (target / "src/st1_llm/runner.py").write_text(
                "from st1_colab_fixture import runner\nglobals().update(vars(runner))\n")
            (target / "src/yadisk_store.py").write_text(
                "from st1_colab_fixture import YaDiskStore, YaDiskError\n")
            (target / "configs/st1_llm").mkdir(parents=True)
            (target / "configs/st1_llm/requirements.txt").touch()
        content = "https://github.com/Arnak101/nlp-project-DimABSA.git" if "get-url" in cmd else "a" * 40
        return SimpleNamespace(returncode=0, stdout=content + "\n")

    original_is_dir = Path.is_dir

    def is_dir(self):
        return str(self) == "/content/drive/MyDrive" or original_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **_: str(tmp_path))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * GIB))
    namespace = {}
    exec(cells[0], namespace)
    if storage in {"drive", "mirror"}:
        namespace["CONFIG"]["use_yadisk"] = False
    if storage == "mirror":
        namespace["REPO_DIR"] = str(tmp_path / "mirror")
        (Path(namespace["REPO_DIR"]) / ".git").mkdir(parents=True)
    try:
        for source in cells[1:]:
            exec(source, namespace)
    finally:
        for name in tuple(sys.modules):
            if name.split(".")[0] in {"st1_llm", "yadisk_store"}:
                del sys.modules[name]
    assert (("secret", "GITHUB_TOKEN") in calls) == (storage != "mirror")
    assert (("secret", "YANDEX_DISK_TOKEN") in calls) == (storage not in {"drive", "mirror"})
    assert ("mount", "/content/drive") in calls
    assert len(downloads) == 1
    destination = namespace["destination"]
    assert destination == ("yadisk:nlp-project-DimABSA/ST1_LLM" if storage == "yandex"
                           else namespace["DRIVE_DIR"])
    assert [phase for phase, target in calls if target == destination] == [
        "preflight", "train", "dev", "test", "pack", "archive"]


@pytest.mark.parametrize(("name", "profile"), [("NVIDIA A100-SXM4-40GB", "a100"),
                                               ("NVIDIA L4", "l4"), ("Tesla T4", "t4")])
def test_gpu_autodetection_and_insufficient_memory(name, profile, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: name)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: profile != "t4")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(
        name=name, major=7 if profile == "t4" else 8, minor=5 if profile == "t4" else 0,
        total_memory=40 * GIB))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (8 * GIB, 40 * GIB))
    assert resolve_profile("auto", 1) == profile
    with pytest.raises(RuntimeError, match="8.0 GiB"):
        gpu_status(profile, 1)
    if profile == "t4":
        with pytest.raises(RuntimeError, match="несовместим"):
            gpu_status("l4", 1)


def test_no_gpu_and_cpu_stage(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_profile("auto", 2) == "cpu"
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        resolve_profile("auto", 1)


def test_phase_stream_records_failure(tmp_path):
    from st1_llm.runner import run_stage

    (tmp_path / "scripts/st1_llm").mkdir(parents=True)
    (tmp_path / "scripts/st1_llm/run.py").write_text(
        "import sys; print('visible output'); print('visible error', file=sys.stderr); sys.exit(12)")
    logs = tmp_path / "logs"
    with pytest.raises(RuntimeError, match="fixture-phase, код 12"):
        run_stage(sys.executable, tmp_path, "fixture-phase", (), logs)
    assert next(logs.glob("*.log")).read_text().splitlines() == ["visible output", "visible error"]

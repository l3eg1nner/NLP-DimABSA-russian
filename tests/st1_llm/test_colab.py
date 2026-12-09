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
@pytest.mark.parametrize("storage", ["drive", "yandex", "unavailable-yandex"])
def test_run_all_from_empty_runtime(stage, storage, tmp_path, monkeypatch):
    file = next(Path("notebooks").glob(f"st1_{stage:02d}_*.ipynb"))
    cells = [cell.source for cell in nbformat.read(file, as_version=4).cells if cell.cell_type == "code"]

    colab = ModuleType("google.colab")
    colab.drive = SimpleNamespace(mount=lambda path: calls.append(("mount", path)))
    colab.files = SimpleNamespace(download=lambda path: downloads.append(Path(path)))
    class MissingSecret(Exception):
        pass

    def get_secret(name):
        calls.append(("secret", name))
        if name == "RCLONE_CONFIG" and storage == "unavailable-yandex":
            raise MissingSecret(name)
        return {"GITHUB_TOKEN": "synthetic-credential", "RCLONE_CONFIG": "synthetic-config"}[name]

    colab.userdata = SimpleNamespace(get=get_secret, SecretNotFoundError=MissingSecret,
                                     NotebookAccessError=MissingSecret)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    calls, downloads = [], []
    def run(cmd, **kwargs):
        cmd = tuple(cmd)
        calls.append(cmd)
        if cmd[:2] == ("git", "clone"):
            assert not Path(cmd[-1]).exists()
            Path(cmd[-1]).mkdir()
            if "exp/st1-llm" in cmd:
                assert "synthetic-credential" not in repr(cmd)
                assert kwargs["env"]["GIT_CONFIG_VALUE_0"].startswith("Authorization: Basic ")
                target = Path(cmd[-1]) / "src/st1_llm/colab.py"
                target.parent.mkdir(parents=True)
                shutil.copyfile("src/st1_llm/colab.py", target)
            else:
                assert "https://github.com/DimABSA/DimABSA2026" in cmd
                assert "env" not in kwargs
        return SimpleNamespace(returncode=0)

    def exists(self):
        return True if str(self) == "/content/drive/MyDrive" else original_is_dir(self)

    def launch(cmd, **kwargs):
        phase = cmd[3]
        output = Path(cmd[cmd.index("--output") + 1])
        run_id = cmd[cmd.index("--run-id") + 1]
        destination = cmd[cmd.index("--storage") + 1]
        calls.append((phase, destination))
        options = json.loads(Path(cmd[cmd.index("--options") + 1]).read_text())
        assert options["mode"] == "full"
        assert options["profile"] == ("cpu" if stage == 2 else "auto")
        assert Path(kwargs["cwd"]).is_dir()
        if phase == "test":
            assert "--defer-publish" in cmd
        if phase == "archive":
            complete = output / STAGES[stage] / run_id
            complete.mkdir(parents=True)
            with (complete / "results.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(["split", "corpus", "model", "variant", "RMSE_VA"])
                writer.writerow(["test", "rus_restaurant", "fixture", "raw", 1])
            with zipfile.ZipFile(complete / "results.zip", "w") as archive:
                archive.write(complete / "results.csv", "results.csv")

        from contextlib import nullcontext
        return nullcontext(SimpleNamespace(stdout=["simulated child log"], wait=lambda: 0))

    original_is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", exists)
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **_: str(tmp_path))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(subprocess, "check_output",
                        lambda cmd, **_: "2.8.0+cu126\n" if cmd[0] != "git" else "a" * 40 + "\n")

    monkeypatch.delenv("RCLONE_CONFIG", raising=False)
    namespace = {}
    exec(cells[0], namespace)
    if storage != "drive":
        namespace["STORAGE"] = "yandex"
    for source in cells[1:]:
        exec(source, namespace)
    assert ("secret", "GITHUB_TOKEN") in calls
    assert (("mount", "/content/drive") in calls) == (storage != "yandex")
    assert len(downloads) == 1
    assert zipfile.is_zipfile(downloads[0])
    destination = namespace["session"].destination
    assert (calls.index(("prepare", destination)) < calls.index(("test", destination)) <
            calls.index(("archive", destination)))
    if storage == "yandex":
        assert (tmp_path / "rclone.conf").stat().st_mode & 0o777 == 0o600
        monkeypatch.delenv("RCLONE_CONFIG", raising=False)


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
    from st1_llm.colab import Session

    session = Session(tmp_path, 1, "test-run", STAGES[1], {}, {})
    session.repo.mkdir()
    log = tmp_path / "phase.log"
    command = [sys.executable, "-u", "-c",
               "import sys; print('visible output'); print('visible error', file=sys.stderr); sys.exit(12)",
               "fixture-phase"]
    with pytest.raises(RuntimeError, match="fixture-phase"):
        session.stream("fixture-phase", command, log)
    assert log.read_text().splitlines() == ["visible output", "visible error"]

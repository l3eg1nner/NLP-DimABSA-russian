"""Ноутбук: формат, параметры, вызовы runner и первые ячейки на временной копии репозитория."""
import ast
import inspect
import json
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXP = "experiments/02_reproduce_mistral_st2"
OURS = ("llm_sft", "dimabsa", "yadisk_store")


@pytest.fixture(scope="module")
def notebook():
    return json.loads((ROOT / EXP / "notebook.ipynb").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cells(notebook):
    return {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}


def test_format(notebook, cells):
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.from_dict(notebook))
    for text in cells.values():
        assert "%%writefile" not in text
        ast.parse(text)


def test_config_cell_matches_run_config(cells):
    from llm_sft.config import RunConfig
    ns = {}
    exec(cells["config"], ns)
    full = RunConfig(yadisk_dir=ns["YADISK_DIR"], **ns["CONFIG"])
    smoke = RunConfig(smoke_test=True, yadisk_dir=ns["YADISK_DIR"], **ns["CONFIG"])
    assert ns["YADISK_DIR"] == "nlp-project-DimABSA" and full.remote_root.startswith("nlp-project-DimABSA/")
    assert ns["SMOKE_TEST"] is True and ns["REPO_DIR"] == "/content/drive/MyDrive/Colab-Notebooks/nlp-project-DimABSA"
    assert full.train_identity() == RunConfig().train_identity()
    assert full.run_name != smoke.run_name and "seed0" in full.run_name and "train_dev" in full.run_name
    assert 4.3e9 < full.disk_need_bytes() < 5e9 and full.disk_need_bytes(has_adapter=True) < 1e9
    # Быстрая проверка удаляет прошлый адаптер и обучает заново, место под чекпойнты ей нужно всегда.
    assert smoke.disk_need_bytes(has_adapter=True) == smoke.disk_need_bytes()
    # Повторное чтение быстрой конфигурации из файла ничего не меняет.
    assert RunConfig(**smoke.to_dict()).to_dict() == smoke.to_dict()


def test_runner_calls_match_signatures(cells):
    from llm_sft import runner
    calls = [n for text in cells.values() for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "runner"]
    assert {"train", "run_stage", "save_results"} <= {c.func.attr for c in calls}
    for c in calls:
        inspect.signature(getattr(runner, c.func.attr)).bind(*c.args, **{k.arg: k.value for k in c.keywords})


# ---------- Первые ячейки ----------
@pytest.fixture
def colab(tmp_path, cells, monkeypatch):
    """Временный репозиторий и подставной google.colab. run(имя) выполняет ячейку, /content заменён на tmp_path."""
    from fake_yadisk import TOKEN
    repo = tmp_path / "drive" / "MyDrive" / "Colab Notebooks" / "nlp-project-DimABSA"  # пробел в пути намеренно
    shutil.copytree(ROOT / "src", repo / "src")
    (repo / "src" / "llm_sft" / "__pycache__").mkdir(exist_ok=True)
    (repo / EXP).mkdir(parents=True)
    shutil.copy(ROOT / EXP / "requirements.txt", repo / EXP)
    mounted = []
    fake = SimpleNamespace(drive=SimpleNamespace(mount=mounted.append), userdata=SimpleNamespace(get=lambda name: TOKEN))
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(colab=fake))
    monkeypatch.setitem(sys.modules, "google.colab", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in OURS}
    ns = {}

    def run(name):
        exec(cells[name].replace("/content", str(tmp_path)), ns)
    run("config")
    ns["REPO_DIR"] = str(repo)
    ns["CONFIG"].update(work_dir=str(tmp_path / "runs"), models_dir=str(tmp_path / "models"))
    yield SimpleNamespace(run=run, ns=ns, repo=repo, root=tmp_path, mounted=mounted)
    for k in [k for k in sys.modules if k.split(".")[0] in OURS]:
        del sys.modules[k]
    sys.modules.update(saved)


def test_code_cell_uses_local_copy_and_refreshes(colab, capsys):
    colab.run("code")
    code_dir, runner = colab.ns["CODE_DIR"], colab.ns["runner"]
    assert colab.mounted == [str(colab.root / "drive")]
    assert Path(runner.__file__) == code_dir / "src" / "llm_sft" / "runner.py" and colab.repo not in code_dir.parents
    assert (code_dir / "requirements.txt").read_bytes() == (ROOT / EXP / "requirements.txt").read_bytes()
    first = colab.ns["version"]
    assert first["git_commit"] is None and first["code_sha256"][:12] in capsys.readouterr().out
    colab.run("code")
    assert colab.ns["version"] == first  # __pycache__ на хэш не влияет

    path = colab.repo / "src" / "llm_sft" / "runner.py"
    path.write_text(path.read_text(encoding="utf-8") + "\nMARK = 1\n", encoding="utf-8")
    (colab.repo / "src" / "dimabsa" / "shift.py").unlink()
    assert not hasattr(colab.ns["runner"], "MARK")
    colab.run("code")
    assert colab.ns["runner"].MARK == 1 and colab.ns["version"]["code_sha256"] != first["code_sha256"]
    assert not (code_dir / "src" / "dimabsa" / "shift.py").exists()  # удалённое в репозитории не остаётся в копии


def test_code_cell_explains_wrong_path(colab):
    colab.ns["REPO_DIR"] = wrong = str(colab.repo).replace("Colab Notebooks", "Colab-Notebooks")
    with pytest.raises(RuntimeError, match="Исправьте REPO_DIR.*с пробелом.*с дефисом") as e:
        colab.run("code")
    assert wrong in str(e.value)
    colab.ns["REPO_DIR"] = str(colab.repo)
    shutil.rmtree(colab.repo / "src" / "llm_sft")
    (colab.repo / EXP / "requirements.txt").unlink()
    with pytest.raises(RuntimeError, match=f"нет: src/llm_sft, {EXP}/requirements.txt.*обновлена"):
        colab.run("code")
    assert not (colab.root / "dimabsa02").exists()


def test_commit_is_recorded_and_broken_git_is_ignored(colab):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(colab.repo), *args],
                       check=True, capture_output=True)
    (colab.repo / ".gitignore").write_text("__pycache__/\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "x")
    colab.run("code")
    assert len(colab.ns["version"]["git_commit"]) == 40 and colab.ns["version"]["differs_from_commit"] is False
    (colab.repo / "src" / "new.py").write_text("")
    colab.run("code")
    assert colab.ns["version"]["differs_from_commit"] is True
    (colab.repo / ".git" / "HEAD").write_text("мусор")
    colab.run("code")
    assert colab.ns["version"]["git_commit"] is None


def test_checks_and_code_copy_in_archive(colab, disk, tmp_path, monkeypatch, capsys):
    """Ячейки карты и Яндекс Диска, затем этап: копия его кода и хэш попадают в папку запуска и в архив."""
    smi = tmp_path / "bin" / "nvidia-smi"
    smi.parent.mkdir()
    smi.write_text('#!/bin/sh\ncase "$1" in *name,memory.total*) echo "NVIDIA L4, 23034";; *) echo 0;; esac\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(smi.parent), prepend=":")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=2e11))
    colab.run("code")
    colab.ns["YaDiskStore"] = partial(colab.ns["YaDiskStore"], api_url=disk.url, backoff=0.01)
    colab.run("gpu")
    colab.run("yadisk")
    out = capsys.readouterr().out
    assert "профиль 24gb, физический батч 2" in out and "Пробный файл загружен, скачан и проверен" in out

    cfg, runner, sha = colab.ns["cfg"], colab.ns["runner"], colab.ns["version"]["code_sha256"]
    (colab.ns["CODE_DIR"] / "src" / "stage_mod.py").write_text("print('ok')\n")
    runner.run_stage(sys.executable, colab.ns["CODE_DIR"] / "src", "stage_mod", cfg)
    assert f"Код: {sha[:12]}" in next((cfg.run_dir / "logs").iterdir()).read_text(encoding="utf-8")
    for name in ("adapter/train_meta.json", "results_genseed0/metrics.json"):
        (cfg.run_dir / name).parent.mkdir()
        (cfg.run_dir / name).write_text("{}")
    archive = runner.pack_results(cfg)
    shutil.unpack_archive(archive, tmp_path / "un")
    copy = tmp_path / "un" / archive.stem / "code" / sha[:12]
    assert json.loads((copy / "code_version.json").read_text(encoding="utf-8"))["code_sha256"] == sha
    assert (copy / "requirements.txt").exists() and (copy / "src" / "llm_sft" / "train.py").exists()
    assert not list(copy.rglob("__pycache__"))

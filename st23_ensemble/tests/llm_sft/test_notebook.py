"""Ноутбуки 02, 03 и 05: формат, параметры, вызовы runner и первые ячейки на временной копии репозитория.

Ноутбук 02 уже выполнен и сохранён с выводами, в конец добавлены разделы с графиками: у него проверяются только ячейки
запуска. У 03 два записанных ноутбука с выводами (сиды 0 и 1), проверяются оба; выводы не мешают. Ноутбук 05 (rus ST3)
устроен как 03, выводов в нём нет.
"""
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
EXP02, EXP03 = "experiments/02_reproduce_mistral_st2", "experiments/03_mistral_gemma_train_only_st2"
EXP03_SEED0, EXP03_SEED1 = f"{EXP03}/notebook_gemma_mistral_seed0.ipynb", f"{EXP03}/notebook_gemma_mistral_seed1.ipynb"
EXP05 = "experiments/05_mistral_gemma_ensemble_st3"
EXP05_NB = f"{EXP05}/notebook_st3.ipynb"
NOTEBOOKS = {EXP02: f"{EXP02}/notebook.ipynb", EXP03_SEED0: EXP03_SEED0, EXP03_SEED1: EXP03_SEED1, EXP05_NB: EXP05_NB}
# Папка эксперимента на Яндекс Диске. У 03 она называется по-старому: там лежат веса, новые запуски должны их находить.
DISK_DIR = {EXP02: "02_reproduce_mistral_st2", EXP03: "03_train_only_st2", EXP05: "05_st3_train_only"}
REQUIREMENTS = f"{EXP02}/requirements.txt"  # общий файл: версии те же
OURS = ("llm_sft", "dimabsa", "plots", "yadisk_store")
L4, A100 = "NVIDIA L4, 23034", "NVIDIA A100-SXM4-40GB, 40960"


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=[EXP02, EXP03_SEED0, EXP03_SEED1, EXP05_NB])
def nb_key(request):
    return request.param


@pytest.fixture(scope="module")
def exp(nb_key):
    return {EXP02: EXP02, EXP05_NB: EXP05}.get(nb_key, EXP03)


@pytest.fixture(scope="module")
def notebook(nb_key):
    return load(NOTEBOOKS[nb_key])


@pytest.fixture(scope="module")
def cells(notebook):
    return {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}


def test_format(notebook, cells):
    nbformat = pytest.importorskip("nbformat")
    nb = json.loads(json.dumps(notebook))
    for c in nb["cells"]:  # Colab иногда пишет metadata в потоковый вывод, схема nbformat этого не допускает
        for o in c.get("outputs", []):
            if o["output_type"] == "stream":
                o.pop("metadata", None)
    nbformat.validate(nbformat.from_dict(nb))
    for text in cells.values():
        assert "%%writefile" not in text
        ast.parse(text)


def test_config_cell_matches_run_config(cells, exp):
    from llm_sft.config import RunConfig
    ns = {}
    exec(cells["config"], ns)
    model = ns["MODELS"]["gemma"] if exp != EXP02 else {}
    full = RunConfig(yadisk_dir=ns["YADISK_DIR"], **ns["CONFIG"], **model)
    smoke = RunConfig(smoke_test=True, yadisk_dir=ns["YADISK_DIR"], **ns["CONFIG"], **model)
    assert ns["YADISK_DIR"] == "nlp-project-DimABSA" and full.remote_root.startswith(f"nlp-project-DimABSA/{DISK_DIR[exp]}/")
    assert ns["REPO_DIR"] == "/content/drive/MyDrive/Colab-Notebooks/nlp-project-DimABSA"
    assert full.run_name != smoke.run_name
    # Быстрая проверка удаляет прошлый адаптер и обучает заново, место под чекпойнты ей нужно всегда.
    assert smoke.disk_need_bytes(has_adapter=True) == smoke.disk_need_bytes()
    # Повторное чтение быстрой конфигурации из файла ничего не меняет.
    assert RunConfig(**smoke.to_dict()).to_dict() == smoke.to_dict()
    if exp == EXP02:
        assert full.train_identity() == RunConfig().train_identity() and "seed0" in full.run_name and "train_dev" in full.run_name
        assert 4.3e9 < full.disk_need_bytes() < 5e9 and full.disk_need_bytes(has_adapter=True) < 1e9


def test_notebooks_03_differ_only_in_runs():
    """Записанные ноутбуки 03 различаются только списком RUNS, в CONFIG нет полей, которых не знает RunConfig."""
    def code(path):
        nb = load(path)
        assert not (ROOT / EXP03 / "notebook.ipynb").exists() and "runs" in [c.get("id") for c in nb["cells"]]
        return [[line for line in c["source"] if not line.startswith("RUNS = ")]
                for c in nb["cells"] if c["cell_type"] == "code"]
    assert code(EXP03_SEED0) == code(EXP03_SEED1)
    for path, seed in ((EXP03_SEED0, 0), (EXP03_SEED1, 1)):
        ns = {}
        exec(next("".join(c["source"]) for c in load(path)["cells"] if c.get("id") == "config"), ns)
        assert ns["RUNS"] == [("gemma", seed), ("mistral", seed)] and "allow_small_gpu" not in ns["CONFIG"]


def test_notebook_05_gen_seeds_and_config_match_run_py():
    """Сиды генерации и параметры ноутбука 05 те же, что проверяет run.py: иначе run.py не примет архивы."""
    from llm_sft.config import RunConfig
    ns = {}
    exec(next("".join(c["source"]) for c in load(EXP05_NB)["cells"] if c.get("id") == "config"), ns)
    cfg05 = load(f"{EXP05}/config.json")
    role = {("mistral", 0): "M0", ("mistral", 1): "M1", ("gemma", 0): "G0", ("gemma", 1): "G1"}
    assert sorted(ns["RUNS"]) == sorted(role) and ns["SMOKE_TEST"] is False and ns["AUTO_DISCONNECT"] is False
    for (name, seed), r in role.items():
        params = {**ns["CONFIG"], **ns["MODELS"][name]}
        cfg = RunConfig(**{**params, "gen_seed": params["gen_seed"] + seed}, seed=seed)  # так считает runner.plan_runs
        want = cfg05["runs"][r]
        assert (cfg.model_key, cfg.seed, cfg.n_samples, cfg.gen_seed) == (want["model_key"], want["seed"], want["n_samples"], want["gen_seed"])
        assert ns["GEN_SEEDS"][name, seed] == cfg.gen_seed
        assert all(getattr(cfg, k) == v for k, v in cfg05["run_requirements"].items())
        assert f"_st3_train_only_seed{seed}" in cfg.run_name and cfg.remote_root.startswith("nlp-project-DimABSA/05_st3_train_only/")
    assert len(set(ns["GEN_SEEDS"].values())) == 4 and not set(ns["GEN_SEEDS"].values()) & {0, 100, 101, 200, 201}
    # Окно генерации 1280 и быстрая проверка на длинных примерах заданы только в ноутбуке 05: ST2 работает как раньше.
    assert ns["CONFIG"]["max_model_len"] == 1280 and ns["CONFIG"]["smoke_longest"] is True
    assert RunConfig().max_model_len == 1024 and RunConfig().smoke_longest is False
    for path in (EXP03_SEED0, EXP03_SEED1, NOTEBOOKS[EXP02]):
        old = {}
        exec(next("".join(c["source"]) for c in load(path)["cells"] if c.get("id") == "config"), old)
        assert old["CONFIG"]["max_model_len"] == 1024 and "smoke_longest" not in old["CONFIG"]


def test_notebook_05_rejects_unknown_run(colab, monkeypatch):
    """Запуск не из GEN_SEEDS (сид обучения 2) ячейка gpu останавливает до скачивания моделей."""
    if colab.exp != EXP05:
        pytest.skip("только ноутбук 05")
    from llm_sft import runner
    colab.run("code")
    monkeypatch.setattr(colab.ns["runner"], "plan_runs", lambda runs, models, smoke, **kw: [
        runner.RunConfig(**{**kw, **models[n], "gen_seed": models[n]["gen_seed"] + s}, seed=s) for n, s in runs])
    colab.ns["RUNS"] = [("mistral", 2)]
    with pytest.raises(RuntimeError, match="сид генерации 302, в GEN_SEEDS None"):
        colab.run("gpu")


def test_runner_calls_match_signatures(cells, exp):
    from llm_sft import runner
    calls = [n for text in cells.values() for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "runner"]
    expected = {"train", "run_stage", "save_results"} if exp == EXP02 else {"plan_runs", "check_disk_early", "run_all"}
    assert expected <= {c.func.attr for c in calls}
    for c in calls:
        inspect.signature(getattr(runner, c.func.attr)).bind(*c.args, **{k.arg or "extra": k.value for k in c.keywords})


# ---------- Первые ячейки ----------
@pytest.fixture
def colab(tmp_path, cells, exp, monkeypatch):
    """Временный репозиторий и подставной google.colab. run(имя) выполняет ячейку, /content заменён на tmp_path."""
    from fake_yadisk import TOKEN
    repo = tmp_path / "drive" / "MyDrive" / "Colab Notebooks" / "nlp-project-DimABSA"  # пробел в пути намеренно
    shutil.copytree(ROOT / "src", repo / "src")
    (repo / "src" / "llm_sft" / "__pycache__").mkdir(exist_ok=True)
    (repo / REQUIREMENTS).parent.mkdir(parents=True)
    shutil.copy(ROOT / REQUIREMENTS, repo / REQUIREMENTS)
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
    yield SimpleNamespace(run=run, ns=ns, repo=repo, root=tmp_path, mounted=mounted, exp=exp)
    for k in [k for k in sys.modules if k.split(".")[0] in OURS]:
        del sys.modules[k]
    sys.modules.update(saved)


def test_code_cell_uses_local_copy_and_refreshes(colab, capsys):
    colab.run("code")
    code_dir, runner = colab.ns["CODE_DIR"], colab.ns["runner"]
    assert colab.mounted == [str(colab.root / "drive")]
    assert Path(runner.__file__) == code_dir / "src" / "llm_sft" / "runner.py" and colab.repo not in code_dir.parents
    assert (code_dir / "requirements.txt").read_bytes() == (ROOT / REQUIREMENTS).read_bytes()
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
    (colab.repo / REQUIREMENTS).unlink()
    with pytest.raises(RuntimeError, match=f"нет: src/llm_sft, .*{REQUIREMENTS}.*обновлена"):
        colab.run("code")
    assert not list(colab.root.glob("dimabsa0*"))


@pytest.mark.parametrize("nb_key", [EXP03_SEED0], indirect=True)
def test_code_cell_explains_half_updated_repo(colab):
    for name in ("src/llm_sft/adapter_store.py", "src/plots.py"):
        (colab.repo / name).unlink()
    with pytest.raises(RuntimeError, match="нет: src/llm_sft/adapter_store.py, src/plots.py.*обновлена"):
        colab.run("code")
    assert not list(colab.root.glob("dimabsa0*"))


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
    smi.write_text('#!/bin/sh\ncase "$1" in *name,memory.total*) echo "$GPU";; *) echo 0;; esac\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(smi.parent), prepend=":")
    monkeypatch.setenv("GPU", L4)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=2e11))
    colab.run("code")
    colab.ns["YaDiskStore"] = partial(colab.ns["YaDiskStore"], api_url=disk.url, backoff=0.01)
    if colab.exp != EXP02:  # в списке есть Gemma: на L4 проверенный профиль, затем A100
        colab.run("gpu")
        out = capsys.readouterr().out
        assert "профиль 24gb-gemma, физический батч 1" in out
        assert ("для ST3 память не проверена" in out) if colab.exp == EXP05 else ("помещается, но долго" in out)
        assert ("весь запуск около 7.5 ч" in out) is (colab.exp != EXP05)  # цифры ST2 для ST3 не печатаются
        monkeypatch.setenv("GPU", A100)
    colab.run("gpu")
    colab.run("yadisk")
    out = capsys.readouterr().out
    assert ("профиль 24gb, физический батч 2" if colab.exp == EXP02 else "профиль 40gb, физический батч 4") in out
    assert "Пробный файл загружен, скачан и проверен" in out

    cfg, runner, sha = colab.ns["cfg"] if colab.exp == EXP02 else colab.ns["cfgs"][0], colab.ns["runner"], colab.ns["version"]["code_sha256"]
    (colab.ns["CODE_DIR"] / "src" / "stage_mod.py").write_text("print('ok')\n")
    runner.run_stage(sys.executable, colab.ns["CODE_DIR"] / "src", "stage_mod", cfg)
    assert f"Код: {sha[:12]}" in next((cfg.run_dir / "logs").iterdir()).read_text(encoding="utf-8")
    for name in ("adapter/train_meta.json", f"results_genseed{cfg.gen_seed}/metrics.json"):
        (cfg.run_dir / name).parent.mkdir()
        (cfg.run_dir / name).write_text("{}")
    archive = runner.pack_results(cfg)
    shutil.unpack_archive(archive, tmp_path / "un")
    copy = tmp_path / "un" / archive.stem / "code" / sha[:12]
    assert json.loads((copy / "code_version.json").read_text(encoding="utf-8"))["code_sha256"] == sha
    assert (copy / "requirements.txt").exists() and (copy / "src" / "llm_sft" / "train.py").exists()
    assert not list(copy.rglob("__pycache__"))


def test_plot_loss_signature():
    pytest.importorskip("matplotlib")
    import plots
    fig = plots.plot_loss([{"step": s, "loss": 1 / s, "grad_norm": 0.1, "lr": 1e-4} for s in range(1, 7)], 3,
                          val_history=[{"step": 3, "loss": 0.5}, {"step": 6, "loss": 0.4}])
    assert type(fig).__name__ == "Figure"

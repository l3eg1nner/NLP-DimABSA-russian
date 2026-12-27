"""Training notebooks 02, 03 and 05: format, parameters, runner calls and the first cells on a temporary copy of the repository."""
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
EXP02, EXP03, EXP05 = ("experiments/02_reproduce_mistral_st2", "experiments/03_mistral_gemma_train_only_st2",
                       "experiments/05_mistral_gemma_ensemble_st3")
NOTEBOOK = "train_and_generate.ipynb"
# Experiment folder on Yandex Disk: the weights are stored there and new runs must find them.
DISK_DIR = {EXP02: "02_reproduce_mistral_st2", EXP03: "03_train_only_st2", EXP05: "05_st3_train_only"}
REQUIREMENTS = "requirements-train.txt"
OURS = ("llm_sft", "dimabsa", "plots", "yadisk_store")
L4, A100 = "NVIDIA L4, 23034", "NVIDIA A100-SXM4-40GB, 40960"


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def config_cell(exp):
    ns = {}
    exec(next("".join(c["source"]) for c in load(f"{exp}/{NOTEBOOK}")["cells"] if c.get("id") == "config"), ns)
    return ns


@pytest.fixture(scope="module", params=[EXP02, EXP03, EXP05])
def exp(request):
    return request.param


@pytest.fixture(scope="module")
def notebook(exp):
    return load(f"{exp}/{NOTEBOOK}")


@pytest.fixture(scope="module")
def cells(notebook):
    return {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}


def test_format(notebook, cells):
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.from_dict(json.loads(json.dumps(notebook))))
    for text in cells.values():
        assert "%%writefile" not in text
        ast.parse(text)
    for c in notebook["cells"]:  # stored without outputs and without metadata of the session
        assert c["metadata"] == {} and not c.get("outputs") and c.get("execution_count") is None


def test_config_cell_matches_run_config(cells, exp):
    from llm_sft.config import RunConfig
    ns = {}
    exec(cells["config"], ns)
    model = ns["MODELS"]["gemma"] if exp != EXP02 else {}
    full = RunConfig(yadisk_dir=ns["YADISK_DIR"], **ns["CONFIG"], **model)
    smoke = RunConfig(smoke_test=True, yadisk_dir=ns["YADISK_DIR"], **ns["CONFIG"], **model)
    assert ns["YADISK_DIR"] == "nlp-project-DimABSA" and full.remote_root.startswith(f"nlp-project-DimABSA/{DISK_DIR[exp]}/")
    assert ns["REPO_DIR"] == "/content/nlp-project-DimABSA" and ns["REPO_URL"].endswith("/nlp-project-DimABSA.git")
    assert full.run_name != smoke.run_name
    # The smoke test deletes the previous adapter and trains again, so it always needs space for checkpoints.
    assert smoke.disk_need_bytes(has_adapter=True) == smoke.disk_need_bytes()
    # Reading the smoke configuration from a file again changes nothing.
    assert RunConfig(**smoke.to_dict()).to_dict() == smoke.to_dict()
    if exp == EXP02:
        assert full.train_identity() == RunConfig().train_identity() and "seed0" in full.run_name and "train_dev" in full.run_name
        assert 4.3e9 < full.disk_need_bytes() < 5e9 and full.disk_need_bytes(has_adapter=True) < 1e9


def test_notebook_03_runs():
    ns = config_cell(EXP03)
    assert ns["RUNS"] == [("gemma", 0), ("mistral", 0), ("gemma", 1), ("mistral", 1)] and "allow_small_gpu" not in ns["CONFIG"]


def test_notebook_05_gen_seeds_and_config_match_run_py():
    """The generation seeds and parameters of notebook 05 are those checked by run.py, otherwise run.py rejects the runs."""
    from llm_sft.config import RunConfig
    ns = config_cell(EXP05)
    cfg05 = load(f"{EXP05}/config.json")
    role = {("mistral", 0): "M0", ("mistral", 1): "M1", ("gemma", 0): "G0", ("gemma", 1): "G1"}
    assert sorted(ns["RUNS"]) == sorted(role) and ns["SMOKE_TEST"] is False and ns["AUTO_DISCONNECT"] is False
    for (name, seed), r in role.items():
        params = {**ns["CONFIG"], **ns["MODELS"][name]}
        cfg = RunConfig(**{**params, "gen_seed": params["gen_seed"] + seed}, seed=seed)  # as in runner.plan_runs
        want = cfg05["runs"][r]
        assert (cfg.model_key, cfg.seed, cfg.n_samples, cfg.gen_seed) == (want["model_key"], want["seed"], want["n_samples"], want["gen_seed"])
        assert ns["GEN_SEEDS"][name, seed] == cfg.gen_seed
        assert all(getattr(cfg, k) == v for k, v in cfg05["run_requirements"].items())
        assert f"_st3_train_only_seed{seed}" in cfg.run_name and cfg.remote_root.startswith("nlp-project-DimABSA/05_st3_train_only/")
    assert len(set(ns["GEN_SEEDS"].values())) == 4 and not set(ns["GEN_SEEDS"].values()) & {0, 100, 101, 200, 201}
    # The generation window 1280 and the smoke test on long examples are set only in notebook 05: ST2 is not affected.
    assert ns["CONFIG"]["max_model_len"] == 1280 and ns["CONFIG"]["smoke_longest"] is True
    assert RunConfig().max_model_len == 1024 and RunConfig().smoke_longest is False
    for other in (EXP02, EXP03):
        config = config_cell(other)["CONFIG"]
        assert config["max_model_len"] == 1024 and "smoke_longest" not in config


def test_notebook_05_rejects_unknown_run(colab, monkeypatch):
    """A run not listed in GEN_SEEDS (training seed 2) is stopped by the gpu cell before the models are downloaded."""
    if colab.exp != EXP05:
        pytest.skip("notebook 05 only")
    from llm_sft import runner
    colab.run("code")
    monkeypatch.setattr(colab.ns["runner"], "plan_runs", lambda runs, models, smoke, **kw: [
        runner.RunConfig(**{**kw, **models[n], "gen_seed": models[n]["gen_seed"] + s}, seed=s) for n, s in runs])
    colab.ns["RUNS"] = [("mistral", 2)]
    with pytest.raises(RuntimeError, match="generation seed 302, GEN_SEEDS has None"):
        colab.run("gpu")


def test_runner_calls_match_signatures(cells, exp):
    from llm_sft import runner
    calls = [n for text in cells.values() for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "runner"]
    expected = {"train", "run_stage", "save_results"} if exp == EXP02 else {"plan_runs", "check_disk_early", "run_all"}
    assert expected <= {c.func.attr for c in calls}
    for c in calls:
        inspect.signature(getattr(runner, c.func.attr)).bind(*c.args, **{k.arg or "extra": k.value for k in c.keywords})


# ---------- First cells ----------
@pytest.fixture
def colab(tmp_path, cells, exp, monkeypatch):
    """A temporary repository and a fake google.colab. run(name) executes a cell with /content replaced by tmp_path."""
    from fake_yadisk import TOKEN
    top = tmp_path / "my copies" / "nlp-project-DimABSA"  # the space in the path is deliberate
    repo = top / "st23_ensemble"
    shutil.copytree(ROOT / "src", repo / "src")
    (repo / "src" / "llm_sft" / "__pycache__").mkdir(exist_ok=True)
    shutil.copy(ROOT / REQUIREMENTS, repo / REQUIREMENTS)
    fake = SimpleNamespace(userdata=SimpleNamespace(get=lambda name: TOKEN))
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(colab=fake))
    monkeypatch.setitem(sys.modules, "google.colab", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in OURS}
    ns = {}

    def run(name):
        exec(cells[name].replace("/content", str(tmp_path)), ns)
    run("config")
    ns["REPO_DIR"] = str(top)
    ns["CONFIG"].update(work_dir=str(tmp_path / "runs"), models_dir=str(tmp_path / "models"))
    yield SimpleNamespace(run=run, ns=ns, top=top, repo=repo, root=tmp_path, exp=exp)
    for k in [k for k in sys.modules if k.split(".")[0] in OURS]:
        del sys.modules[k]
    sys.modules.update(saved)


def commit_all(top):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(top), *args], check=True, capture_output=True)
    (top / ".gitignore").write_text("__pycache__/\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "x")


def test_code_cell_uses_local_copy_and_refreshes(colab, capsys):
    colab.run("code")
    code_dir, runner = colab.ns["CODE_DIR"], colab.ns["runner"]
    assert Path(runner.__file__) == code_dir / "src" / "llm_sft" / "runner.py" and colab.repo not in code_dir.parents
    assert (code_dir / "requirements.txt").read_bytes() == (ROOT / REQUIREMENTS).read_bytes()
    first = colab.ns["version"]
    assert first["git_commit"] is None and first["code_sha256"][:12] in capsys.readouterr().out
    colab.run("code")
    assert colab.ns["version"] == first  # __pycache__ does not affect the hash

    path = colab.repo / "src" / "llm_sft" / "runner.py"
    path.write_text(path.read_text(encoding="utf-8") + "\nMARK = 1\n", encoding="utf-8")
    (colab.repo / "src" / "dimabsa" / "shift.py").unlink()
    assert not hasattr(colab.ns["runner"], "MARK")
    colab.run("code")
    assert colab.ns["runner"].MARK == 1 and colab.ns["version"]["code_sha256"] != first["code_sha256"]
    assert not (code_dir / "src" / "dimabsa" / "shift.py").exists()  # a file deleted in the repository is not left in the copy


def test_code_cell_clones_missing_repository(colab):
    commit_all(colab.top)
    colab.ns.update(REPO_URL=colab.top.as_uri(), REPO_DIR=str(colab.root / "clone"))
    colab.run("code")
    assert colab.ns["repo"] == colab.root / "clone" / "st23_ensemble" and colab.ns["repo"].is_dir()
    assert len(colab.ns["version"]["git_commit"]) == 40


def test_code_cell_explains_incomplete_repo(colab):
    shutil.rmtree(colab.repo / "src" / "llm_sft")
    (colab.repo / REQUIREMENTS).unlink()
    with pytest.raises(RuntimeError, match=f"Missing in .*: src/llm_sft, .*{REQUIREMENTS}.*REPO_DIR.*up to date"):
        colab.run("code")
    assert not list(colab.root.glob("dimabsa0*"))


@pytest.mark.parametrize("exp", [EXP03], indirect=True)
def test_code_cell_explains_half_updated_repo(colab):
    for name in ("src/llm_sft/adapter_store.py", "src/plots.py"):
        (colab.repo / name).unlink()
    with pytest.raises(RuntimeError, match="Missing in .*: src/llm_sft/adapter_store.py, src/plots.py.*up to date"):
        colab.run("code")
    assert not list(colab.root.glob("dimabsa0*"))


def test_commit_is_recorded_and_broken_git_is_ignored(colab):
    commit_all(colab.top)
    colab.run("code")
    assert len(colab.ns["version"]["git_commit"]) == 40 and colab.ns["version"]["differs_from_commit"] is False
    (colab.repo / "src" / "new.py").write_text("")
    colab.run("code")
    assert colab.ns["version"]["differs_from_commit"] is True
    (colab.top / ".git" / "HEAD").write_text("garbage")
    colab.run("code")
    assert colab.ns["version"]["git_commit"] is None


@pytest.mark.usefixtures("linux")
def test_checks_and_code_copy_in_archive(colab, disk, tmp_path, monkeypatch, capsys):
    """GPU and Yandex Disk cells, then a stage: a copy of its code and the hash go to the run folder and to the archive."""
    smi = tmp_path / "bin" / "nvidia-smi"
    smi.parent.mkdir()
    smi.write_text('#!/bin/sh\ncase "$1" in *name,memory.total*) echo "$GPU";; *) echo 0;; esac\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(smi.parent), prepend=":")
    monkeypatch.setenv("GPU", L4)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=2e11))
    colab.run("code")
    colab.ns["YaDiskStore"] = partial(colab.ns["YaDiskStore"], api_url=disk.url, backoff=0.01)
    if colab.exp != EXP02:  # the list contains Gemma: the verified profile on L4, then A100
        colab.run("gpu")
        out = capsys.readouterr().out
        assert "profile 24gb-gemma, physical batch 1" in out
        assert ("memory for ST3 is not verified" in out) if colab.exp == EXP05 else ("fits L4 but is slow" in out)
        assert ("about 7.5 h for the whole run" in out) is (colab.exp != EXP05)  # ST2 figures are not printed for ST3
        monkeypatch.setenv("GPU", A100)
    colab.run("gpu")
    colab.run("yadisk")
    out = capsys.readouterr().out
    assert ("profile 24gb, physical batch 2" if colab.exp == EXP02 else "profile 40gb, physical batch 4") in out
    assert "Trial file uploaded, downloaded and verified" in out

    cfg, runner, sha = colab.ns["cfg"] if colab.exp == EXP02 else colab.ns["cfgs"][0], colab.ns["runner"], colab.ns["version"]["code_sha256"]
    (colab.ns["CODE_DIR"] / "src" / "stage_mod.py").write_text("print('ok')\n")
    runner.run_stage(sys.executable, colab.ns["CODE_DIR"] / "src", "stage_mod", cfg)
    assert f"Code: {sha[:12]}" in next((cfg.run_dir / "logs").iterdir()).read_text(encoding="utf-8")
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

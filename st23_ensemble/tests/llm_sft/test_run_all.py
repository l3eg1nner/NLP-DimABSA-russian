"""Ноутбук 03: четыре запуска подряд. Ячейки выполняются целиком, этапы, карта и google.colab подставные.

Ячейки берутся из записанного ноутбука сида 0 (код ячеек у двух записанных ноутбуков одинаковый, см. test_notebook),
RUNS по умолчанию подставляется полный список из четырёх запусков.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_sft import runner
from llm_sft.config import RunConfig

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "experiments/03_mistral_gemma_train_only_st2/notebook_gemma_mistral_seed0.ipynb"
CELLS = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"}
L4, A100 = ("NVIDIA L4", 22.5), ("NVIDIA A100-SXM4-40GB", 40.0)
GEMMA, MISTRAL = "gemma-3-27b_rus-restaurant_st2_train_only_seed", "mistral-small-3.2-24b_rus-restaurant_st2_train_only_seed"
# Имя запуска, gen_seed, число ответов. Менять нельзя: по ним находятся уже сделанные запуски.
EXPECTED = [(GEMMA + "0", 200, 15), (MISTRAL + "0", 100, 30), (GEMMA + "1", 201, 15), (MISTRAL + "1", 101, 30)]
NAMES = [e[0] for e in EXPECTED]
ALL_RUNS = [("gemma", 0), ("mistral", 0), ("gemma", 1), ("mistral", 1)]


@pytest.fixture
def nb(tmp_path, monkeypatch):
    """run() выполняет ячейки после «code». fail — {(имя запуска, этап): исключение}, events — что происходило."""
    events, fail, shown = [], {}, []

    def event(cfg, what):
        events.append((cfg.run_name, what))
        if (cfg.run_name, what) in fail:
            raise fail[cfg.run_name, what]

    def run_stage(python, src, module, cfg, args=(), token=None, store=None):
        what = module.split(".")[-1]
        event(cfg, what)
        (cfg.run_dir / "logs").mkdir(exist_ok=True)
        if what == "train":
            (cfg.run_dir / "adapter").mkdir(exist_ok=True)
            (cfg.run_dir / "checkpoints").mkdir(exist_ok=True)
            (cfg.run_dir / "adapter" / "train_meta.json").write_text(json.dumps(
                {"history": [{"step": 1, "loss": 1.0}], "steps_per_epoch": 1, "val_history": [{"step": 1, "loss": 2.0}]}))
        elif what == "finalize":
            def votes(n, f1):
                return {"threshold": n // 2 + 1, "predicted_tuples": 1, "official": {"cF1": f1, "cPrecision": f1, "cRecall": f1}}
            splits = {s: {"official": votes(15, f1)["official"], "sentences": 1, "dropped_tuples": {}, "answers_without_tuples": 0,
                          "mean_distinct_texts_per_sentence": 1, "by_votes": {str(n): votes(n, f1 if i == 0 else 0.9)
                                                                             for i, n in enumerate(cfg.vote_sizes)}}
                      for s, f1 in (("dev", 0.51), ("test", 0.56))}
            out = cfg.run_dir / f"results_genseed{cfg.gen_seed}"
            out.mkdir(exist_ok=True)
            (out / "metrics.json").write_text(json.dumps({"splits": splits, "published_test_cf1": 0.5}))

    def download(script, timeout_sec):
        name = next(n for n in NAMES if n in script)
        events.append((name + ("_smoke" if "_smoke" in script else ""), "download"))
        return nb.reply
    colab = SimpleNamespace(output=SimpleNamespace(eval_js=download), userdata=SimpleNamespace(get=lambda name: "token"),
                            files=SimpleNamespace(download=lambda path: events.append((Path(path).name, "files.download"))))
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(colab=colab))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "IPython", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(display=shown.append))
    monkeypatch.setitem(sys.modules, "plots", SimpleNamespace(plot_loss=lambda history, steps, val_history: (history, steps, val_history)))
    smi = tmp_path / "bin" / "nvidia-smi"
    smi.parent.mkdir()
    smi.write_text("#!/bin/sh\necho card\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(smi.parent), prepend=":")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=nb.free))
    monkeypatch.setattr(runner, "detect_gpu", lambda: nb.gpu)
    monkeypatch.setattr(runner, "fetch_external", lambda cfg: events.append(("", "external")))
    monkeypatch.setattr(runner, "install_env", lambda venv, req: events.append(("", "env")) or "py")
    monkeypatch.setattr(runner, "freeze", lambda python: "torch==2")
    monkeypatch.setattr(runner, "download_base_model", lambda python, cfg: event(cfg, "model"))
    monkeypatch.setattr(runner, "run_stage", run_stage)
    # Диск проверяют другие тесты, здесь важен порядок вызовов.
    monkeypatch.setattr(runner, "check_disk", lambda cfg, store: event(cfg, "check_disk"))
    monkeypatch.setattr(runner, "publish_results", lambda cfg, store, archive: event(cfg, "publish"))
    monkeypatch.setattr(runner, "publish_adapter", lambda cfg, store, path: None)
    monkeypatch.setattr(runner, "disk_contents", lambda cfg, store, archive: {"адаптер": nb.on_disk})

    def run(**config):
        ns = {"runner": runner, "CODE_DIR": tmp_path, "YaDiskStore": lambda token, root: SimpleNamespace(root=root, delete=lambda n: None)}
        exec(CELLS["config"], ns)
        ns["CONFIG"].update(work_dir=str(tmp_path / "runs"), models_dir=str(tmp_path / "models"))
        ns.update({"SMOKE_TEST": False, "RUNS": ALL_RUNS, **config})
        for name in ("gpu", "yadisk", "env", "runs"):
            exec(CELLS[name].replace("/content", str(tmp_path)), ns)
            nb.cfgs = ns["cfgs"]
    nb = SimpleNamespace(run=run, events=events, fail=fail, shown=shown, gpu=A100, free=2e11, reply="ok", on_disk=True, cfgs=None)
    return nb


WHOLE_RUN = ["check_disk", "model", "train", "generate", "finalize", "download", "publish"]


def test_four_runs_in_order(nb, capsys, tmp_path):
    nb.run()
    assert nb.events == [(NAMES[0], "check_disk"), ("", "external"), ("", "env"), *[(n, w) for n in NAMES for w in WHOLE_RUN]]
    assert [(c.run_name, c.gen_seed, c.n_samples) for c in nb.cfgs] == EXPECTED
    recipe = RunConfig().train_identity()  # эксперимент 02
    for i, cfg in enumerate(nb.cfgs):
        gemma = i % 2 == 0
        model = {"model_key": "gemma-3-27b", "revision": "c08b2ba63738aa8cfc60f06741d6356ef4e60b3f"} if gemma else {}
        assert cfg.train_identity() == {**recipe, "data_mode": "train_only", "seed": i // 2, **model}
        assert cfg.remote_root == f"nlp-project-DimABSA/03_train_only_st2/{cfg.run_name}"
        assert cfg.eval_splits == ["dev", "test"] and (cfg.temperature, cfg.max_new_tokens, cfg.checkpoint_minutes) == (0.8, 512, 30)
        assert (cfg.run_dir / "gpu.txt").read_text() == "card\n" and (cfg.run_dir / "environment.txt").read_text() == "torch==2"
    assert len(nb.shown) == 4 and nb.shown[0][2] == [{"step": 1, "loss": 2.0}]
    out = capsys.readouterr().out
    assert f"\nЗапуск 2 из 4: {NAMES[1]}\n" in out
    table = out[out.index("Итог. cF1 при 15 ответах"):]
    for name in NAMES:
        row = next(line for line in table.splitlines() if line.startswith(name))
        assert row.split() == [name, "готов", "0.5100", "0.5600", "0", "ч", "00", "мин", f"{name}_results.zip"]
        assert (tmp_path / "runs" / "03_train_only_st2" / f"{name}_results.zip").exists()


def test_smoke_of_first_run(nb, capsys):
    nb.run(SMOKE_TEST=True)
    name = NAMES[0] + "_smoke"
    assert [w for n, w in nb.events if n] == ["check_disk", "check_disk", "model", "train", "train", "generate", "finalize", "download", "publish"]
    assert {n for n, _ in nb.events if n} == {name} and nb.cfgs[0].smoke_test and nb.cfgs[0].n_samples == 3
    assert "Запуск 1 из 1" in (out := capsys.readouterr().out) and "Быстрая проверка пройдена" in out


@pytest.mark.parametrize("stage", ["check_disk", "model", "train", "generate", "finalize"])
def test_failure_does_not_stop_others(nb, capsys, stage):
    nb.fail[NAMES[1], stage] = RuntimeError("причина сбоя") if stage != "model" else KeyError("x")
    with pytest.raises(RuntimeError, match=f"(?s)Сбоев: 1 из 4.*{NAMES[1]}"):
        nb.run()
    out = capsys.readouterr().out
    assert "СБОЙ в запуске 2 из 4" in out and ("причина сбоя" in out or "KeyError: 'x'" in out and "in run_one" in out)
    table = " ".join(out[out.index("Итог."):].split())
    assert [f"{n} СБОЙ" in table for n in NAMES] == [False, True, False, False] and table.count("_results.zip") == 3
    assert [n for n, w in nb.events if w == "publish"] == [NAMES[0], *NAMES[2:]]
    # Повтор после исправления проходит все запуски теми же функциями.
    nb.fail.clear()
    nb.run()


def test_interrupt_stops_everything(nb, capsys):
    nb.fail[NAMES[1], "generate"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        nb.run()
    assert nb.events[-1] == (NAMES[1], "generate")
    table = " ".join(capsys.readouterr().out.split("Итог.")[1].split())
    assert all(f"{n} {status}" in table for n, status in zip(NAMES, ("готов", "прерван", "не начат", "не начат")))


def test_checks_before_start(nb):
    def stopped(match, error=RuntimeError, **config):
        with pytest.raises(error, match=match):
            nb.run(**config)
        assert not nb.events
    for bad in ([("qwen", 0)], [("gemma", "0")], [("gemma", 1.0)], [("gemma", -1)], ["gemma"], ("gemma", 0)):
        stopped("RUNS: .*не подходит.*mistral, gemma", ValueError, RUNS=bad)
    stopped("указан дважды", ValueError, RUNS=[("gemma", 0), ("mistral", 0), ("gemma", 0)])
    stopped("пуст", ValueError, RUNS=[])
    nb.free = 60e9
    stopped("около 65 ГБ.*скачать: 2")
    nb.gpu = ("Tesla T4", 15.0)
    stopped("T4 не поддерживается")
    nb.gpu = L4
    nb.run(RUNS=[("mistral", 0), ("mistral", 1)])  # одна модель, 60 ГБ хватает
    assert [c.run_name for c in nb.cfgs] == [NAMES[1], NAMES[3]]


def test_gemma_on_l4(nb, capsys):
    """Gemma на L4 идёт с проверенным профилем без флагов, ноутбук только предупреждает о долгом запуске."""
    nb.gpu = L4
    nb.run(RUNS=[("mistral", 0)])
    out = capsys.readouterr().out
    assert "профиль 24gb, физический батч 2" in out and "помещается, но долго" not in out
    nb.run(RUNS=[("gemma", 0), ("mistral", 0)])
    out = capsys.readouterr().out
    assert f"{NAMES[0]}, сид генерации 200, ответов 15, профиль 24gb-gemma, физический батч 1" in out
    assert "профиль 24gb, физический батч 2" in out and "помещается, но долго" in out
    assert [n for n, w in nb.events if w == "publish"] == [NAMES[1], NAMES[0], NAMES[1]]


def test_early_disk_check(nb, capsys):
    """Останавливает до установки окружения, только если начать нельзя ни один запуск."""
    for name in NAMES:
        nb.fail[name, "check_disk"] = RuntimeError("Диск не принимает файлы")
    with pytest.raises(RuntimeError, match="(?s)Ни один запуск.*не принимает"):
        nb.run()
    assert ("", "env") not in nb.events
    for name in NAMES[1:]:
        del nb.fail[name, "check_disk"]
    with pytest.raises(RuntimeError, match="Сбоев: 1 из 4"):
        nb.run()


def test_without_yadisk_and_without_browser(nb, capsys):
    nb.reply, nb.on_disk = None, False  # вкладка закрыта
    nb.run(RUNS=[("gemma", 0)])
    assert (NAMES[0] + "_results.zip", "files.download") in nb.events
    out = capsys.readouterr().out
    assert "Браузер не ответил" in out and "готов, на Диске не всё" in out
    cfg = nb.cfgs[0]
    runner.run_all("py", "src", [cfg], [None])
    assert "Яндекс Диск выключен" in capsys.readouterr().out


def test_plot_failure_is_only_a_message(nb, capsys, tmp_path):
    runner.show_loss(RunConfig(work_dir=str(tmp_path)))
    assert "График не построен" in capsys.readouterr().out and not nb.shown


def test_kernel_does_not_hold_the_gpu():
    """Всё, что импортирует ядро ноутбука, не тянет torch: видеопамять занимают только процессы этапов."""
    pytest.importorskip("requests")
    code = "import sys; from llm_sft import runner; import yadisk_store; print(sorted({'torch', 'vllm', 'unsloth'} & set(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={"PYTHONPATH": str(ROOT / "src")})
    assert out.stdout.strip() == "[]"

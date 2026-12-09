#!/usr/bin/env python3
"""Regenerate the six Colab entry points from a shared cell template."""
from pathlib import Path

import nbformat as nb

NAMES = [
    ("teleai_baseline", "TeleAI · упрощённый бейзлайн", "Все 10 корпусов, Qwen2.5-7B. Оценка 4–5 GPU-часов для упрощённого рецепта.", {}),
    ("arousal_calibration", "Поправка arousal", "CPU. Использует сохранённые предсказания бейзлайна и его калибровку по внутренней VAL.", {"1": "baseline-01"}),
    ("backbone_comparison", "Qwen2.5-7B и Qwen3-8B", "Два сида на каждом из пяти общих TRAIN-фолдов. Оценка 10–15 GPU-часов.", {}),
    ("data_composition", "Состав обучения", "Два TRAIN-фолда, одинаковый бюджет шагов. Оценка 10–14 GPU-часов.", {"3": "backbones-01"}),
    ("final_ensemble", "Два ансамбля по три сида", "Шесть адаптеров на полном TRAIN. Оценка 5–30 GPU-часов.", {"4": "composition-01"}),
    ("regression_vs_generation", "Голова и генерация", "Два бюджета эпох на метод, общий внутренний VAL. Оценка 8–12 GPU-часов.", {"4": "composition-01"}),
]
IDS = ["baseline-01", "calibration-01", "backbones-01", "composition-01", "ensemble-01", "methods-01"]

PARAMETERS = '''# Параметры запуска
REPO_URL = ""  # HTTPS URL вашего форка, например https://github.com/OWNER/REPO.git
REPO_REF = "exp/st1-llm"
EXPECTED_COMMIT = ""  # Укажите SHA для строгого воспроизведения
MODEL = ["Qwen/Qwen2.5-7B", "Qwen/Qwen3-8B"]
MODEL_REVISIONS = {{}}  # При задании используйте полный HF commit SHA
DATASET = "/content/dimabsa-st1/external/DimABSA2026"
SEEDS = {seeds}
FOLDS = {folds}
ACTIVE_SEEDS = None  # Этап 05: ограничить текущую сессию подмножеством SEEDS
GPU_PROFILE = {profile!r}  # a100 | l4, для этапа 02 можно cpu
RUN_ID = {run_id!r}
RESUME = True
MODE = "full"  # smoke ограничивает TRAIN и пропускает TEST
STORAGE = "rclone"  # rclone | drive | local
RCLONE_REMOTE = "yandex_personal"
YANDEX_ROOT = "nlp-project-DimABSA-results/ST1_LLM"
DRIVE_ROOT = "/content/drive/MyDrive/nlp-project-DimABSA-results/ST1_LLM"
DEPENDENCIES = {dependencies!r}
REFERENCE = False  # Только 01. Построчное разделение и первое мнение
RDROP = False
PGD = False
MICROBATCH = None  # Уменьшите при OOM. Effective batch остаётся 32
'''

BOOTSTRAP = '''import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlparse

from google.colab import drive, userdata

def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)

def secret(name):
    try:
        return userdata.get(name)
    except userdata.SecretNotFoundError:
        return None

repo = Path("/content/dimabsa-st1")
url = urlparse(REPO_URL)
if (url.scheme, url.netloc) != ("https", "github.com") or not re.fullmatch(
    r"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", url.path
):
    raise ValueError("Укажите чистый HTTPS URL вашего GitHub-репозитория в REPO_URL.")

if not repo.exists():
    clone_env = os.environ.copy()
    token = secret("GITHUB_TOKEN")
    if token:
        encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        clone_env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                         GIT_CONFIG_VALUE_0=f"Authorization: Basic {encoded}")
    run("git", "clone", "--single-branch", "--branch", REPO_REF, REPO_URL, str(repo), env=clone_env)
    if token:
        del encoded
    del token, clone_env
elif subprocess.check_output(["git", "-C", str(repo), "remote", "get-url", "origin"],
                            text=True).strip() != REPO_URL:
    raise ValueError("Существующая рабочая копия относится к другому REPO_URL.")

commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
if EXPECTED_COMMIT and commit != EXPECTED_COMMIT:
    raise ValueError(f"В локальной копии {commit}, ожидался {EXPECTED_COMMIT}.")
print("Code commit", commit)
os.chdir(repo)

dataset = Path(DATASET)
revision = "bdc93be1224106ae7d3eb95739c02a76ed4ae8a1"
if not dataset.exists():
    dataset.parent.mkdir(parents=True, exist_ok=True)
    run("git", "clone", "--no-checkout", "https://github.com/DimABSA/DimABSA2026", str(dataset))
    run("git", "-C", str(dataset), "checkout", "--detach", revision)

torch_before = subprocess.check_output([sys.executable, "-c", "import torch; print(torch.__version__)"], text=True)
with tempfile.TemporaryDirectory(prefix="st1-pip-") as directory:
    constraint = Path(directory) / "constraints.txt"
    constraint.write_text(f"torch=={torch_before.strip()}" + chr(10), encoding="utf-8")
    run(sys.executable, "-m", "pip", "install", "-c", str(constraint),
        "-r", "configs/st1_llm/requirements.txt")
torch_after = subprocess.check_output([sys.executable, "-c", "import torch; print(torch.__version__)"], text=True)
if torch_before != torch_after:
    raise RuntimeError("При установке изменилась версия PyTorch. Проверьте совместимость Colab runtime.")

runtime = Path(tempfile.mkdtemp(prefix="st1-colab-"))
if STORAGE == "rclone":
    if not shutil.which("rclone"):
        run("apt-get", "update", "-qq")
        run("apt-get", "install", "-qq", "-y", "rclone")
    secret_text = secret("RCLONE_CONFIG")
    if secret_text:
        config_file = runtime / "rclone.conf"
        fd = os.open(config_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as file:
            file.write(secret_text)
        os.environ["RCLONE_CONFIG"] = str(config_file)
    del secret_text
    destination = f"{RCLONE_REMOTE}:{YANDEX_ROOT.strip('/')}"
elif STORAGE == "drive":
    drive.mount("/content/drive")
    destination = DRIVE_ROOT
elif STORAGE == "local":
    destination = "local"
    print("Локальные данные Colab доступны до завершения runtime.")
else:
    raise ValueError("Неизвестный тип STORAGE")

options = dict(models=MODEL, model_revisions=MODEL_REVISIONS, seeds=SEEDS, folds=FOLDS,
               profile=GPU_PROFILE, mode=MODE, resume=RESUME, reference=REFERENCE, rdrop=RDROP, pgd=PGD,
               active_seeds=ACTIVE_SEEDS)
if MICROBATCH is not None:
    options["microbatch"] = MICROBATCH
config_path, dependencies_path = runtime / "options.json", runtime / "dependencies.json"
config_path.write_text(json.dumps(options), encoding="utf-8")
dependencies_path.write_text(json.dumps(DEPENDENCIES), encoding="utf-8")

def phase(name):
    run(sys.executable, "scripts/st1_llm/run.py", name, "--stage", str(STAGE),
        "--run-id", RUN_ID, "--options", str(config_path),
        "--dependencies", str(dependencies_path), "--data", DATASET, "--storage", destination)

phase("preflight")
'''


def main():
    directory = Path(__file__).resolve().parents[2] / "notebooks"
    for stage, (name, title, intro, dependencies) in enumerate(NAMES, 1):
        params = PARAMETERS.format(seeds={3: [42, 43], 5: list(range(42, 48))}.get(stage, [42]),
                                   folds=[0, 1] if stage == 4 else list(range(5)),
                                   profile="cpu" if stage == 2 else "a100",
                                   run_id=IDS[stage - 1], dependencies=dependencies)
        notebook = nb.v4.new_notebook(cells=[
            nb.v4.new_markdown_cell(f"# {stage:02d}. {title}\n\n{intro}\n\n"
                                    "Настройте параметры и запустите все ячейки. "
                                    "При возобновлении используйте тот же commit, RUN_ID и хранилище."),
            nb.v4.new_code_cell(f"STAGE = {stage}\n{params}"),
            nb.v4.new_markdown_cell("## Подготовка среды и проверка хранилища"),
            nb.v4.new_code_cell(BOOTSTRAP),
            nb.v4.new_markdown_cell("## TRAIN → VAL → DEV\n\n"
                                   "Этап 02 проверяет сохранённые артефакты TRAIN и VAL. "
                                   "На остальных этапах код обучает или восстанавливает адаптеры. "
                                   "Выбор конфигурации и правила калибровки сохраняются до TEST."),
            nb.v4.new_code_cell('phase("prepare")'),
            nb.v4.new_markdown_cell("## TEST и выгрузка\n\n"
                                   "Full выполняет официальную оценку, пишет таблицу с ориентирами "
                                   "лидерборда и проверяет выгрузку. Smoke и неполный CV пропускают TEST."),
            nb.v4.new_code_cell('''phase("test")
from IPython.display import display
import pandas as pd

stem = f"outputs/st1_llm/{STAGE:02d}_'''+name+'''/{RUN_ID}"
table = Path(stem) / "results.csv"
if table.exists():
    display(pd.read_csv(table))
    print("ZIP", Path(stem) / "results.zip")
else:
    print("Итоговая таблица отсутствует. Проверьте режим и статус запуска выше.")
'''),
        ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "colab": {"name": f"ST1 {stage:02d} {name}"},
                     **({"accelerator": "GPU"} if stage != 2 else {})})
        for index, cell in enumerate(notebook.cells):
            cell.id = f"st1-{stage:02d}-{index:02d}"
        nb.validate(notebook)
        nb.write(notebook, directory / f"st1_{stage:02d}_{name}.ipynb")


if __name__ == "__main__":
    main()

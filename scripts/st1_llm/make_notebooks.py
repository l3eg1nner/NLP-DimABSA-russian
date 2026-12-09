#!/usr/bin/env python3
"""Regenerate the six Colab entry points from a shared cell template."""
from pathlib import Path

import nbformat as nb

NAMES = [
    ("teleai_baseline", "TeleAI · упрощённый бейзлайн", "Все 10 корпусов, Qwen2.5-7B. Оценка 4–5 GPU-часов для упрощённого рецепта.", {}),
    ("arousal_calibration", "Поправка arousal", "CPU. Использует сохранённые предсказания бейзлайна и его калибровку по внутренней VAL.", {"1": "baseline-01"}),
    ("backbone_comparison", "Qwen2.5-7B и Qwen3-8B", "Два сида на каждом из пяти общих TRAIN-фолдов. Оценка 10–15 GPU-часов.", {}),
    ("data_composition", "Состав обучения", "Два TRAIN-фолда, одинаковый бюджет шагов. Оценка 10–14 GPU-часов.", {"3": "backbones-01"}),
    ("final_ensemble", "Два ансамбля по три сида", "Шесть адаптеров по итогам этапов 04 и 06 на полном TRAIN. Оценка 5–30 GPU-часов.", {"4": "composition-01", "6": "methods-01"}),
    ("regression_vs_generation", "Голова и генерация", "Два бюджета эпох на метод. Общий TRAIN split и автоматический выбор по rus DEV. Оценка 8–12 GPU-часов.", {"4": "composition-01"}),
]
IDS = ["baseline-01", "calibration-01", "backbones-01", "composition-01", "ensemble-01", "methods-01"]

PARAMETERS = """# Настройки запуска. Для стандартного эксперимента менять их не нужно.
RUN_ID = {run_id!r}
STORAGE = "drive"  # drive или yandex, с переходом на Drive при недоступности Яндекс Диска
DRIVE_ROOT = "/content/drive/MyDrive/nlp-project-DimABSA-results/ST1_LLM"
RCLONE_REMOTE = "yandex_personal"
YANDEX_ROOT = "nlp-project-DimABSA-results/ST1_LLM"
DEPENDENCIES = {dependencies!r}
GPU_PROFILE = {profile!r}  # auto, a100, l4, t4. Этап 02 использует cpu.
CODE_COMMIT = ""  # Пусто = актуальная exp/st1-llm. SHA для возобновления старого запуска.
RESUME = True
MODE = "full"  # smoke используется только для короткой проверки без TEST.
CV_SEEDS = None  # Подмножество фиксированной сетки на этапах 03 и 04.
CV_FOLDS = None  # Подмножество фиксированной сетки на этапах 03 и 04.
ACTIVE_SEEDS = None  # Подмножество 42–47 для частичного запуска этапа 05.
"""

BOOTSTRAP = r'''import base64
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from google.colab import drive, files, userdata

REPO_URL = "https://github.com/Arnak101/nlp-project-DimABSA.git"
REPO_REF = "exp/st1-llm"
DATA_URL = "https://github.com/DimABSA/DimABSA2026"
DATA_COMMIT = "bdc93be1224106ae7d3eb95739c02a76ed4ae8a1"

def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)

def secret(name):
    try:
        return userdata.get(name)
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        return None

def clone_project(path):
    token = secret("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("Добавьте GITHUB_TOKEN в Colab Secrets и разрешите доступ ноутбуку.")
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    env = dict(os.environ, GIT_CONFIG_COUNT="1",
               GIT_CONFIG_KEY_0=f"http.{REPO_URL}.extraheader",
               GIT_CONFIG_VALUE_0=f"Authorization: Basic {encoded}",
               GIT_TERMINAL_PROMPT="0")
    run("git", "clone", "--single-branch", "--branch", REPO_REF, REPO_URL, str(path), env=env)

def git_sha(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()

if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", RUN_ID) or "__" in RUN_ID:
    raise ValueError("RUN_ID должен состоять из букв, цифр, дефисов и подчёркиваний.")
if CODE_COMMIT and not re.fullmatch(r"[0-9a-f]{40}", CODE_COMMIT):
    raise ValueError("CODE_COMMIT должен быть полным Git SHA.")
if MODE not in {"full", "smoke"}:
    raise ValueError("MODE должен быть full или smoke.")

runtime = Path(tempfile.mkdtemp(prefix="dimabsa-st1-", dir="/content"))
repo, dataset = runtime / "project", runtime / "official"
clone_project(repo)
if CODE_COMMIT:
    run("git", "-C", str(repo), "merge-base", "--is-ancestor", CODE_COMMIT, "HEAD")
    run("git", "-C", str(repo), "checkout", "--detach", CODE_COMMIT)
print(f"Код {git_sha(repo)}")
run("git", "clone", "--no-checkout", DATA_URL, str(dataset))
run("git", "-C", str(dataset), "checkout", "--detach", DATA_COMMIT)
print(f"Данные {git_sha(dataset)}")

# Отдельные процессы используют штатный CUDA PyTorch Colab. Версия закреплена при установке.
def torch_version(executable):
    return subprocess.check_output([executable, "-c", "import torch; print(torch.__version__)"],
                                   text=True).strip()

torch_before = torch_version(sys.executable)
venv = runtime / "python"
run(sys.executable, "-m", "venv", "--system-site-packages", str(venv))
python = str(venv / "bin" / "python")
constraint = runtime / "constraints.txt"
constraint.write_text(f"torch=={torch_before}\n", encoding="utf-8")
run(python, "-m", "pip", "install", "--no-cache-dir", "-c", str(constraint),
    "-r", str(repo / "configs/st1_llm/requirements.txt"))
if torch_version(python) != torch_before:
    raise RuntimeError("Установка изменила версию CUDA PyTorch Colab.")

options = dict(profile=GPU_PROFILE, mode=MODE, resume=RESUME, active_seeds=ACTIVE_SEEDS)
if STAGE in {3, 4}:
    options.update(seeds=CV_SEEDS, folds=CV_FOLDS)
config_path, dependencies_path = runtime / "options.json", runtime / "dependencies.json"
config_path.write_text(json.dumps(options), encoding="utf-8")
dependencies_path.write_text(json.dumps(DEPENDENCIES), encoding="utf-8")
output = runtime / "outputs"

def phase(name, storage="local"):
    command = [python, "-u", str(repo / "scripts/st1_llm/run.py"), name, "--stage", str(STAGE),
               "--run-id", RUN_ID, "--options", str(config_path),
               "--dependencies", str(dependencies_path), "--data", str(dataset), "--output",
               str(output), "--storage", storage]
    log_path = runtime / f"{name}.log"
    with log_path.open("a", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=repo, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise RuntimeError(f"Этап {STAGE:02d}, фаза {name}: см. вывод выше и {log_path}")

if shutil.which("nvidia-smi"):
    run("nvidia-smi")
phase("preflight")

def mount_drive():
    drive.mount("/content/drive")
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Google Drive не подключён. Разрешите подключение в окне Colab.")
    phase("storage-check", DRIVE_ROOT)
    return DRIVE_ROOT

def mount_yandex():
    config = secret("RCLONE_CONFIG")
    if not config:
        raise RuntimeError("У ноутбука нет RCLONE_CONFIG с доступом к Яндекс Диску.")
    if not shutil.which("rclone"):
        run("apt-get", "update", "-qq")
        run("apt-get", "install", "-qq", "-y", "rclone")
    path = runtime / "rclone.conf"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as file:
        file.write(config)
    os.environ["RCLONE_CONFIG"] = str(path)
    target = f"{RCLONE_REMOTE}:{YANDEX_ROOT.strip('/')}"
    phase("storage-check", target)
    return target

if STORAGE == "drive":
    destination = mount_drive()
elif STORAGE == "yandex":
    previous_rclone_config = os.environ.get("RCLONE_CONFIG")
    try:
        destination = mount_yandex()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        if previous_rclone_config is None:
            os.environ.pop("RCLONE_CONFIG", None)
        else:
            os.environ["RCLONE_CONFIG"] = previous_rclone_config
        print(f"Яндекс Диск недоступен ({error}). Используется ваш Google Drive.")
        destination = mount_drive()
else:
    raise ValueError("STORAGE должен быть drive или yandex.")
print(f"Постоянное хранилище {destination}")
'''


def main():
    directory = Path(__file__).resolve().parents[2] / "notebooks"
    for stage, (name, title, intro, dependencies) in enumerate(NAMES, 1):
        params = PARAMETERS.format(profile="cpu" if stage == 2 else "auto",
                                   run_id=IDS[stage - 1], dependencies=dependencies)
        notebook = nb.v4.new_notebook(cells=[
            nb.v4.new_markdown_cell(f"# {stage:02d}. {title}\n\n{intro}\n\n"
                                    "Добавьте `GITHUB_TOKEN` в Colab Secrets, выберите GPU (CPU для 02) и нажмите Run all. "
                                    "Google Drive попросит разрешение на подключение. "
                                    "При возобновлении используйте тот же commit, RUN_ID и хранилище."),
            nb.v4.new_code_cell(f"STAGE = {stage}\n{params}"),
            nb.v4.new_markdown_cell("## Подготовка среды и проверка хранилища"),
            nb.v4.new_code_cell(BOOTSTRAP),
            nb.v4.new_markdown_cell("## TRAIN → VAL → DEV\n\n"
                                   "Этап 02 проверяет сохранённые артефакты TRAIN и VAL. "
                                   "На остальных этапах код обучает или восстанавливает адаптеры. "
                                   "Выбор конфигурации и правила калибровки сохраняются до TEST."),
            nb.v4.new_code_cell('phase("prepare", destination)'),
            nb.v4.new_markdown_cell("## TEST и выгрузка\n\n"
                                   "Full выполняет официальную оценку, пишет таблицу с ориентирами "
                                   "лидерборда и проверяет выгрузку. Smoke и неполный CV пропускают TEST."),
            nb.v4.new_code_cell('''phase("test", destination)

folder = output / f"{STAGE:02d}_'''+name+'''" / RUN_ID
table = folder / "results.csv"
archive = folder / "results.zip"
if table.is_file() and archive.is_file():
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            print(row["split"], row["corpus"], row["model"], row["variant"], row["RMSE_VA"])
    download = runtime / f"st1-{STAGE:02d}-{RUN_ID}.zip"
    shutil.copyfile(archive, download)
    print(f"Полные артефакты сохранены в {destination}")
    files.download(str(download))
else:
    print("ZIP появится после финальной оценки. В smoke и частичном запуске TEST пропускается.")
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

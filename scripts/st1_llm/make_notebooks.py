#!/usr/bin/env python3
"""Regenerate the six Colab entry points from a shared cell template."""
from pathlib import Path

import nbformat as nb

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from st1_llm.catalog import STAGES, definition

PARAMETERS = """# Настройки запуска. Для стандартного эксперимента менять их не нужно.
REPO_URL = "https://github.com/Arnak101/nlp-project-DimABSA.git"
REPO_REF = "exp/st1-llm"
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
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import tempfile

from google.colab import drive, files, userdata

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
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", REPO_URL):
        raise ValueError("REPO_URL должен быть HTTPS-адресом репозитория github.com.")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    token = secret("GITHUB_TOKEN")
    if token:
        encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0=f"http.{REPO_URL}.extraheader",
                   GIT_CONFIG_VALUE_0=f"Authorization: Basic {encoded}")
    try:
        run("git", "clone", "--single-branch", "--branch", REPO_REF, REPO_URL, str(path), env=env)
    except subprocess.CalledProcessError as error:
        raise RuntimeError("Проверьте доступ к ветке и GITHUB_TOKEN в Colab Secrets.") from error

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

spec = importlib.util.spec_from_file_location("st1_colab_session", repo / "src/st1_llm/colab.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
options = dict(profile=GPU_PROFILE, mode=MODE, resume=RESUME, active_seeds=ACTIVE_SEEDS)
if STAGE in {3, 4}:
    options.update(seeds=CV_SEEDS, folds=CV_FOLDS)
session = runner.Session(runtime, STAGE, RUN_ID, STAGE_SLUG, options, DEPENDENCIES)
'''


def main():
    directory = Path(__file__).resolve().parents[2] / "notebooks"
    for stage, slug in STAGES.items():
        experiment = definition(stage)
        params = PARAMETERS.format(profile="cpu" if stage == 2 else "auto",
                                   run_id=experiment["run_id"], dependencies=experiment["dependencies"])
        notebook = nb.v4.new_notebook(cells=[
            nb.v4.new_markdown_cell(f"# {stage:02d}. {experiment['title']}\n\n{experiment['intro']}\n\n"
                                    "Разрешите Colab доступ к `GITHUB_TOKEN`, если он нужен для чтения репозитория. "
                                    "Выберите GPU (CPU для 02) и нажмите Run all. "
                                    "При возобновлении используйте тот же commit, RUN_ID и хранилище."),
            nb.v4.new_markdown_cell("## 1. Конфигурация"),
            nb.v4.new_code_cell(f"STAGE = {stage}\nSTAGE_SLUG = {slug!r}\n{params}"),
            nb.v4.new_markdown_cell("## 2. Код и официальный датасет"),
            nb.v4.new_code_cell(BOOTSTRAP),
            nb.v4.new_markdown_cell("## 3. Окружение и GPU"),
            nb.v4.new_code_cell('session.install()\nsession.check_runtime()'),
            nb.v4.new_markdown_cell("## 4. Постоянное хранилище"),
            nb.v4.new_code_cell('session.connect(STORAGE, drive, DRIVE_ROOT, RCLONE_REMOTE, YANDEX_ROOT,\n'
                                '                secret("RCLONE_CONFIG") if STORAGE == "yandex" else None)'),
            nb.v4.new_markdown_cell("## 5. TRAIN, внутренняя VAL и официальный DEV\n\n"
                                   "Этап 02 проверяет сохранённые артефакты TRAIN и VAL. "
                                   "На остальных этапах раннер обучает или восстанавливает адаптеры. "
                                   "Выбор конфигурации и правила калибровки фиксируются до TEST."),
            nb.v4.new_code_cell('session.phase("prepare")'),
            nb.v4.new_markdown_cell("## 6. TEST с официальным оценщиком\n\n"
                                   "Smoke и неполный CV пропускают TEST."),
            nb.v4.new_code_cell('session.phase("test")'),
            nb.v4.new_markdown_cell("## 7. Проверка выгрузки и скачивание ZIP"),
            nb.v4.new_code_cell('session.phase("archive")\nsession.download(files)'),
        ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "colab": {"name": f"ST1 {slug}"},
                     **({"accelerator": "GPU"} if stage != 2 else {})})
        for index, cell in enumerate(notebook.cells):
            cell.id = f"st1-{stage:02d}-{index:02d}"
        nb.validate(notebook)
        nb.write(notebook, directory / f"st1_{slug}.ipynb")


if __name__ == "__main__":
    main()

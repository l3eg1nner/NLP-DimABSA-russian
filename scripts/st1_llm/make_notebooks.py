#!/usr/bin/env python3
"""Build the ST1 adaptations of the two exp/llm-ensemble Colab layouts."""
from pathlib import Path
import sys

import nbformat as nb

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from st1_llm.catalog import STAGES, definition

CONFIG = '''# Для стандартного запуска достаточно настроить Colab Secrets.
SMOKE_TEST = False
REPO_DIR = "/content/drive/MyDrive/Colab-Notebooks/nlp-project-DimABSA"
REPO_URL = "https://github.com/Arnak101/nlp-project-DimABSA.git"
REPO_REF = "exp/st1-llm"
CODE_COMMIT = ""  # Задайте прежний SHA, только если ветка обновилась после начала запуска.
YADISK_DIR = "nlp-project-DimABSA"
DRIVE_DIR = "/content/drive/MyDrive/nlp-project-DimABSA/ST1_LLM"

CONFIG = dict(
    stage={stage},
    experiment={slug!r},
    run_id={run_id!r},
    dependencies={dependencies!r},
    gpu_profile={profile!r},
    use_yadisk=True,
    resume=True,
)
if SMOKE_TEST:
    CONFIG["run_id"] += "_smoke"
CV_SEEDS = None
CV_FOLDS = None
ACTIVE_SEEDS = None
'''

# Code cell 4 in both reference notebooks. The source copy is a clean Git
# checkout so a fresh Colab session can recover both the code and its exact SHA.
CODE = r'''# Код копируется на локальный диск: обрыв Google Диска или правка файлов не повлияют на обучение.
import base64, importlib, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
from google.colab import drive, userdata

drive.mount("/content/drive")
repo, CODE_DIR = Path(REPO_DIR), Path(tempfile.mkdtemp(prefix="dimabsa-st1-", dir="/content")) / "code"
requirements = "configs/st1_llm/requirements.txt"
if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", REPO_URL):
    raise ValueError("REPO_URL должен быть HTTPS-адресом репозитория github.com.")
if CODE_COMMIT and not re.fullmatch(r"[0-9a-f]{40}", CODE_COMMIT):
    raise ValueError("CODE_COMMIT должен быть полным Git SHA.")

def git(*args, **kwargs):
    return subprocess.run(["git", *map(str, args)], check=True, **kwargs)

def secret(name):
    try:
        return userdata.get(name)
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        return None

remotes = subprocess.run(["git", "-C", str(repo), "remote", "get-url", "origin"],
                         capture_output=True, text=True) if (repo / ".git").exists() else None
mirror = remotes is not None and remotes.returncode == 0 and remotes.stdout.strip() == REPO_URL
if mirror:
    ref = CODE_COMMIT or f"refs/heads/{REPO_REF}"
    mirror = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{ref}:src/st1_llm/runner.py"],
                            capture_output=True).returncode == 0
if mirror:
    git("clone", "--no-local", "--single-branch", "--branch", REPO_REF, repo, CODE_DIR)
else:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    github_token = secret("GITHUB_TOKEN")
    if github_token:
        auth = base64.b64encode(f"x-access-token:{github_token}".encode()).decode()
        env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0=f"http.{REPO_URL}.extraheader",
                   GIT_CONFIG_VALUE_0=f"Authorization: Basic {auth}")
        del auth
    try:
        git("clone", "--single-branch", "--branch", REPO_REF, REPO_URL, CODE_DIR, env=env)
    except subprocess.CalledProcessError:
        raise RuntimeError("Не удалось получить код. Проверьте доступ к ветке и GITHUB_TOKEN в Colab Secrets.") from None
    del github_token, env
if CODE_COMMIT:
    git("-C", CODE_DIR, "merge-base", "--is-ancestor", CODE_COMMIT, "HEAD")
    git("-C", CODE_DIR, "checkout", "--detach", CODE_COMMIT)
for required in ("src/st1_llm/runner.py", "src/yadisk_store.py", requirements):
    if not (CODE_DIR / required).is_file():
        raise RuntimeError(f"В локальной копии нет {required}. Проверьте версию ветки.")
commit = git("-C", CODE_DIR, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()

# При повторном выполнении берётся свежая версия, а не уже импортированная.
for name in [m for m in sys.modules if m.split(".")[0] in ("st1_llm", "yadisk_store")]:
    del sys.modules[name]
sys.path.insert(0, str(CODE_DIR / "src"))
importlib.invalidate_caches()
from st1_llm import runner
from yadisk_store import YaDiskError, YaDiskStore

print(f"Код: {CODE_DIR}, коммит: {commit}")
'''

# Reference cells 6–7. The root and Secret are shared with the team.
PREFLIGHT = '''relative = f"{CONFIG['experiment']}/{CONFIG['run_id']}"
work = CODE_DIR.parent
output = work / "runs"
run_dir = output / relative
run_dir.mkdir(parents=True, exist_ok=True)
logs = work / "logs" / work.name
print(f"Запуск: {relative}")
if CONFIG["stage"] != 2:
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Не найдена NVIDIA GPU. Выберите A100, L4 или T4 в Colab.")
    gpu = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    print(gpu)
    (run_dir / "gpu.txt").write_text(gpu, encoding="utf-8")
    free_gb = shutil.disk_usage(work).free / 1024**3
    minimum_disk = 40 if CONFIG["stage"] == 3 else 24
    print(f"Свободно на локальном диске: {free_gb:.1f} ГиБ")
    if free_gb < minimum_disk:
        raise RuntimeError(f"Этапу требуется {minimum_disk} ГиБ свободного локального диска.")
'''

DISK = '''# Токен не печатается и не пишется в файлы: он хранится в переменной и окружении процесса этапа.
store = token = None
destination = DRIVE_DIR
if CONFIG["use_yadisk"]:
    token = secret("YANDEX_DISK_TOKEN")
    if token:
        try:
            root = f"{YADISK_DIR}/ST1_LLM"
            store = YaDiskStore(token, root)
            names = {i["name"] for i in store.listdir(relative)}
            need = 0 if "COMPLETED.json" in names else {2: 250_000_000, 3: 20_000_000_000}.get(
                CONFIG["stage"], 6_000_000_000)
            info = store.self_check(need_bytes=need)
            print(f"Яндекс Диск: свободно {info['free'] / 1e9:.1f} ГБ, этому запуску нужно до {need / 1e9:.1f} ГБ")
            print(f"Пробный файл загружен, скачан и проверен, скорость загрузки {info['upload_mb_s']:.1f} МБ/с")
            print(f"Папка: {root}/{relative}, уже есть: {sorted(names) or 'ничего'}")
            destination = f"yadisk:{root}"
        except (YaDiskError, OSError) as error:
            print(f"Яндекс Диск недоступен ({error}). Используется ваш Google Drive.")
            store = token = None
    else:
        print("YANDEX_DISK_TOKEN недоступен. Используется ваш Google Drive.")
if store is None:
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Google Drive не подключён. Разрешите подключение в окне Colab.")
    print(f"Папка Google Drive: {destination}/{relative}")
'''

# Cell 9 in both reference notebooks. Use the same uv and sparse Git fetch.
ENVIRONMENT = '''dataset = work / "external" / "DimABSA2026"
runner.fetch_external(dataset)
python = runner.install_env(work / "venv_llm", CODE_DIR / requirements)
versions = runner.freeze(python)
print(*[v for v in versions.splitlines() if v.lower().split("==")[0] in
        ("torch", "transformers", "peft", "bitsandbytes", "scipy", "requests")], sep="\\n")
options = dict(profile=CONFIG["gpu_profile"], mode="smoke" if SMOKE_TEST else "full",
               resume=CONFIG["resume"], active_seeds=ACTIVE_SEEDS)
if CONFIG["stage"] in {3, 4}:
    options.update(seeds=CV_SEEDS, folds=CV_FOLDS)
options_file, dependencies_file = work / "options.json", work / "dependencies.json"
options_file.write_text(json.dumps(options), encoding="utf-8")
dependencies_file.write_text(json.dumps(CONFIG["dependencies"]), encoding="utf-8")
args = ("--stage", CONFIG["stage"], "--run-id", CONFIG["run_id"], "--options", options_file,
        "--dependencies", dependencies_file, "--data", dataset, "--output", output,
        "--storage", destination)

def stage(phase):
    runner.run_stage(python, CODE_DIR, phase, args, logs, token=token, store=store, relative=relative)

stage("preflight")
'''

TRAIN = 'stage("train")'
DEV = 'stage("dev")'
TEST = 'stage("test")\nrunner.show_metrics(run_dir)'
SAVE = '''from google.colab import files
archive = runner.save_results(run_dir, stage, files.download)
'''
RUN_ALL = '''from google.colab import files

# Этап объединяет заранее заданные запуски по моделям, фолдам и сидам.
for phase in ("train", "dev", "test"):
    stage(phase)
runner.show_metrics(run_dir)
archive = runner.save_results(run_dir, stage, runner.browser_download)
'''


def main():
    directory = Path(__file__).resolve().parents[2] / "notebooks"
    md, cell = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    for stage_number, slug in STAGES.items():
        spec = definition(stage_number)
        multi = stage_number >= 3
        config = CONFIG.format(stage=stage_number, slug=slug, run_id=spec["run_id"],
                               dependencies=spec["dependencies"], profile="cpu" if stage_number == 2 else "auto")
        cells = [
            md(f"# Эксперимент {stage_number:02d}. {spec['title']}\n\n{spec['intro']}\n\n"
               "Выберите GPU (CPU для 02), разрешите доступ к Colab Secrets и нажмите «Выполнить все»."),
            md("## 1. Конфигурация"), cell(config),
            md("## 2. Код\n\nПодключает Google Диск и берёт локальный снимок ветки. "
               "Если копии на Диске нет, клонирует ветку с GitHub."),
            cell(CODE),
            md("## 3. Проверка " + ("списка запусков, " if multi else "") + "карты и Яндекс Диска"),
            cell(PREFLIGHT), cell(DISK),
            md("## 4. Окружение и данные\n\nОтдельное окружение uv. "
               "Официальные данные загружаются с закреплённого коммита."),
            cell(ENVIRONMENT),
        ]
        if multi:
            cells += [md("## 5. Запуски\n\nTRAIN и внутренняя VAL, официальный DEV, затем официальный TEST "
                         "после фиксации конфигурации. Чекпоинты и лог каждого шага сохраняются отдельно. "
                         "Браузер предлагает скачать архив без весов."), cell(RUN_ALL)]
        else:
            cells += [
                md("## 5. Обучение\n\nВосстанавливает проверенный чекпоинт. "
                   "Этап 02 загружает артефакты уже завершённого бейзлайна."),
                cell(TRAIN),
                md("## 6. Предсказания и калибровка на DEV"), cell(DEV),
                md("## 7. Финальный TEST и официальная оценка"), cell(TEST),
                md("## 8. Сохранение результатов\n\nСначала скачивание архива, затем подтверждение выгрузки."),
                cell(SAVE),
            ]
        notebook = nb.v4.new_notebook(cells=cells, metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "colab": {"name": f"ST1 {slug}"},
            **({"accelerator": "GPU"} if stage_number != 2 else {}),
        })
        for index, item in enumerate(cells):
            item.id = f"st1-{stage_number:02d}-{index:02d}"
        nb.validate(notebook)
        nb.write(notebook, directory / f"st1_{slug}.ipynb")


if __name__ == "__main__":
    main()

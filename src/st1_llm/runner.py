"""Colab phase functions adapted from the team exp/llm-ensemble runner."""
from __future__ import annotations

import base64
import codecs
import csv
import io
import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import time

from . import supervise

DATA_COMMIT = "bdc93be1224106ae7d3eb95739c02a76ed4ae8a1"

def sh(cmd: list, **kw) -> str:
    r = subprocess.run([str(c) for c in cmd], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if r.returncode:
        raise RuntimeError(f"Команда {' '.join(map(str, cmd[:4]))} … завершилась с кодом {r.returncode}:\n{r.stdout[-3000:]}")
    return r.stdout

def clone_sparse(url: str, commit: str, paths: list[str], target) -> None:
    """Только нужные файлы одного коммита: полная копия репозитория авторов весит 2.3 ГБ."""
    target = Path(target)
    if not (target / ".git").exists():
        sh(["git", "init", "-q", target])
        sh(["git", "-C", target, "remote", "add", "origin", url])
    sh(["git", "-C", target, "sparse-checkout", "set", "--no-cone", *paths])
    sh(["git", "-C", target, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit])
    sh(["git", "-C", target, "checkout", "-q", "--detach", commit])
    head = sh(["git", "-C", target, "rev-parse", "HEAD"]).strip()
    if head != commit:
        raise RuntimeError(f"{target}: получен коммит {head} вместо {commit}")

def fetch_external(target):
    clone_sparse("https://github.com/DimABSA/DimABSA2026", DATA_COMMIT,
                 ["/task-dataset/track_a/subtask_1/", "/task-dataset/track_a/subtask_2/",
                  "/evaluation_script/*.py"], target)


def install_env(venv, requirements):
    """Use uv in a separate environment, preserving the Colab CUDA build of Torch."""
    venv, python = Path(venv), Path(venv) / "bin" / "python"
    if shutil.which("uv") is None:
        sh([sys.executable, "-m", "pip", "install", "-q", "uv==0.9.28"])
    uv = shutil.which("uv") or str(Path(sys.executable).with_name("uv"))
    torch_version = sh([sys.executable, "-c", "import torch; print(torch.__version__)"]).strip()
    env = {**os.environ, "UV_HTTP_TIMEOUT": "300", "UV_CACHE_DIR": str(venv.parent / ".uv-cache")}
    if not python.exists():
        sh([uv, "venv", "--python", sys.executable, "--system-site-packages", venv], env=env)
    # Resolve the team's locked dependencies without replacing Colab's CUDA wheel.
    sh([uv, "pip", "install", "--python", python, "--only-binary", ":all:", "--no-deps",
        "-r", requirements], env=env)
    after = sh([python, "-c", "import torch; print(torch.__version__)"]).strip()
    if after != torch_version:
        raise RuntimeError(f"CUDA PyTorch Colab: ожидался {torch_version}, получен {after}")
    sh([python, "-c", "from peft import get_peft_model; from transformers import Qwen2Model, Qwen3Model; "
        "from scipy.stats import pearsonr; from sklearn.model_selection import GroupKFold; import requests"])
    return python


def freeze(python):
    # Package names and versions only. Direct URLs could contain credentials.
    return sh([python, "-c", "from importlib.metadata import distributions; "
               "print(chr(10).join(sorted({d.metadata['Name']+'=='+d.version for d in distributions() "
               "if d.metadata['Name']})))"])


def _read_lines(proc):
    """Строки вывода этапа. Не ждёт вечно, если процесс закончился, а канал остался открыт у его потомка."""
    decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")("replace"), translate=True)
    poll, rest, deadline = select.poll(), "", None
    poll.register(proc.stdout, select.POLLIN | select.POLLHUP)
    while True:
        if deadline is None and proc.poll() is not None:
            deadline = time.time() + 5  # дочитать то, что уже лежит в канале
        if poll.poll(500):
            data = os.read(proc.stdout.fileno(), 65536)
            if not data:
                break
            *lines, rest = (rest + decoder.decode(data)).split("\n")
            yield from (line + "\n" for line in lines)
        elif deadline is not None:
            break
        if deadline is not None and time.time() > deadline:
            break
    if rest:
        yield rest + "\n"


def _stop(proc) -> None:
    """Завершает всё дерево этапа. Закрытый stdin — сигнал для supervise.py; если он сам не справился, делаем это здесь."""
    try:
        proc.stdin.close()
        if proc.poll() is None:
            proc.wait(25)
    except subprocess.TimeoutExpired:
        pass
    finally:
        left = supervise.stop_stage(proc.pid, grace=2)
        if proc.poll() is None and proc.pid not in left:
            proc.wait()
        proc.stdout.close()
        if left:
            print(f"ВНИМАНИЕ: процессы этапа {left} не завершились, видеопамять может быть занята: перезапустите сеанс")

def run_stage(python, code_dir, phase, args, logs, token=None, store=None, relative=None):
    """Launch one ST1 phase under the team's process supervisor and stream its log."""
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{phase}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    env = {key: value for key, value in os.environ.items() if key != "YANDEX_DISK_TOKEN"}
    env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false")
    if token:
        env["YANDEX_DISK_TOKEN"] = token
    command = [str(python), "-I", "-X", "utf8", supervise.__file__,
               str(python), str(code_dir / "scripts/st1_llm/run.py"), phase,
               *map(str, args), "--session-logs", str(logs)]
    if store is not None:
        command.append("--storage-checked")
    if phase == "test":
        command.append("--defer-publish")
    proc = subprocess.Popen(command, cwd=code_dir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=0, start_new_session=True)
    tail = []
    try:
        try:
            with log_path.open("w", encoding="utf-8") as file:
                for line in _read_lines(proc):
                    if token:
                        line = line.replace(token, "***")
                    file.write(line)
                    file.flush()
                    tail = (tail + [line])[-30:]
                    print(line, end="", flush=True)
            status = proc.wait()
        finally:
            _stop(proc)
    finally:
        if store is not None:
            try:
                store.upload_file(log_path, f"{relative}/logs/{logs.name}/{log_path.name}")
            except Exception as error:
                print(f"Лог не загружен на Диск: {error}")
    if status:
        errors = [line.strip() for line in tail if re.match(r"[\w.]*(Error|Exception|Interrupt)\b.*:", line)]
        detail = errors[-1][:1500] if errors else ""
        raise RuntimeError(f"{phase}, код {status}. {detail} Лог: {log_path}")


def show_metrics(run_dir):
    table = run_dir / "results.csv"
    if not table.is_file():
        print("Итоговая таблица появится после финальной оценки.")
        return
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            values = [row["split"], row["corpus"], row["model"], row["variant"], row["RMSE_VA"]]
            if row["split"] == "test":
                values += [f"TeleAI={row.get('teleai_test_reference') or '—'}",
                           f"PAI={row.get('pai_test_reference') or '—'}"]
            print(*values)


def save_results(run_dir, stage, download):
    """The reference order: local archive, browser download, then persistent publication."""
    stage("pack")
    archive = run_dir / f"{run_dir.name}_results.zip"
    if not archive.is_file():
        print("ZIP появится после полного TEST.")
        return
    print(f"{archive.name}: {archive.stat().st_size / 1e6:.1f} МБ")
    try:
        download(str(archive))
    except Exception as error:
        print(f"Браузер не скачал архив ({type(error).__name__}). Откройте {archive} в панели «Файлы».")
    stage("archive")
    print(f"На анализ верните один файл: {archive.name}")
    return archive


def browser_download(path: str) -> None:
    """Скачивает файл сразу, не дожидаясь конца ячейки.

    files.download передаёт файл, только когда ядро свободно, то есть после всех запусков. Здесь содержимое уходит вместе
    с командой браузеру. Если он не ответил (вкладка закрыта), остаётся files.download.
    """
    from google.colab import files, output
    data = base64.b64encode(Path(path).read_bytes()).decode()
    script = """(async () => {
      const bytes = Uint8Array.from(atob("%s"), c => c.charCodeAt(0));
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([bytes], {type: "application/zip"}));
      a.download = %s;
      document.body.appendChild(a);
      a.click();
      a.remove();
      return "ok";
    })()""" % (data, json.dumps(Path(path).name))
    try:
        if output.eval_js(script, timeout_sec=60) == "ok":
            return
    except Exception:
        pass
    print("Браузер не ответил. Архив скачается, когда ячейка закончит работу, если вкладка будет открыта")
    files.download(path)

"""Colab runner: environment, stage processes, live logs and result download."""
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
        raise RuntimeError(f"Command {' '.join(map(str, cmd[:4]))} ... exited with code {r.returncode}:\n{r.stdout[-3000:]}")
    return r.stdout

def clone_sparse(url: str, commit: str, paths: list[str], target) -> None:
    """Only the required files of one commit: the full official repository takes 2.3 GB."""
    target = Path(target)
    if not (target / ".git").exists():
        sh(["git", "init", "-q", target])
        sh(["git", "-C", target, "remote", "add", "origin", url])
    sh(["git", "-C", target, "sparse-checkout", "set", "--no-cone", *paths])
    sh(["git", "-C", target, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit])
    sh(["git", "-C", target, "checkout", "-q", "--detach", commit])
    head = sh(["git", "-C", target, "rev-parse", "HEAD"]).strip()
    if head != commit:
        raise RuntimeError(f"{target}: got commit {head} instead of {commit}")

def fetch_external(cfg):
    clone_sparse("https://github.com/DimABSA/DimABSA2026", DATA_COMMIT,
                 ["/task-dataset/track_a/subtask_1/", "/task-dataset/track_a/subtask_2/",
                  "/evaluation_script/*.py"], cfg.dataset)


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
    # Install the locked dependencies without replacing Colab's CUDA wheel.
    sh([uv, "pip", "install", "--python", python, "--only-binary", ":all:", "--no-deps",
        "-r", requirements], env=env)
    after = sh([python, "-c", "import torch; print(torch.__version__)"]).strip()
    if after != torch_version:
        raise RuntimeError(f"CUDA PyTorch Colab: expected {torch_version}, got {after}")
    sh([python, "-c", "from peft import get_peft_model; from transformers import Qwen2Model, Qwen3Model; "
        "from scipy.stats import pearsonr; from sklearn.model_selection import GroupKFold; import requests"])
    return python


def freeze(python):
    # Package names and versions only. Direct URLs could contain credentials.
    return sh([python, "-c", "from importlib.metadata import distributions; "
               "print(chr(10).join(sorted({d.metadata['Name']+'=='+d.version for d in distributions() "
               "if d.metadata['Name']})))"])

def _read_lines(proc):
    """Output lines of a stage. Does not wait forever if the process has ended but a child still holds the pipe."""
    decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")("replace"), translate=True)
    poll, rest, deadline = select.poll(), "", None
    poll.register(proc.stdout, select.POLLIN | select.POLLHUP)
    while True:
        if deadline is None and proc.poll() is not None:
            deadline = time.time() + 5  # drain what is already in the pipe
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
    """Terminates the whole stage tree. Closing stdin signals supervise.py; if it fails to finish, it is done here."""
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
            print(f"WARNING: stage processes {left} are still running and may hold GPU memory: restart the session")

def run_stage(python, src_dir, phase, cfg, token, store):
    """Run a stage, stream its output and keep a log."""
    logs = cfg.run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{phase}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    env = {key: value for key, value in os.environ.items() if key != "YANDEX_DISK_TOKEN"}
    env.update(PYTHONPATH=str(src_dir), PYTHONUNBUFFERED="1", PYTHONUTF8="1",
               MPLBACKEND="agg", TOKENIZERS_PARALLELISM="false", YANDEX_DISK_TOKEN=token)
    command = [str(python), "-I", "-X", "utf8", supervise.__file__,
               str(python), "-m", "llm_sft", phase, *map(str, cfg.args), "--storage-checked"]
    if phase == "test":
        command.append("--defer-publish")
    proc = subprocess.Popen(command, cwd=Path(src_dir).parent, env=env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
                            start_new_session=True)
    tail = []
    try:
        try:
            with log_path.open("w", encoding="utf-8") as file:
                for line in _read_lines(proc):
                    line = line.replace(token, "***")
                    file.write(line)
                    file.flush()
                    tail = (tail + [line])[-30:]
                    print(line, end="", flush=True)
            status = proc.wait()
        finally:
            _stop(proc)
    finally:
        try:
            store.upload_file(log_path, f"logs/{log_path.name}")
        except Exception as error:
            print(f"Log was not uploaded to the Disk: {error}")
    if status:
        errors = [line.strip() for line in tail if re.match(r"[\w.]*(Error|Exception|Interrupt)\b.*:", line)]
        detail = errors[-1][:1500] if errors else ""
        raise RuntimeError(f"{phase}, exit code {status}. {detail} Log: {log_path}")


def check_disk_early(cfgs, stores):
    for cfg, store in zip(cfgs, stores, strict=True):
        names = {item["name"] for item in store.listdir()}
        need = 0 if "COMPLETED.json" in names else {2: 250_000_000, 3: 20_000_000_000, 6: 250_000_000}.get(
            cfg.stage, 6_000_000_000)
        info = store.self_check(need_bytes=need)
        print(f"Yandex Disk: {info['free'] / 1e9:.1f} GB free, the run needs up to {need / 1e9:.1f} GB")
        print(f"Probe file uploaded, downloaded and verified, speed {info['upload_mb_s']:.1f} MB/s")
        print(f"Folder: {cfg.remote_root}, already present: {sorted(names) or 'nothing'}")


def train(python, src_dir, cfg, token, store):
    run_stage(python, src_dir, "train", cfg, token, store)


def show_metrics(run_dir):
    table = run_dir / "results.csv"
    if not table.is_file():
        print("The results table appears after the final evaluation.")
        return
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            values = [row["split"], row["corpus"], row["model"], row["variant"], row["RMSE_VA"]]
            if row["split"] == "test":
                values += [f"TeleAI={row.get('teleai_test_reference') or '-'}",
                           f"PAI={row.get('pai_test_reference') or '-'}"]
            print(*values)

def save_results(cfg, store, download, *, python, src_dir, token):
    run_stage(python, src_dir, "pack", cfg, token, store)
    archive = cfg.run_dir / f"{cfg.run_name}_results.zip"
    if not archive.is_file():
        print("The ZIP archive appears after the full TEST.")
        return
    print(f"{archive.name}: {archive.stat().st_size / 1e6:.1f} MB")
    try:
        download(str(archive))
    except Exception as error:
        print(f"The browser did not download the archive ({type(error).__name__}). Open {archive} in the Files panel.")
    run_stage(python, src_dir, "archive", cfg, token, store)
    print(f"Results archive: {archive.name}")
    return archive


def browser_download(path: str) -> None:
    """Downloads the file immediately, without waiting for the end of the cell.

    files.download transfers a file only when the kernel is idle, that is after all runs. Here the content is sent
    together with the browser command. If the browser does not answer (closed tab), files.download is the fallback.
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
    print("The browser did not answer. The archive is downloaded when the cell finishes if the tab is open")
    files.download(path)


def run_all(python, src_dir, cfgs, stores, token):
    for cfg, store in zip(cfgs, stores, strict=True):
        train(python, src_dir, cfg, token, store)
        run_stage(python, src_dir, "dev", cfg, token, store)
        run_stage(python, src_dir, "test", cfg, token, store)
        show_metrics(cfg.run_dir)
        save_results(cfg, store, browser_download, python=python, src_dir=src_dir, token=token)

"""What the Colab kernel does: prepares the environment and runs the stages as separate processes.

A separate process guarantees that GPU memory is free for vLLM.
"""
from __future__ import annotations

import base64
import codecs
import hashlib
import io
import json
import os
import re
import select
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import answers as ans
from . import supervise
from .adapter_store import LINE, OtherAdapter, publish_adapter, weights_sha256
from .config import (ADAPTER_CHECK, BASE_VOTES, CODE_VERSION, DIMABSA_COMMIT, GEMMA_24GB, gemma_24gb_note,
                     NCHELLWIG_COMMIT, RunConfig, detect_gpu, select_profile)

GPU_STAGES = ("llm_sft.train", "llm_sft.generate")
OUT_OF_MEMORY = re.compile(r"out of memory|No available memory for the cache blocks|OutOfMemoryError", re.I)


def sh(cmd: list, **kw) -> str:
    r = subprocess.run([str(c) for c in cmd], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if r.returncode:
        raise RuntimeError(f"Command {' '.join(map(str, cmd[:4]))} … exited with code {r.returncode}:\n{r.stdout[-3000:]}")
    return r.stdout


def code_version(code_dir, repo_dir) -> dict:
    """Hash of the copied code and, if .git is available in the repository, the commit. Written next to the code."""
    code_dir, repo_dir, sha = Path(code_dir), Path(repo_dir), hashlib.sha256()
    for path in sorted(p for p in code_dir.rglob("*") if p.is_file()):
        if "__pycache__" not in path.parts and path.name != CODE_VERSION:
            sha.update(f"{path.relative_to(code_dir).as_posix()}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())

    def git(*args):
        return subprocess.run(["git", "-c", "safe.directory=*", "-c", "core.fileMode=false", "-C", str(repo_dir), *args],
                              capture_output=True, text=True, check=True, timeout=60,
                              env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).stdout.strip()
    commit = changed = None
    if (repo_dir / ".git").exists():
        try:
            commit = git("rev-parse", "HEAD")
            changed = bool(git("status", "--porcelain", "--", "src", "experiments/*/requirements.txt"))
        except (OSError, subprocess.SubprocessError):
            pass  # the commit is for reference, the version is defined by the hash and the code copy
    version = {"code_sha256": sha.hexdigest(), "git_commit": commit, "differs_from_commit": changed, "repo_dir": str(repo_dir)}
    (code_dir / CODE_VERSION).write_text(json.dumps(version, ensure_ascii=False, indent=1), encoding="utf-8")
    return version


def describe_version(version: dict) -> str:
    return (f"Code: {version['code_sha256'][:12]}, commit: {(version['git_commit'] or 'unknown')[:12]}"
            + (", with uncommitted changes" if version["differs_from_commit"] else ""))


def save_code(cfg: RunConfig, code_dir) -> str:
    """Copy of the code in the run folder, one per version: stages may have used different ones. Returns a line for the log."""
    version_file = Path(code_dir) / CODE_VERSION
    if not version_file.exists():
        return "Code version unknown"
    version = json.loads(version_file.read_text(encoding="utf-8"))
    shutil.copytree(code_dir, cfg.run_dir / "code" / version["code_sha256"][:12],
                    ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
    return describe_version(version)


def clone_sparse(url: str, commit: str, paths: list[str], target) -> None:
    """Only the required files of one commit: a full copy of the authors' repository takes 2.3 GB."""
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


def fetch_external(cfg: RunConfig) -> None:
    ext = Path(cfg.external_dir)
    clone_sparse("https://github.com/NilsHellwig/nchellwig-dimabsa", NCHELLWIG_COMMIT, ["/helper.py"],
                 ext / "nchellwig-dimabsa")
    clone_sparse("https://github.com/DimABSA/DimABSA2026", DIMABSA_COMMIT,
                 [f"/task-dataset/track_a/subtask_{cfg.subtask}/{cfg.lang}/", "/evaluation_script/*.py"],
                 ext / "DimABSA2026")


def install_env(venv, requirements) -> Path:
    """Separate uv environment: Colab packages stay untouched, so the kernel does not need a restart."""
    venv, python = Path(venv), Path(venv) / "bin" / "python"
    if shutil.which("uv") is None:
        sh([sys.executable, "-m", "pip", "install", "-q", "uv==0.9.28"])
    if not python.exists():  # a folder without bin/python is left from an interrupted creation
        sh(["uv", "venv", "--python", "3.12", *(["--clear"] if venv.exists() else []), venv])
    env = {**os.environ, "UV_HTTP_TIMEOUT": "300"}
    sh(["uv", "pip", "sync", "--python", python, "--only-binary", ":all:", requirements], env=env)
    return python


def freeze(python) -> str:
    return sh(["uv", "pip", "freeze", "--python", python])


def warn_if_gpu_busy(limit_mib: int = 1024, wait: float = 15) -> int | None:
    """Warns if GPU memory is occupied before the stage starts. Does not touch foreign processes."""
    def smi(query: str) -> list[str]:
        out = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             check=True, timeout=60).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    try:
        deadline = time.time() + wait
        while (used := int(smi("--query-gpu=memory.used")[0])) > limit_mib and time.time() < deadline:
            time.sleep(1)  # memory of the stage that has just finished is not released at once
        if used > limit_mib:
            owners = smi("--query-compute-apps=pid,process_name,used_memory")
            print(f"WARNING: {used / 1024:.1f} GiB of GPU memory are occupied by another process before the stage starts "
                  f"({'; '.join(owners) or 'nvidia-smi does not show which'}). The stage may run out of memory. If this is "
                  "a leftover of a previous run: 'Runtime' → 'Restart session', then run all cells.")
        return used
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def _read_lines(proc):
    """Output lines of the stage. Does not wait forever if the process has finished but a descendant keeps the pipe open."""
    decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")("replace"), translate=True)
    poll, rest, deadline = select.poll(), "", None
    poll.register(proc.stdout, select.POLLIN | select.POLLHUP)
    while True:
        if deadline is None and proc.poll() is not None:
            deadline = time.time() + 5  # read what is already in the pipe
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
    """Terminates the whole process tree of the stage. A closed stdin is the signal for supervise.py; if it fails, this is done here."""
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
            print(f"WARNING: stage processes {left} did not terminate, GPU memory may be occupied: restart the session")


def run_stage(python, src_dir, module: str, cfg: RunConfig, args: tuple = (), token: str | None = None,
              store=None) -> None:
    """Runs python -m module CONFIG, shows the output and writes it to a log. The token exists only in the process environment."""
    cfg_path = cfg.run_dir / "config.json"
    cfg.save(cfg_path)
    logs = cfg.run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{module.split('.')[-1]}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    env = {k: v for k, v in os.environ.items() if k != "YANDEX_DISK_TOKEN"}
    env.update(PYTHONPATH=str(src_dir), PYTHONUNBUFFERED="1", PYTHONUTF8="1", MPLBACKEND="agg",
               UNSLOTH_DISABLE_STATISTICS="1", TOKENIZERS_PARALLELISM="false", VLLM_NO_USAGE_STATS="1")
    token = (token or "").strip()
    if token:
        env["YANDEX_DISK_TOKEN"] = token
    code_line = save_code(cfg, Path(src_dir).parent)
    if module in GPU_STAGES:
        warn_if_gpu_busy()
    tail, no_memory = [], False
    proc = subprocess.Popen([str(python), "-I", "-X", "utf8", supervise.__file__,
                             str(python), "-m", module, str(cfg_path), *map(str, args)],
                            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            bufsize=0, start_new_session=True)
    try:
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(code_line + "\n")
                for line in _read_lines(proc):
                    if token:
                        line = line.replace(token, "***")
                    f.write(line)
                    f.flush()
                    tail = (tail + [line])[-30:]
                    no_memory = no_memory or bool(OUT_OF_MEMORY.search(line))  # vLLM prints dozens of lines after the cause
                    print(line, end="")
            code = proc.wait()
        finally:  # also when the cell is interrupted: leave no processes holding GPU memory
            _stop(proc)
    finally:
        if store is not None:
            try:
                store.upload_file(log_path, f"logs/{log_path.name}")
            except Exception as e:
                print(f"The log was not uploaded to Yandex Disk: {e}")
    if code:
        hint = ""
        if no_memory:
            hint = " Out of GPU memory: restart the runtime and check nvidia-smi."
        elif code in (128 + 9, -9):
            hint = " The process was killed by the system, usually because of insufficient RAM."
        errors = [line.strip() for line in tail if re.match(r"[\w.]*(Error|Exception|Interrupt)\b.*:", line)]
        reason = f"\n{errors[-1][:1500]}\n" if errors else " "
        raise RuntimeError(f"{module} exited with code {code}.{hint}{reason}Full log: {log_path}")


def pack_results(cfg: RunConfig) -> Path:
    """Archive without weights: configuration, metrics, predictions, raw answers, logs, versions, code copy."""
    src, stage = cfg.run_dir, cfg.run_dir.parent / f"{cfg.run_name}_results"
    shutil.rmtree(stage, ignore_errors=True)
    for name in (f"results_genseed{cfg.gen_seed}", "logs"):
        shutil.copytree(src / name, stage / name)
    if (src / "code").exists():
        shutil.copytree(src / "code", stage / "code")
    for extra in ("environment.txt", "gpu.txt", "config.json", f"{cfg.answers_name}/{ADAPTER_CHECK}"):
        if (src / extra).exists():
            shutil.copy(src / extra, stage / Path(extra).name)
    shutil.copy(src / "adapter" / "train_meta.json", stage / "train_meta.json")
    archive = shutil.make_archive(str(stage), "zip", stage.parent, stage.name)
    shutil.rmtree(stage)
    return Path(archive)


def download_base_model(python, cfg: RunConfig) -> None:
    """Base model at a pinned commit, downloaded once for training and generation."""
    code = ("import sys; from huggingface_hub import snapshot_download; "
            "print(snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3]))")
    sh([python, "-c", code, cfg.model["repo"], cfg.model["revision"], cfg.base_model_dir])


def reset_smoke(cfg: RunConfig, store) -> None:
    """The smoke test always starts from scratch. This function does not touch a regular run."""
    if not cfg.smoke_test or not cfg.run_name.endswith("_smoke"):
        raise RuntimeError("Only the smoke test folder may be deleted")
    for name in ("checkpoints", "adapter", cfg.answers_name, f"results_genseed{cfg.gen_seed}"):
        shutil.rmtree(cfg.run_dir / name, ignore_errors=True)
        if store is not None:
            store.delete(name)


def train(python, src_dir, cfg: RunConfig, token, store, physical_batch: int = 0) -> None:
    """A regular run is one process. The smoke test stops at step 2 and resumes from Yandex Disk."""
    args = ("--physical-batch", physical_batch)
    if cfg.smoke_test:
        reset_smoke(cfg, store)
        print("=== Smoke test, part 1: two steps with physical batch 1 and a checkpoint upload")
        run_stage(python, src_dir, "llm_sft.train", cfg, ("--physical-batch", 1, "--stop-after", 2), token, store)
        if store is not None:
            shutil.rmtree(cfg.run_dir / "checkpoints")
        print("=== Smoke test, part 2: resume from Yandex Disk with the regular physical batch")
    run_stage(python, src_dir, "llm_sft.train", cfg, args, token, store)


def check_answers_have_adapter(cfg: RunConfig, store) -> None:
    """Called when no trained adapter exists anywhere. Answers on Yandex Disk then come from a lost adapter.

    Retraining gives other weights, and generation would stop at the answer check, but only after training. A checkpoint
    does not help: the last steps are recomputed anyway.
    """
    found = [ans.IDENTITY] if store.stat(f"{cfg.answers_name}/{ans.IDENTITY}") is not None else []
    for split in cfg.eval_splits:
        parts = [i for i in store.listdir(f"{cfg.answers_name}/{split}") if Path(i["name"]).match("part-*.jsonl")]
        found += [f"{split}: answer files {len(parts)}"] if parts else []
    if found:
        folder, archive = f"{cfg.remote_root}/{cfg.answers_name}", f"{cfg.run_name}_results.zip"
        raise RuntimeError(
            f"Training was not started. Yandex Disk holds answers of this run ({folder}; {', '.join(found)}), but the adapter, "
            "that produced them is complete neither on Yandex Disk nor on this machine. New training gives another adapter, whose answers "
            "must not be mixed with the old ones.\n"
            "If the session with this adapter is still open, run its last cell: it will upload the adapter to Yandex Disk.\n"
            f"If not, rename the folder {cfg.answers_name} on Yandex Disk, for example to {cfg.answers_name}_old, and run all cells: "
            f"training and generation will start again. Rename the old archive {archive} as well if it is there, otherwise the new one "
            "will replace it. The notebook itself has deleted nothing")


def check_disk(cfg: RunConfig, store) -> None:
    """Check of Yandex Disk before long work: reading, free space, trial upload.

    A read failure is always an error: finished work could be taken for missing and computed again. A write failure is an error only
    if training lies ahead: its checkpoints and adapter could not be saved. Generation does not need writing.
    Only a complete bundle counts as finished: a failed upload leaves a folder without a manifest.
    """
    from yadisk_store import YaDiskError
    names = {i["name"] for i in store.listdir()}
    has_adapter = store.bundle_manifest("adapter") is not None
    steps = sorted((i["name"] for i in store.listdir("checkpoints") if i["name"].startswith("step-")), reverse=True)
    has_checkpoint = any(store.bundle_manifest(f"checkpoints/{step}") is not None for step in steps)
    need = cfg.disk_need_bytes(has_checkpoint=has_checkpoint, has_adapter=has_adapter)
    print(f"Folder: {cfg.remote_root}, already there: {sorted(names) or 'nothing'}")
    for name, complete in (("adapter", has_adapter), ("checkpoints", has_checkpoint)):
        if name in names and not complete:
            print(f"The folder {name} on Yandex Disk has no complete bundle, it is not used")
    # The smoke test deletes previous files and trains again, it does not need finished work.
    trained = not cfg.smoke_test and (has_adapter or (cfg.run_dir / "adapter" / "train_meta.json").is_file())
    if not trained and not cfg.smoke_test:
        check_answers_have_adapter(cfg, store)
    try:
        info = store.self_check(need_bytes=need)
    except YaDiskError as e:
        if not trained and (cfg.smoke_test or not cfg.train_without_upload):
            raise RuntimeError(
                f"Yandex Disk rejects files: {e}. Training was not started: its checkpoints and adapter would exist only on this machine. "
                "To accept the risk, set train_without_upload=True: finished work is read from Yandex Disk and the browser downloads "
                "the results at the end, but a session break means training again") from None
        print(f"{LINE}\nWARNING: Yandex Disk rejects files: {e}\n"
              f"{'The adapter is ready, generation is not affected.' if trained else 'Training will start but is lost after a session break.'} "
              f"New files will exist only on this machine, the last cell will try to upload them again.\n{LINE}")
        return
    print(f"Yandex Disk: {info['free'] / 1e9:.1f} GB free, this run needs up to {need / 1e9:.1f} GB")
    print(f"Trial file uploaded, downloaded and verified, upload speed {info['upload_mb_s']:.1f} MB/s")
    if info["upload_mb_s"] < 3:
        size = 6 * cfg.model["lora_params"] * cfg.lora_r / 64 / 1e6
        print(f"WARNING: slow upload, a checkpoint ({size / 1000:.1f} GB) will take about {size / info['upload_mb_s'] / 60:.0f} min. "
              "Training does not wait for it, but a session break will lose more steps")


def publish_results(cfg: RunConfig, store, archive: Path) -> None:
    folder = cfg.run_dir / f"results_genseed{cfg.gen_seed}"
    store.upload_file(archive, archive.name)  # first: the archive contains everything else
    files = [p for p in folder.iterdir() if p.is_file()]
    for path in files:
        store.upload_file(path, f"{folder.name}/{path.name}")
    for name in ("environment.txt", "gpu.txt", "config.json"):
        store.upload_file(cfg.run_dir / name, name)
    print(f"Archive and result files uploaded to Yandex Disk ({len(files)}), folder {cfg.remote_root}")


OTHER = "other"  # Yandex Disk holds a complete adapter, but not the one on this machine


def disk_contents(cfg: RunConfig, store, archive: Path) -> dict[str, bool | str | None]:
    """What part of this run is complete on Yandex Disk. Checks Yandex Disk itself, not a memory of uploads. None: could not find out."""
    def adapter() -> bool | str:
        manifest = store.bundle_manifest("adapter")
        if manifest is None:
            return False
        remote, local = weights_sha256(manifest, cfg.run_dir / "adapter")
        return True if remote == local else OTHER

    def answers(split: str) -> bool:
        rel = f"{cfg.answers_name}/{split}"
        remote, parts = {i["name"]: i for i in store.listdir(rel)}, ans.part_paths(cfg.run_dir / rel)
        return bool(parts) and all(store.has_same_file(remote.get(p.name), p) for p in parts)
    checks = {"adapter": adapter,
              **{f"answers {s}": lambda s=s: answers(s) for s in cfg.eval_splits},
              "results archive": lambda: store.has_same_file(store.stat(archive.name), archive)}
    found = {}
    for name, check in checks.items():
        try:
            found[name] = check()
        except Exception:
            found[name] = None
    return found


def save_results(cfg: RunConfig, store, download) -> Path:
    """First the archive and the browser download, then Yandex Disk: its failure must not leave us without results.

    Everything not uploaded earlier, including the adapter, is uploaded now. The final message says what is there and what is not.
    """
    archive = pack_results(cfg)
    print(f"{archive}: {archive.stat().st_size / 1e6:.1f} MB")
    try:
        download(str(archive))
    except Exception as e:
        print(f"WARNING: the browser did not download the archive ({type(e).__name__}). Download it manually: \"Files\" panel, {archive}")
    if store is None:
        print("Yandex Disk is off (use_yadisk=False): the adapter, answers and archive exist only on this machine")
    else:
        try:
            publish_results(cfg, store, archive)
        except Exception as e:
            print(f"Results were not uploaded to Yandex Disk: {e}")
        for split in cfg.eval_splits:
            rel = f"{cfg.answers_name}/{split}"
            if ans.part_paths(cfg.run_dir / rel):
                ans.upload_missing(cfg.run_dir / rel, store, rel)
        try:
            publish_adapter(cfg, store, cfg.run_dir / "adapter")
        except OtherAdapter:  # what to do after generation is reported by report_disk
            print("The adapter was not uploaded to Yandex Disk: another one is there, it was not overwritten")
        except Exception as e:
            print(f"The adapter was not uploaded to Yandex Disk: {e}")
        report_disk(cfg, disk_contents(cfg, store, archive))
    print(f"\nFile needed for the analysis: {archive.name}")
    return archive


def report_disk(cfg: RunConfig, found: dict[str, bool | str | None]) -> None:
    status = {True: "present, verified", False: "MISSING", None: "UNKNOWN, Yandex Disk does not respond",
              OTHER: "ANOTHER ONE, not the one that produced these results"}
    print(f"\nOn Yandex Disk in folder {cfg.remote_root}:")
    for name, ok in found.items():
        print(f"  {name}: {status[ok]}")
    if found["adapter"] == OTHER:
        print(f"{LINE}\nWARNING: Yandex Disk holds an adapter from another training run, the adapter of these results exists only on this "
              f"machine: {cfg.run_dir / 'adapter'}\nThe adapter on Yandex Disk was not overwritten. To save yours, keep the session alive: rename "
              f"the folder {cfg.remote_root}/adapter on Yandex Disk, for example to adapter_other, and run this cell again.\n{LINE}")
    if all(found.values()):
        return
    print(f"{LINE}\nWARNING: results were NOT fully uploaded to Yandex Disk, the rest exists only on this machine.\n"
          "Make sure the browser has downloaded the archive: it is enough for the analysis and contains the answers.")
    if not found["adapter"]:
        print(f"The archive does not contain the adapter. Without it, new answers of this model require training again. If you need it, "
              f"keep the session alive: download the folder {cfg.run_dir / 'adapter'} through the \"Files\" panel.")
    print(f"When Yandex Disk accepts files again, run this cell again: only the missing files will be uploaded.\n{LINE}")


def show_metrics(cfg: RunConfig) -> dict:
    m = json.loads((cfg.run_dir / f"results_genseed{cfg.gen_seed}" / "metrics.json").read_text(encoding="utf-8"))
    for split, d in m["splits"].items():
        print(f"{split}: {d['sentences']} sentences, answers per sentence {cfg.n_samples}")
        for n, v in d["by_votes"].items():
            o = v["official"]
            print(f"  answers {n}, threshold {v['threshold']}:   cF1 {o['cF1']:.4f}   cPrec {o['cPrecision']:.4f}   "
                  f"cRec {o['cRecall']:.4f}   tuples {v['predicted_tuples']}")
        print(f"  tuples removed: {d['dropped_tuples']}, answers without tuples: {d['answers_without_tuples']}, "
              f"distinct texts per sentence: {d['mean_distinct_texts_per_sentence']}")
    if cfg.smoke_test:
        print("Smoke test: the numbers mean nothing, what matters is that the whole pipeline has run.")
    elif m["published_test_cf1"] and "test" in m["splits"]:
        got, pub = m["splits"]["test"]["official"]["cF1"], m["published_test_cf1"]
        print(f"Published (test, {BASE_VOTES} answers, trained on train+dev, mean over 5 inference seeds): cF1 {pub:.4f}, "
              f"ours {got:.4f}, difference {got - pub:+.4f}")
        if cfg.data_mode == "train_only":
            print("Our model has not seen dev in training, so this is a reference, not a reproduction check.")
        elif (cfg.model_key, cfg.lang, cfg.subtask) == ("mistral-small-3.2-24b", "rus", 2):
            print("Expected reproduction range 0.565-0.585: " + ("inside" if 0.565 <= got <= 0.585 else "OUTSIDE"))
    return m


# ---------- Several runs in a row (experiment 03) ----------
RULE = "=" * 80


def plan_runs(runs, models: dict, smoke_test: bool, **common) -> list[RunConfig]:
    """Checks the whole list, the GPU and free space before the start. In smoke mode returns only the first run.

    runs — pairs (model, training seed), models: parameters of each model. gen_seed of a run = gen_seed of the model + seed.
    """
    cfgs, names = [], []
    for run in runs:
        if not (isinstance(run, (tuple, list)) and len(run) == 2 and run[0] in models
                and type(run[1]) is int and 0 <= run[1] < 100):
            raise ValueError(f"RUNS: {run!r} is invalid, a pair (model, seed) is required, for example (\"mistral\", 0). Models: {', '.join(models)}")
        name, seed = run
        if (name, seed) in names:
            raise ValueError(f"RUNS: run {(name, seed)} is listed twice")
        names.append((name, seed))
        params = {**common, **models[name]}
        cfgs.append(RunConfig(**{**params, "gen_seed": params["gen_seed"] + seed}, seed=seed, smoke_test=smoke_test))
    if not cfgs:
        raise ValueError("RUNS: the list is empty")

    gpu_name, gib = detect_gpu()
    profiles = [select_profile(gpu_name, gib, cfg) for cfg in cfgs]  # T4 and GPUs below 21.5 GiB raise an error
    if smoke_test:
        cfgs = cfgs[:1]
    print(f"GPU: {gpu_name}, {gib:.1f} GiB")
    for i, (cfg, profile) in enumerate(zip(cfgs, profiles), 1):
        print(f"Run {i} of {len(cfgs)}: {cfg.run_name}, generation seed {cfg.gen_seed}, answers {cfg.n_samples}, "
              f"profile {profile.name}, physical batch {profile.physical_batch}")
    for note in dict.fromkeys(gemma_24gb_note(c.subtask) for c, p in zip(cfgs, profiles) if p == GEMMA_24GB):
        print(note)
    free = shutil.disk_usage(Path(cfgs[0].work_dir).parent).free / 1e9
    to_download = len({c.base_model_dir for c in cfgs if not c.base_model_dir.exists()})
    need = 25 + 20 * to_download
    print(f"Free local disk space: {free:.0f} GB")
    if to_download and free < need:
        raise RuntimeError(f"About {need} GB of local disk are needed: models of 14-16 GB (to download: {to_download}), environment, checkpoints")
    return cfgs


def check_disk_early(cfgs: list[RunConfig], stores: list) -> None:
    """Check of Yandex Disk while the user is at the screen. Stops only if no run can start.

    One run that can start is enough: every run checks Yandex Disk again before its own work.
    """
    errors = []
    for cfg, store in zip(cfgs, stores):
        try:
            return check_disk(cfg, store)
        except Exception as e:
            errors.append(f"{cfg.run_name}: {e}")
            print(f"WARNING: this run cannot start now. {errors[-1]}")
    raise RuntimeError("None of the RUNS can start.\n" + "\n".join(errors))


def show_loss(cfg: RunConfig) -> None:
    """Loss plot. Its failure must not stop the run before generation."""
    try:
        import plots
        from IPython.display import display
        meta = json.loads((cfg.run_dir / "adapter" / "train_meta.json").read_text(encoding="utf-8"))
        display(plots.plot_loss(meta["history"], meta["steps_per_epoch"], val_history=meta["val_history"]))
    except Exception as e:
        print(f"The plot was not drawn ({type(e).__name__}: {e}). The numbers are in train_meta.json, which goes into the archive")


def browser_download(path: str) -> None:
    """Downloads a file at once, without waiting for the end of the cell.

    files.download passes the file only when the kernel is free, that is after all runs. Here the content is sent together
    with the browser command. If the browser does not respond (tab closed), the fallback is files.download.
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
    print("The browser did not respond. The archive will be downloaded when the cell finishes, if the tab is open")
    files.download(path)


def run_one(python, src_dir, cfg: RunConfig, store, token, physical_batch: int, row: dict) -> None:
    """One complete run. Everything obtained is written to row at once: a run may fail after the metrics."""
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (cfg.run_dir / "gpu.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    (cfg.run_dir / "environment.txt").write_text(freeze(python))
    if store is not None:
        check_disk(cfg, store)
    print(f"Base model: {cfg.base_model_dir}, downloaded if missing")
    download_base_model(python, cfg)
    print("\n=== Training")
    train(python, src_dir, cfg, token, store, physical_batch)
    show_loss(cfg)
    print("\n=== Answer generation")
    run_stage(python, src_dir, "llm_sft.generate", cfg, token=token, store=store)
    print("\n=== Voting and official scoring")
    run_stage(python, src_dir, "llm_sft.finalize", cfg)
    row["cf1"] = {split: d["official"]["cF1"] for split, d in show_metrics(cfg)["splits"].items()}
    print("\n=== Saving the results")
    archive = save_results(cfg, store, browser_download)
    row["archive"] = archive.name
    full = store is None or all(ok is True for ok in disk_contents(cfg, store, archive).values())
    row["status"] = "done" if full else "done, Disk incomplete"


def print_summary(cfgs: list[RunConfig], rows: list[dict]) -> None:
    print(f"\n{RULE}\nSummary. cF1 with {cfgs[0].vote_sizes[0]} answers\n")
    width = max(len(c.run_name) for c in cfgs)
    print(f"{'run':<{width}}  {'status':<22}  {'dev':>6}  {'test':>6}  {'time':>10}  archive")
    for cfg, row in zip(cfgs, rows):
        dev, test = (f"{row['cf1'][s]:.4f}" if s in row["cf1"] else "—" for s in ("dev", "test"))
        minutes = round(row["seconds"] / 60)
        print(f"{cfg.run_name:<{width}}  {row['status']:<22}  {dev:>6}  {test:>6}  {f'{minutes // 60} h {minutes % 60:02d} min':>10}  "
              f"{row['archive'] or '—'}")
    print(f"\nArchives on this machine: {cfgs[0].run_dir.parent}\n{RULE}")


def run_all(python, src_dir, cfgs: list[RunConfig], stores: list, token=None, physical_batch: int = 0) -> None:
    """Runs one after another, each complete. A failure of one does not affect the others but raises an error at the end.

    A user interrupt (KeyboardInterrupt) stops everything. Finished work is not recomputed on a repeated call.
    """
    rows = [{"status": "not started", "cf1": {}, "seconds": 0, "archive": None} for _ in cfgs]
    errors = []
    try:
        for i, (cfg, store, row) in enumerate(zip(cfgs, stores, rows), 1):
            print(f"\n{RULE}\nRun {i} of {len(cfgs)}: {cfg.run_name}\n{RULE}")
            row["status"], started = "interrupted", time.time()
            try:
                run_one(python, src_dir, cfg, store, token, physical_batch, row)
            except Exception as e:
                row["status"] = "FAILED"
                errors.append(f"{cfg.run_name}: {type(e).__name__}: {e}")
                print(f"\n{LINE}\nFAILURE in run {i} of {len(cfgs)}. {errors[-1]}\n{LINE}")
                if not isinstance(e, RuntimeError):  # not our message: without the place in the code the cause cannot be found
                    print("".join(traceback.format_tb(e.__traceback__)))
            finally:
                row["seconds"] = time.time() - started
    finally:
        print_summary(cfgs, rows)
    if errors:
        raise RuntimeError(f"Failures: {len(errors)} of {len(cfgs)}. Fix the cause and run this cell again: finished work is not "
                           "recomputed.\n" + "\n".join(errors))
    if cfgs[0].smoke_test:
        print("Smoke test passed. For the main runs set SMOKE_TEST = False and run all cells")

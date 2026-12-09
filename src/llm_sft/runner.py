"""Что делает ядро Colab: готовит окружение и запускает этапы отдельными процессами.

Отдельный процесс гарантирует, что после обучения видеопамять свободна для vLLM.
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
from .config import (ADAPTER_CHECK, BASE_VOTES, CODE_VERSION, DIMABSA_COMMIT, NCHELLWIG_COMMIT, RunConfig, detect_gpu,
                     select_profile)

GPU_STAGES = ("llm_sft.train", "llm_sft.generate")
OUT_OF_MEMORY = re.compile(r"out of memory|No available memory for the cache blocks|OutOfMemoryError", re.I)


def sh(cmd: list, **kw) -> str:
    r = subprocess.run([str(c) for c in cmd], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if r.returncode:
        raise RuntimeError(f"Команда {' '.join(map(str, cmd[:4]))} … завершилась с кодом {r.returncode}:\n{r.stdout[-3000:]}")
    return r.stdout


def code_version(code_dir, repo_dir) -> dict:
    """Хэш скопированного кода и, если в репозитории доступен .git, коммит. Записывается рядом с кодом."""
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
            pass  # коммит — справка, версию однозначно задают хэш и копия кода
    version = {"code_sha256": sha.hexdigest(), "git_commit": commit, "differs_from_commit": changed, "repo_dir": str(repo_dir)}
    (code_dir / CODE_VERSION).write_text(json.dumps(version, ensure_ascii=False, indent=1), encoding="utf-8")
    return version


def describe_version(version: dict) -> str:
    return (f"Код: {version['code_sha256'][:12]}, коммит: {(version['git_commit'] or 'неизвестен')[:12]}"
            + (", есть незакоммиченные изменения" if version["differs_from_commit"] else ""))


def save_code(cfg: RunConfig, code_dir) -> str:
    """Копия кода в папке запуска, своя для каждой версии: этапы могли работать на разных. Возвращает строку для лога."""
    version_file = Path(code_dir) / CODE_VERSION
    if not version_file.exists():
        return "Версия кода неизвестна"
    version = json.loads(version_file.read_text(encoding="utf-8"))
    shutil.copytree(code_dir, cfg.run_dir / "code" / version["code_sha256"][:12],
                    ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
    return describe_version(version)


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


def fetch_external(cfg: RunConfig) -> None:
    ext = Path(cfg.external_dir)
    clone_sparse("https://github.com/NilsHellwig/nchellwig-dimabsa", NCHELLWIG_COMMIT, ["/helper.py"],
                 ext / "nchellwig-dimabsa")
    clone_sparse("https://github.com/DimABSA/DimABSA2026", DIMABSA_COMMIT,
                 [f"/task-dataset/track_a/subtask_{cfg.subtask}/{cfg.lang}/", "/evaluation_script/*.py"],
                 ext / "DimABSA2026")


def install_env(venv, requirements) -> Path:
    """Отдельное окружение uv: пакеты самого Colab не трогаем, поэтому ядро перезапускать не нужно."""
    venv, python = Path(venv), Path(venv) / "bin" / "python"
    if shutil.which("uv") is None:
        sh([sys.executable, "-m", "pip", "install", "-q", "uv==0.9.28"])
    if not python.exists():  # папка без bin/python осталась от прерванного создания
        sh(["uv", "venv", "--python", "3.12", *(["--clear"] if venv.exists() else []), venv])
    env = {**os.environ, "UV_HTTP_TIMEOUT": "300"}
    sh(["uv", "pip", "sync", "--python", python, "--only-binary", ":all:", requirements], env=env)
    return python


def freeze(python) -> str:
    return sh(["uv", "pip", "freeze", "--python", python])


def warn_if_gpu_busy(limit_mib: int = 1024, wait: float = 15) -> int | None:
    """Предупреждает, если видеопамять занята до начала этапа. Чужие процессы не трогает."""
    def smi(query: str) -> list[str]:
        out = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             check=True, timeout=60).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    try:
        deadline = time.time() + wait
        while (used := int(smi("--query-gpu=memory.used")[0])) > limit_mib and time.time() < deadline:
            time.sleep(1)  # память только что закончившегося этапа освобождается не сразу
        if used > limit_mib:
            owners = smi("--query-compute-apps=pid,process_name,used_memory")
            print(f"ВНИМАНИЕ: до начала этапа занято {used / 1024:.1f} ГиБ видеопамяти другим процессом "
                  f"({'; '.join(owners) or 'nvidia-smi не показывает каким'}). Этапу может не хватить памяти. Если это "
                  "остаток прошлого запуска: «Среда выполнения» → «Перезапустить сеанс», затем выполните все ячейки.")
        return used
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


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


def run_stage(python, src_dir, module: str, cfg: RunConfig, args: tuple = (), token: str | None = None,
              store=None) -> None:
    """Запускает python -m module CONFIG, показывает вывод и пишет его в лог. Токен есть только в окружении процесса."""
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
                    no_memory = no_memory or bool(OUT_OF_MEMORY.search(line))  # после причины vLLM пишет ещё десятки строк
                    print(line, end="")
            code = proc.wait()
        finally:  # и при остановке ячейки: не оставлять процессы с занятой видеопамятью
            _stop(proc)
    finally:
        if store is not None:
            try:
                store.upload_file(log_path, f"logs/{log_path.name}")
            except Exception as e:
                print(f"Лог не загружен на Диск: {e}")
    if code:
        hint = ""
        if no_memory:
            hint = " Не хватило видеопамяти: перезапустите среду и проверьте nvidia-smi."
        elif code in (128 + 9, -9):
            hint = " Процесс убит системой, обычно из-за нехватки оперативной памяти."
        errors = [line.strip() for line in tail if re.match(r"[\w.]*(Error|Exception|Interrupt)\b.*:", line)]
        reason = f"\n{errors[-1][:1500]}\n" if errors else " "
        raise RuntimeError(f"{module} завершился с кодом {code}.{hint}{reason}Полный лог: {log_path}")


def pack_results(cfg: RunConfig) -> Path:
    """Архив без весов: конфигурация, метрики, предсказания, сырые ответы, логи, версии, копия кода."""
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
    """Базовая модель закреплённого коммита, один раз для обучения и генерации."""
    code = ("import sys; from huggingface_hub import snapshot_download; "
            "print(snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3]))")
    sh([python, "-c", code, cfg.model["repo"], cfg.model["revision"], cfg.base_model_dir])


def reset_smoke(cfg: RunConfig, store) -> None:
    """Быстрая проверка каждый раз начинается с нуля. Обычный запуск эта функция не трогает."""
    if not cfg.smoke_test or not cfg.run_name.endswith("_smoke"):
        raise RuntimeError("Удалять можно только папку быстрой проверки")
    for name in ("checkpoints", "adapter", cfg.answers_name, f"results_genseed{cfg.gen_seed}"):
        shutil.rmtree(cfg.run_dir / name, ignore_errors=True)
        if store is not None:
            store.delete(name)


def train(python, src_dir, cfg: RunConfig, token, store, physical_batch: int = 0) -> None:
    """Обычный запуск — один процесс. Быстрая проверка останавливается на шаге 2 и продолжает с Диска."""
    args = ("--physical-batch", physical_batch)
    if cfg.smoke_test:
        reset_smoke(cfg, store)
        print("=== Быстрая проверка, часть 1: два шага с физическим батчем 1 и загрузка чекпойнта")
        run_stage(python, src_dir, "llm_sft.train", cfg, ("--physical-batch", 1, "--stop-after", 2), token, store)
        if store is not None:
            shutil.rmtree(cfg.run_dir / "checkpoints")
        print("=== Быстрая проверка, часть 2: продолжение с Диска с обычным физическим батчем")
    run_stage(python, src_dir, "llm_sft.train", cfg, args, token, store)


def check_answers_have_adapter(cfg: RunConfig, store) -> None:
    """Вызывается, когда готового адаптера нет нигде. Ответы на Диске тогда получены потерянным адаптером.

    Повторное обучение даст другие веса, и генерация остановилась бы на сверке ответов, но уже после обучения. Чекпойнт
    не спасает: последние шаги всё равно считаются заново.
    """
    found = [ans.IDENTITY] if store.stat(f"{cfg.answers_name}/{ans.IDENTITY}") is not None else []
    for split in cfg.eval_splits:
        parts = [i for i in store.listdir(f"{cfg.answers_name}/{split}") if Path(i["name"]).match("part-*.jsonl")]
        found += [f"{split}: файлов с ответами {len(parts)}"] if parts else []
    if found:
        folder, archive = f"{cfg.remote_root}/{cfg.answers_name}", f"{cfg.run_name}_results.zip"
        raise RuntimeError(
            f"Обучение не начато. На Яндекс Диске есть ответы этого запуска ({folder}; {', '.join(found)}), а адаптера, "
            "которым они получены, целиком нет ни на Диске, ни на этой машине. Новое обучение даст другой адаптер, смешивать "
            "его ответы со старыми нельзя.\n"
            "Если сеанс с этим адаптером ещё открыт, выполните в нём последнюю ячейку: она догрузит адаптер на Диск.\n"
            f"Если нет, переименуйте на Диске папку {cfg.answers_name}, например в {cfg.answers_name}_old, и выполните все ячейки: "
            f"обучение и генерация пройдут заново. Старый архив {archive}, если он там есть, тоже переименуйте, иначе новый его "
            "заменит. Сам ноутбук ничего не удалил")


def check_disk(cfg: RunConfig, store) -> None:
    """Проверка Диска до долгой работы: чтение, свободное место, пробная загрузка.

    Не читается — всегда ошибка: готовое можно принять за отсутствующее и посчитать заново. Не пишется — ошибка, только
    если впереди обучение: его чекпойнты и адаптер некуда было бы сохранить. Генерации запись не нужна.
    Готовым считается только полный комплект: после сбоя загрузки на Диске остаётся папка без манифеста.
    """
    from yadisk_store import YaDiskError
    names = {i["name"] for i in store.listdir()}
    has_adapter = store.bundle_manifest("adapter") is not None
    steps = sorted((i["name"] for i in store.listdir("checkpoints") if i["name"].startswith("step-")), reverse=True)
    has_checkpoint = any(store.bundle_manifest(f"checkpoints/{step}") is not None for step in steps)
    need = cfg.disk_need_bytes(has_checkpoint=has_checkpoint, has_adapter=has_adapter)
    print(f"Папка: {cfg.remote_root}, уже есть: {sorted(names) or 'ничего'}")
    for name, complete in (("adapter", has_adapter), ("checkpoints", has_checkpoint)):
        if name in names and not complete:
            print(f"В папке {name} на Диске нет ни одного полного комплекта, она не используется")
    # Быстрая проверка удаляет прошлые файлы и обучает заново, готовое ей не нужно.
    trained = not cfg.smoke_test and (has_adapter or (cfg.run_dir / "adapter" / "train_meta.json").is_file())
    if not trained and not cfg.smoke_test:
        check_answers_have_adapter(cfg, store)
    try:
        info = store.self_check(need_bytes=need)
    except YaDiskError as e:
        if not trained and (cfg.smoke_test or not cfg.train_without_upload):
            raise RuntimeError(
                f"Диск не принимает файлы: {e}. Обучение не начато: его чекпойнты и адаптер остались бы только на этой машине. "
                "Если готовы рискнуть, поставьте train_without_upload=True: готовое с Диска прочитается, а результаты скачает "
                "браузер в конце, но после обрыва сеанса обучение придётся повторить") from None
        print(f"{LINE}\nВНИМАНИЕ: Диск не принимает файлы: {e}\n"
              f"{'Адаптер уже готов, генерации это не мешает.' if trained else 'Обучение начнётся, но после обрыва сеанса пропадёт.'} "
              f"Новые файлы останутся только на этой машине, последняя ячейка попробует загрузить их ещё раз.\n{LINE}")
        return
    print(f"Яндекс Диск: свободно {info['free'] / 1e9:.1f} ГБ, этому запуску нужно до {need / 1e9:.1f} ГБ")
    print(f"Пробный файл загружен, скачан и проверен, скорость загрузки {info['upload_mb_s']:.1f} МБ/с")
    if info["upload_mb_s"] < 3:
        size = 6 * cfg.model["lora_params"] * cfg.lora_r / 64 / 1e6
        print(f"ВНИМАНИЕ: загрузка медленная, чекпойнт ({size / 1000:.1f} ГБ) будет идти около {size / info['upload_mb_s'] / 60:.0f} мин. "
              "Обучение её не ждёт, но при обрыве сеанса потеряется больше шагов")


def publish_results(cfg: RunConfig, store, archive: Path) -> None:
    folder = cfg.run_dir / f"results_genseed{cfg.gen_seed}"
    store.upload_file(archive, archive.name)  # первым: в архиве есть всё остальное
    files = [p for p in folder.iterdir() if p.is_file()]
    for path in files:
        store.upload_file(path, f"{folder.name}/{path.name}")
    for name in ("environment.txt", "gpu.txt", "config.json"):
        store.upload_file(cfg.run_dir / name, name)
    print(f"На Диск загружены архив и файлы с результатами ({len(files)}), папка {cfg.remote_root}")


OTHER = "other"  # на Диске полный адаптер, но не тот, что на этой машине


def disk_contents(cfg: RunConfig, store, archive: Path) -> dict[str, bool | str | None]:
    """Что из этого запуска лежит на Диске целиком. Проверяет сам Диск, а не помнит, что загружалось. None — не удалось узнать."""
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
    checks = {"адаптер": adapter,
              **{f"ответы {s}": lambda s=s: answers(s) for s in cfg.eval_splits},
              "архив с результатами": lambda: store.has_same_file(store.stat(archive.name), archive)}
    found = {}
    for name, check in checks.items():
        try:
            found[name] = check()
        except Exception:
            found[name] = None
    return found


def save_results(cfg: RunConfig, store, download) -> Path:
    """Сначала архив и скачивание в браузер, потом Диск: его сбой не должен оставить без результатов.

    На Диск догружается всё, что не загрузилось раньше, в том числе адаптер. В конце написано, что там есть, а чего нет.
    """
    archive = pack_results(cfg)
    print(f"{archive}: {archive.stat().st_size / 1e6:.1f} МБ")
    try:
        download(str(archive))
    except Exception as e:
        print(f"ВНИМАНИЕ: браузер не скачал архив ({type(e).__name__}). Скачайте его вручную: панель «Файлы», {archive}")
    if store is None:
        print("Яндекс Диск выключен (use_yadisk=False): адаптер, ответы и архив есть только на этой машине")
    else:
        try:
            publish_results(cfg, store, archive)
        except Exception as e:
            print(f"Результаты не загружены на Диск: {e}")
        for split in cfg.eval_splits:
            rel = f"{cfg.answers_name}/{split}"
            if ans.part_paths(cfg.run_dir / rel):
                ans.upload_missing(cfg.run_dir / rel, store, rel)
        try:
            publish_adapter(cfg, store, cfg.run_dir / "adapter")
        except OtherAdapter:  # что делать после генерации, напишет report_disk
            print("Адаптер не загружен на Диск: там уже лежит другой, он не перезаписан")
        except Exception as e:
            print(f"Адаптер не загружен на Диск: {e}")
        report_disk(cfg, disk_contents(cfg, store, archive))
    print(f"\nНа анализ верните один файл: {archive.name}")
    return archive


def report_disk(cfg: RunConfig, found: dict[str, bool | str | None]) -> None:
    status = {True: "есть, проверено", False: "НЕТ", None: "НЕИЗВЕСТНО, Диск не отвечает",
              OTHER: "ДРУГОЙ, не тот, которым получены эти результаты"}
    print(f"\nНа Яндекс Диске в папке {cfg.remote_root}:")
    for name, ok in found.items():
        print(f"  {name}: {status[ok]}")
    if found["адаптер"] == OTHER:
        print(f"{LINE}\nВНИМАНИЕ: на Яндекс Диске лежит адаптер другого обучения, а адаптер этих результатов есть только на этой "
              f"машине: {cfg.run_dir / 'adapter'}\nАдаптер на Диске не перезаписан. Чтобы сохранить свой, не завершайте сеанс: переименуйте "
              f"на Диске папку {cfg.remote_root}/adapter, например в adapter_other, и выполните эту ячейку ещё раз.\n{LINE}")
    if all(found.values()):
        return
    print(f"{LINE}\nВНИМАНИЕ: результаты НЕ загружены на Яндекс Диск полностью, остальное есть только на этой машине.\n"
          "Убедитесь, что браузер скачал архив: для анализа его достаточно, ответы в нём есть.")
    if not found["адаптер"]:
        print(f"Адаптера в архиве нет. Без него новые ответы этой модели не получить, придётся обучать заново. Если он нужен, "
              f"не завершайте сеанс: скачайте папку {cfg.run_dir / 'adapter'} через панель «Файлы».")
    print(f"Когда Диск снова станет принимать файлы, выполните эту ячейку ещё раз: загрузится только недостающее.\n{LINE}")


def show_metrics(cfg: RunConfig) -> dict:
    m = json.loads((cfg.run_dir / f"results_genseed{cfg.gen_seed}" / "metrics.json").read_text(encoding="utf-8"))
    for split, d in m["splits"].items():
        print(f"{split}: {d['sentences']} предложений, ответов на предложение {cfg.n_samples}")
        for n, v in d["by_votes"].items():
            o = v["official"]
            print(f"  ответов {n}, порог {v['threshold']}:   cF1 {o['cF1']:.4f}   cPrec {o['cPrecision']:.4f}   "
                  f"cRec {o['cRecall']:.4f}   кортежей {v['predicted_tuples']}")
        print(f"  удалено кортежей: {d['dropped_tuples']}, ответов без кортежей: {d['answers_without_tuples']}, "
              f"разных текстов на предложение: {d['mean_distinct_texts_per_sentence']}")
    if cfg.smoke_test:
        print("Быстрая проверка: цифры ничего не значат, важно, что весь путь пройден.")
    elif m["published_test_cf1"] and "test" in m["splits"]:
        got, pub = m["splits"]["test"]["official"]["cF1"], m["published_test_cf1"]
        print(f"Опубликовано (test, {BASE_VOTES} ответов, обучение на train+dev, среднее по 5 сидам инференса): cF1 {pub:.4f}, "
              f"у нас {got:.4f}, разница {got - pub:+.4f}")
        if cfg.data_mode == "train_only":
            print("Наша модель dev при обучении не видела, поэтому это справка, а не проверка воспроизведения.")
        elif (cfg.model_key, cfg.lang, cfg.subtask) == ("mistral-small-3.2-24b", "rus", 2):
            print("Ожидаемый диапазон воспроизведения 0.565–0.585: " + ("попали" if 0.565 <= got <= 0.585 else "НЕ попали"))
    return m


# ---------- Несколько запусков подряд (эксперимент 03) ----------
RULE = "=" * 80


def plan_runs(runs, models: dict, smoke_test: bool, **common) -> list[RunConfig]:
    """Проверяет весь список, карту и место до начала работы. В быстром режиме возвращает только первый запуск.

    runs — пары (модель, сид обучения), models — параметры каждой модели. gen_seed запуска = gen_seed модели + сид.
    """
    cfgs, names = [], []
    for run in runs:
        if not (isinstance(run, (tuple, list)) and len(run) == 2 and run[0] in models
                and type(run[1]) is int and 0 <= run[1] < 100):
            raise ValueError(f"RUNS: {run!r} не подходит, нужна пара (модель, сид), например (\"mistral\", 0). Модели: {', '.join(models)}")
        name, seed = run
        if (name, seed) in names:
            raise ValueError(f"RUNS: запуск {(name, seed)} указан дважды")
        names.append((name, seed))
        params = {**common, **models[name]}
        cfgs.append(RunConfig(**{**params, "gen_seed": params["gen_seed"] + seed}, seed=seed, smoke_test=smoke_test))
    if not cfgs:
        raise ValueError("RUNS: список пуст")

    gpu_name, gib = detect_gpu()
    select_profile(gpu_name, gib)  # карта, которая не подходит ни одной модели
    profiles = []
    for cfg in cfgs:
        try:
            profiles.append(select_profile(gpu_name, gib, cfg))
        except RuntimeError as e:
            fit = [n for n, c in zip(names, cfgs) if c.model["family"] == "mistral"] or [("mistral", 0), ("mistral", 1)]
            raise RuntimeError(f"На этой карте оставьте в списке только mistral: RUNS = {fit}\n{e}") from None
    if smoke_test:
        cfgs = cfgs[:1]
    print(f"Карта: {gpu_name}, {gib:.1f} ГиБ")
    for i, (cfg, profile) in enumerate(zip(cfgs, profiles), 1):
        print(f"Запуск {i} из {len(cfgs)}: {cfg.run_name}, сид генерации {cfg.gen_seed}, ответов {cfg.n_samples}, "
              f"профиль {profile.name}, физический батч {profile.physical_batch}")
    free = shutil.disk_usage(Path(cfgs[0].work_dir).parent).free / 1e9
    to_download = len({c.base_model_dir for c in cfgs if not c.base_model_dir.exists()})
    need = 25 + 20 * to_download
    print(f"Свободно на локальном диске: {free:.0f} ГБ")
    if to_download and free < need:
        raise RuntimeError(f"Нужно около {need} ГБ локального диска: модели по 14–16 ГБ (скачать: {to_download}), окружение, чекпойнты")
    return cfgs


def check_disk_early(cfgs: list[RunConfig], stores: list) -> None:
    """Проверка Диска, пока пользователь у экрана. Останавливает, только если начать нельзя ни один запуск.

    Достаточно первого запуска, который можно начать: каждый запуск ещё раз проверит Диск перед своей работой.
    """
    errors = []
    for cfg, store in zip(cfgs, stores):
        try:
            return check_disk(cfg, store)
        except Exception as e:
            errors.append(f"{cfg.run_name}: {e}")
            print(f"ВНИМАНИЕ: этот запуск сейчас начать нельзя. {errors[-1]}")
    raise RuntimeError("Ни один запуск из RUNS начать нельзя.\n" + "\n".join(errors))


def show_loss(cfg: RunConfig) -> None:
    """График потерь. Его сбой не должен остановить запуск перед генерацией."""
    try:
        import plots
        from IPython.display import display
        meta = json.loads((cfg.run_dir / "adapter" / "train_meta.json").read_text(encoding="utf-8"))
        display(plots.plot_loss(meta["history"], meta["steps_per_epoch"], val_history=meta["val_history"]))
    except Exception as e:
        print(f"График не построен ({type(e).__name__}: {e}). Числа есть в train_meta.json, он попадёт в архив")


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


def run_one(python, src_dir, cfg: RunConfig, store, token, physical_batch: int, row: dict) -> None:
    """Один запуск целиком. В row сразу записывается то, что уже получено: запуск может упасть и после метрик."""
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (cfg.run_dir / "gpu.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    (cfg.run_dir / "environment.txt").write_text(freeze(python))
    if store is not None:
        check_disk(cfg, store)
    print(f"Базовая модель: {cfg.base_model_dir}, скачивается, если её ещё нет")
    download_base_model(python, cfg)
    print("\n=== Обучение")
    train(python, src_dir, cfg, token, store, physical_batch)
    show_loss(cfg)
    print("\n=== Генерация ответов")
    run_stage(python, src_dir, "llm_sft.generate", cfg, token=token, store=store)
    print("\n=== Голосование и официальная оценка")
    run_stage(python, src_dir, "llm_sft.finalize", cfg)
    row["cf1"] = {split: d["official"]["cF1"] for split, d in show_metrics(cfg)["splits"].items()}
    print("\n=== Сохранение результатов")
    archive = save_results(cfg, store, browser_download)
    row["archive"] = archive.name
    full = store is None or all(ok is True for ok in disk_contents(cfg, store, archive).values())
    row["status"] = "готов" if full else "готов, на Диске не всё"


def print_summary(cfgs: list[RunConfig], rows: list[dict]) -> None:
    print(f"\n{RULE}\nИтог. cF1 при {cfgs[0].vote_sizes[0]} ответах\n")
    width = max(len(c.run_name) for c in cfgs)
    print(f"{'запуск':<{width}}  {'статус':<22}  {'dev':>6}  {'test':>6}  {'время':>10}  архив")
    for cfg, row in zip(cfgs, rows):
        dev, test = (f"{row['cf1'][s]:.4f}" if s in row["cf1"] else "—" for s in ("dev", "test"))
        minutes = round(row["seconds"] / 60)
        print(f"{cfg.run_name:<{width}}  {row['status']:<22}  {dev:>6}  {test:>6}  {f'{minutes // 60} ч {minutes % 60:02d} мин':>10}  "
              f"{row['archive'] or '—'}")
    print(f"\nАрхивы на этой машине: {cfgs[0].run_dir.parent}\n{RULE}")


def run_all(python, src_dir, cfgs: list[RunConfig], stores: list, token=None, physical_batch: int = 0) -> None:
    """Запуски по очереди, каждый целиком. Сбой одного не мешает остальным, но в конце даёт ошибку.

    Остановка пользователем (KeyboardInterrupt) прерывает всё. Готовое при повторе не пересчитывается.
    """
    rows = [{"status": "не начат", "cf1": {}, "seconds": 0, "archive": None} for _ in cfgs]
    errors = []
    try:
        for i, (cfg, store, row) in enumerate(zip(cfgs, stores, rows), 1):
            print(f"\n{RULE}\nЗапуск {i} из {len(cfgs)}: {cfg.run_name}\n{RULE}")
            row["status"], started = "прерван", time.time()
            try:
                run_one(python, src_dir, cfg, store, token, physical_batch, row)
            except Exception as e:
                row["status"] = "СБОЙ"
                errors.append(f"{cfg.run_name}: {type(e).__name__}: {e}")
                print(f"\n{LINE}\nСБОЙ в запуске {i} из {len(cfgs)}. {errors[-1]}\n{LINE}")
                if not isinstance(e, RuntimeError):  # не наше сообщение: без места в коде причину не найти
                    print("".join(traceback.format_tb(e.__traceback__)))
            finally:
                row["seconds"] = time.time() - started
    finally:
        print_summary(cfgs, rows)
    if errors:
        raise RuntimeError(f"Сбоев: {len(errors)} из {len(cfgs)}. Устраните причину и выполните эту ячейку ещё раз: готовое не "
                           "пересчитывается.\n" + "\n".join(errors))
    if cfgs[0].smoke_test:
        print("Быстрая проверка пройдена. Для основных запусков поставьте SMOKE_TEST = False и выполните все ячейки")

"""Чекпойнты обучения: локальная папка и комплект на Яндекс Диске.

Чекпойнт step-000120 означает, что сделано ровно 120 шагов оптимизатора. Физического батча в нём нет,
порядок примеров восстанавливается из сида и номера шага, поэтому продолжать можно на другой карте.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .config import digest

_STEP = re.compile(r"^step-(\d{6})$")


def trainable(model) -> dict:
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(s["cuda"])


def save_checkpoint(root, step: int, model, optimizer, scheduler, identity: dict, history: list) -> Path:
    """Пишет во временную папку и переименовывает, чтобы обрыв не оставил полузаписанный чекпойнт."""
    root = Path(root)
    final, tmp = root / f"step-{step:06d}", root / f".tmp-step-{step:06d}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file({n: p.detach().cpu().contiguous() for n, p in trainable(model).items()},
              str(tmp / "trainable.safetensors"))
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": rng_state()},
               tmp / "training_state.pt")
    (tmp / "state.json").write_text(json.dumps(
        {"step": step, "identity": identity, "identity_digest": digest(identity), "history": history},
        ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    return final


def check_identity(saved: dict, current: dict, what: str) -> None:
    diff = {k: (saved.get(k), current.get(k)) for k in saved.keys() | current.keys()
            if saved.get(k) != current.get(k)}
    if diff:
        raise RuntimeError(f"{what} получен с другими параметрами, продолжать нельзя (было, стало): {diff}")


def load_checkpoint(path, model, optimizer, scheduler, identity: dict) -> tuple[int, list]:
    path = Path(path)
    state = json.loads((path / "state.json").read_text(encoding="utf-8"))
    check_identity(state["identity"], json.loads(json.dumps(identity)), f"Чекпойнт {path.name}")
    params, saved = trainable(model), load_file(str(path / "trainable.safetensors"))
    if params.keys() != saved.keys():
        raise RuntimeError(f"Имена параметров не совпали: {sorted(params.keys() ^ saved.keys())[:4]}")
    with torch.no_grad():
        for n, p in params.items():
            if p.shape != saved[n].shape or p.dtype != saved[n].dtype:
                raise RuntimeError(f"{n}: {saved[n].shape} {saved[n].dtype} вместо {p.shape} {p.dtype}")
            p.copy_(saved[n])
    # Файл создан этим же кодом, внутри состояние RNG Python и numpy, поэтому weights_only=False.
    extra = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(extra["optimizer"])
    scheduler.load_state_dict(extra["scheduler"])
    set_rng_state(extra["rng"])
    return state["step"], state["history"]


def _steps(names) -> list[int]:
    return sorted((int(m.group(1)) for m in map(_STEP.match, names) if m), reverse=True)


def latest_local(root) -> Path | None:
    root = Path(root)
    steps = _steps(p.name for p in root.iterdir()) if root.is_dir() else []
    return root / f"step-{steps[0]:06d}" if steps else None


def fetch_latest(root, store, log=print) -> Path | None:
    """Самый новый полный чекпойнт: локальный или с Диска.

    Пропускаются только неполные комплекты. Если полный чекпойнт новее локального не скачался или Диск не отдал
    список, это ошибка: продолжить молча значило бы начать обучение заново и потерять часы.
    """
    from yadisk_store import YaDiskError
    root, local = Path(root), latest_local(root)
    if store is None:
        return local
    local_step = _steps([local.name])[0] if local else -1
    rel = "checkpoints"
    try:
        for step in _steps(i["name"] for i in store.listdir("checkpoints")):
            if step <= local_step:
                break
            rel = f"checkpoints/step-{step:06d}"
            if store.bundle_manifest(rel) is None:
                log(f"{rel} на Диске неполный, пропускаю")
                continue
            log(f"Скачиваю {rel}")
            store.download_bundle(rel, root / f"step-{step:06d}")
            return root / f"step-{step:06d}"
    except (YaDiskError, ValueError) as e:  # ValueError — испорченный JSON манифеста
        what = "список чекпойнтов на Диске не получен" if rel == "checkpoints" else f"чекпойнт {rel} есть на Диске, но не скачался"
        raise RuntimeError(
            f"Обучение не начато: {what} ({e}). Выполните ячейку ещё раз, обучение продолжится с чекпойнта. Если ошибка "
            f"повторяется, проверьте Диск; папку {store.root}/{rel} удаляйте, только если готовы потерять эти шаги") from None
    return local


class CheckpointUploader:
    """Загружает чекпойнты в фоне и не задерживает обучение.

    Одновременно идёт одна загрузка, в очереди стоит только самый новый чекпойнт: если Диск медленный,
    промежуточные пропускаются. Старый комплект на Диске удаляется после проверки нового. На локальном диске
    остаются самый новый чекпойнт, загружаемый и стоящий в очереди.
    """

    def __init__(self, root, store, log=print):
        self.root, self.store, self.log = Path(root), store, log
        self.last_error: Exception | None = None  # ошибка загрузки самого свежего из отправленных чекпойнтов
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._active: Path | None = None
        self._queued: Path | None = None

    def submit(self, path: Path) -> None:
        with self._lock:
            if self.store is not None:
                if self._queued is not None:
                    self.log(f"Диск не успевает: {self._queued.name} пропущен, его заменит {path.name}")
                self._queued = path
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._work, daemon=True)
                    self._thread.start()
                elif self._active is not None:
                    self.log(f"{self._active.name} ещё загружается, {path.name} в очереди, обучение идёт дальше")
            self._clean_local()

    def wait(self, timeout: float | None = None) -> bool:
        """Дождаться загрузки вместе с очередью. False — за timeout секунд не закончилась."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def cancel(self) -> None:
        """Чекпойнты больше не нужны: очередь сбрасывается, текущая загрузка прервётся сама. Не ждёт."""
        self._cancel.set()
        with self._lock:
            self._queued = None

    def drop_incomplete(self, except_name: str = "") -> None:
        """Удаляет с Диска неполные комплекты: продолжить с них нельзя, а место они занимают."""
        from yadisk_store import UploadCancelled
        try:
            for old in _steps(i["name"] for i in self.store.listdir("checkpoints")):
                rel = f"checkpoints/step-{old:06d}"
                if rel != f"checkpoints/{except_name}" and self.store.bundle_manifest(rel) is None:
                    self.store.delete(rel)
        except UploadCancelled:
            raise
        except Exception as e:
            self.log(f"Неполные чекпойнты на Диске не удалены, они занимают место: {e}")

    def _clean_local(self) -> None:
        """Вызывается под замком."""
        steps = _steps(p.name for p in self.root.iterdir()) if self.root.is_dir() else []
        for step in steps[1:]:
            path = self.root / f"step-{step:06d}"
            if path not in (self._active, self._queued):
                shutil.rmtree(path, ignore_errors=True)

    def _work(self) -> None:
        while True:
            with self._lock:
                self._active = None
                self._clean_local()
                if self._queued is None or self._cancel.is_set():
                    self._thread = None
                    return
                self._active, self._queued = self._queued, None
                path = self._active
            self._upload(path)

    def _upload(self, path: Path) -> None:
        from yadisk_store import UploadCancelled
        step, started = _steps([path.name])[0], time.time()
        try:
            with self.store.cancel_on(self._cancel):
                self.drop_incomplete(except_name=path.name)
                self.store.upload_bundle(path, f"checkpoints/{path.name}", {"step": step})
                if self.store.bundle_manifest(f"checkpoints/{path.name}") is None:
                    raise RuntimeError("после загрузки комплект неполный")
        except UploadCancelled:
            self.log(f"Загрузка {path.name} прервана: обучение закончено, чекпойнт не нужен")
            return
        except Exception as e:  # обучение важнее: локальный чекпойнт остаётся, следующий попробует снова
            self.last_error = e
            self.log(f"ВНИМАНИЕ: чекпойнт {path.name} не загружен на Диск: {e}")
            return
        self.last_error = None
        self.log(f"Чекпойнт {path.name} загружен на Диск и проверен за {(time.time() - started) / 60:.1f} мин")
        try:
            for old in _steps(i["name"] for i in self.store.listdir("checkpoints")):
                if old < step:
                    self.store.delete(f"checkpoints/step-{old:06d}")
        except Exception as e:
            self.log(f"Старый чекпойнт не удалён с Диска и занимает место, попробую после следующей загрузки: {e}")


def store_from_env(cfg, log=print):
    """Токен приходит в процесс только через переменную окружения."""
    if not cfg.use_yadisk:
        return None
    from yadisk_store import YaDiskStore
    token = os.environ.pop("YANDEX_DISK_TOKEN", "")  # дочерние процессы vLLM его не получат
    return YaDiskStore(token, cfg.remote_root, log=log)

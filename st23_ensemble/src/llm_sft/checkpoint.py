"""Training checkpoints: a local folder and a bundle on Yandex Disk.

Checkpoint step-000120 means that exactly 120 optimizer steps are done. It does not store the physical batch size,
the order of examples is restored from the seed and the step number, so training can resume on another GPU.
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

from .config import check_identity, digest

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


def save_checkpoint(root, step: int, model, optimizer, scheduler, identity: dict, history: list,
                    val_history: list = ()) -> Path:
    """Writes to a temporary folder and renames it, so that a break leaves no half-written checkpoint."""
    root = Path(root)
    final, tmp = root / f"step-{step:06d}", root / f".tmp-step-{step:06d}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file({n: p.detach().cpu().contiguous() for n, p in trainable(model).items()},
              str(tmp / "trainable.safetensors"))
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": rng_state()},
               tmp / "training_state.pt")
    (tmp / "state.json").write_text(json.dumps(
        {"step": step, "identity": identity, "identity_digest": digest(identity), "history": history,
         "val_history": list(val_history)},
        ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    return final


def load_checkpoint(path, model, optimizer, scheduler, identity: dict) -> tuple[int, list, list]:
    path = Path(path)
    state = json.loads((path / "state.json").read_text(encoding="utf-8"))
    check_identity(state["identity"], json.loads(json.dumps(identity)), f"Checkpoint {path.name}")
    params, saved = trainable(model), load_file(str(path / "trainable.safetensors"))
    if params.keys() != saved.keys():
        raise RuntimeError(f"Parameter names do not match: {sorted(params.keys() ^ saved.keys())[:4]}")
    with torch.no_grad():
        for n, p in params.items():
            if p.shape != saved[n].shape or p.dtype != saved[n].dtype:
                raise RuntimeError(f"{n}: {saved[n].shape} {saved[n].dtype} instead of {p.shape} {p.dtype}")
            p.copy_(saved[n])
    # The file is created by this code and contains the RNG state of Python and numpy, hence weights_only=False.
    extra = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(extra["optimizer"])
    scheduler.load_state_dict(extra["scheduler"])
    set_rng_state(extra["rng"])
    return state["step"], state["history"], state.get("val_history", [])  # checkpoints of experiment 02 have no dev series


def _steps(names) -> list[int]:
    return sorted((int(m.group(1)) for m in map(_STEP.match, names) if m), reverse=True)


def latest_local(root) -> Path | None:
    root = Path(root)
    steps = _steps(p.name for p in root.iterdir()) if root.is_dir() else []
    return root / f"step-{steps[0]:06d}" if steps else None


def fetch_latest(root, store, log=print) -> Path | None:
    """The newest complete checkpoint, local or from Yandex Disk.

    Only incomplete bundles are skipped. If a complete checkpoint newer than the local one fails to download or Yandex Disk does not return
    the list, this is an error: continuing silently would restart training and lose hours.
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
                log(f"{rel} is incomplete on Yandex Disk, skipping")
                continue
            log(f"Downloading {rel}")
            store.download_bundle(rel, root / f"step-{step:06d}")
            return root / f"step-{step:06d}"
    except (YaDiskError, ValueError) as e:  # ValueError — corrupted JSON of the manifest
        what = "the list of checkpoints on Yandex Disk was not received" if rel == "checkpoints" else f"checkpoint {rel} is on Yandex Disk but could not be downloaded"
        raise RuntimeError(
            f"Training was not started: {what} ({e}). Run the cell again, training will resume from the checkpoint. If the error "
            f"persists, check Yandex Disk; delete the folder {store.root}/{rel} only if you are ready to lose these steps") from None
    return local


class CheckpointUploader:
    """Uploads checkpoints in the background without delaying training.

    One upload runs at a time and only the newest checkpoint is queued: if Yandex Disk is slow,
    intermediate checkpoints are skipped. The old bundle on Yandex Disk is deleted after the new one is verified. The local disk
    keeps the newest checkpoint, the one being uploaded and the queued one.
    """

    def __init__(self, root, store, log=print):
        self.root, self.store, self.log = Path(root), store, log
        self.last_error: Exception | None = None  # upload error of the most recent checkpoint sent
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._active: Path | None = None
        self._queued: Path | None = None

    def submit(self, path: Path) -> None:
        with self._lock:
            if self.store is not None:
                if self._queued is not None:
                    self.log(f"Yandex Disk is too slow: {self._queued.name} is skipped and replaced by {path.name}")
                self._queued = path
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._work, daemon=True)
                    self._thread.start()
                elif self._active is not None:
                    self.log(f"{self._active.name} is still uploading, {path.name} is queued, training continues")
            self._clean_local()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the upload including the queue. False: not finished within timeout seconds."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def cancel(self) -> None:
        """Checkpoints are no longer needed: the queue is dropped, the current upload stops by itself. Does not wait."""
        self._cancel.set()
        with self._lock:
            self._queued = None

    def drop_incomplete(self, except_name: str = "") -> None:
        """Deletes incomplete bundles from Yandex Disk: they cannot be resumed from and take up space."""
        from yadisk_store import UploadCancelled
        try:
            for old in _steps(i["name"] for i in self.store.listdir("checkpoints")):
                rel = f"checkpoints/step-{old:06d}"
                if rel != f"checkpoints/{except_name}" and self.store.bundle_manifest(rel) is None:
                    self.store.delete(rel)
        except UploadCancelled:
            raise
        except Exception as e:
            self.log(f"Incomplete checkpoints were not deleted from Yandex Disk and take up space: {e}")

    def _clean_local(self) -> None:
        """Called with the lock held."""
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
                    raise RuntimeError("the bundle is incomplete after the upload")
        except UploadCancelled:
            self.log(f"Upload of {path.name} stopped: training is finished, the checkpoint is not needed")
            return
        except Exception as e:  # training matters more: the local checkpoint stays, the next one will try again
            self.last_error = e
            self.log(f"WARNING: checkpoint {path.name} was not uploaded to Yandex Disk: {e}")
            return
        self.last_error = None
        self.log(f"Checkpoint {path.name} uploaded to Yandex Disk and verified in {(time.time() - started) / 60:.1f} min")
        try:
            for old in _steps(i["name"] for i in self.store.listdir("checkpoints")):
                if old < step:
                    self.store.delete(f"checkpoints/step-{old:06d}")
        except Exception as e:
            self.log(f"The old checkpoint was not deleted from Yandex Disk and takes up space, will retry after the next upload: {e}")


def store_from_env(cfg, log=print):
    """The token reaches the process only through an environment variable."""
    if not cfg.use_yadisk:
        return None
    from yadisk_store import YaDiskStore
    token = os.environ.pop("YANDEX_DISK_TOKEN", "")  # vLLM child processes will not receive it
    return YaDiskStore(token, cfg.remote_root, log=log)

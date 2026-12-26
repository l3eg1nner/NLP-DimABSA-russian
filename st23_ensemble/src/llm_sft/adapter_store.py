"""Trained adapter: find it locally or on Yandex Disk, upload it to Yandex Disk. No torch: the module is also used by the kernel of Colab."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .config import RunConfig, check_identity

LINE = "!" * 80


class OtherAdapter(RuntimeError):
    """Yandex Disk holds a complete adapter from a different training run."""


def fetch_adapter(cfg: RunConfig, store, log=print) -> Path | None:
    """The trained adapter, local or from Yandex Disk. Checks that it was trained with the same parameters."""
    path = cfg.run_dir / "adapter"
    if not (path / "train_meta.json").is_file():
        if store is None:
            return None
        from yadisk_store import YaDiskError
        try:
            if store.bundle_manifest("adapter") is None:
                return None
            log("Downloading the trained adapter from Yandex Disk")
            store.download_bundle("adapter", path)
        except YaDiskError as e:  # continuing would mean training again what is already done
            raise RuntimeError(f"Could not check or download the trained adapter from Yandex Disk ({e}). Run the cell again") from None
    saved = json.loads((path / "train_meta.json").read_text(encoding="utf-8"))["identity"]
    check_identity({k: v for k, v in saved.items() if k != "data_digest"}, cfg.train_identity(), "Adapter")
    return path


def weights_sha256(manifest: dict, path: Path) -> tuple[str | None, str]:
    """sha256 sha256 of the adapter weights: on Yandex Disk (from the manifest) and local."""
    from yadisk_store import file_hashes
    name = "adapter_model.safetensors"
    remote = next((f["sha256"] for f in manifest["files"] if f["name"] == name), None)
    return remote, file_hashes(path / name)["sha256"]


def check_same_adapter(cfg: RunConfig, manifest: dict, path: Path) -> None:
    """The adapter on Yandex Disk must be the local one: answers may already have been generated with it."""
    remote, local = weights_sha256(manifest, path)
    if remote != local:
        raise OtherAdapter(
            f"Yandex Disk already holds another adapter of this run (sha256 {str(remote)[:12]}, local {local[:12]}). "
            f"Nothing was overwritten. To use the adapter from Yandex Disk, delete the local folder {cfg.run_dir}. To keep "
            f"the local one, rename the folder {cfg.remote_root} on Yandex Disk. Then run all cells")


def publish_adapter(cfg: RunConfig, store, path: Path, log=print) -> None:
    """Uploads the adapter and removes the checkpoints. A repeated call finishes what the previous one did not.

    If the adapter is not uploaded, YaDiskError is raised and the checkpoints stay: after a session break they are the only way to resume.
    """
    from yadisk_store import YaDiskError
    if store is not None:
        manifest = store.bundle_manifest("adapter")
        if manifest is not None:
            check_same_adapter(cfg, manifest, path)
        else:
            store.upload_bundle(path, "adapter")
            if store.bundle_manifest("adapter") is None:
                raise YaDiskError("the adapter bundle is incomplete after the upload")
            log("Adapter uploaded to Yandex Disk and verified")
    if cfg.keep_last_checkpoint:
        return
    if store is not None:
        try:
            store.delete("checkpoints")
        except YaDiskError as e:
            log(f"WARNING: checkpoints were not deleted from Yandex Disk and take up space ({e}). Running the cell again will delete them")
    shutil.rmtree(cfg.run_dir / "checkpoints", ignore_errors=True)


def publish_or_warn(cfg: RunConfig, store, path: Path, log=print) -> None:
    """End of training: if Yandex Disk rejects the adapter, the GPU should not idle, generation does not need it there."""
    from yadisk_store import YaDiskError
    try:
        publish_adapter(cfg, store, path, log)
    except YaDiskError as e:
        log(f"\n{LINE}\nWARNING: training is finished, but the adapter was NOT uploaded to Yandex Disk.\nReason: {e}\n"
            f"It exists only on this machine: {path}\nGeneration is not affected and starts next. The last cell of the notebook "
            f"will try to upload the adapter again, keep the session alive until then.\n{LINE}")

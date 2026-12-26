"""Готовый адаптер: найти локально или на Диске, загрузить на Диск. Без torch: модуль нужен и ядру Colab."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .config import RunConfig, check_identity

LINE = "!" * 80


class OtherAdapter(RuntimeError):
    """На Диске лежит полный адаптер, но другого обучения."""


def fetch_adapter(cfg: RunConfig, store, log=print) -> Path | None:
    """Готовый адаптер: локальный или с Диска. Проверяет, что он обучен с теми же параметрами."""
    path = cfg.run_dir / "adapter"
    if not (path / "train_meta.json").is_file():
        if store is None:
            return None
        from yadisk_store import YaDiskError
        try:
            if store.bundle_manifest("adapter") is None:
                return None
            log("Скачиваю готовый адаптер с Диска")
            store.download_bundle("adapter", path)
        except YaDiskError as e:  # продолжить значило бы обучать заново то, что уже готово
            raise RuntimeError(f"Не удалось проверить или скачать готовый адаптер с Диска ({e}). Выполните ячейку ещё раз") from None
    saved = json.loads((path / "train_meta.json").read_text(encoding="utf-8"))["identity"]
    check_identity({k: v for k, v in saved.items() if k != "data_digest"}, cfg.train_identity(), "Адаптер")
    return path


def weights_sha256(manifest: dict, path: Path) -> tuple[str | None, str]:
    """sha256 весов адаптера: на Диске (из манифеста) и локально."""
    from yadisk_store import file_hashes
    name = "adapter_model.safetensors"
    remote = next((f["sha256"] for f in manifest["files"] if f["name"] == name), None)
    return remote, file_hashes(path / name)["sha256"]


def check_same_adapter(cfg: RunConfig, manifest: dict, path: Path) -> None:
    """Адаптер на Диске должен быть тем же, что локальный: по нему уже могли получить ответы."""
    remote, local = weights_sha256(manifest, path)
    if remote != local:
        raise OtherAdapter(
            f"На Яндекс Диске уже лежит другой адаптер этого запуска (sha256 {str(remote)[:12]}, локальный {local[:12]}). "
            f"Ничего не перезаписано. Чтобы взять адаптер с Диска, удалите локальную папку {cfg.run_dir}. Чтобы оставить "
            f"локальный, переименуйте на Диске папку {cfg.remote_root}. Затем выполните все ячейки")


def publish_adapter(cfg: RunConfig, store, path: Path, log=print) -> None:
    """Загружает адаптер и убирает чекпойнты. Повторный вызов доделывает то, что не успел предыдущий.

    Если адаптер не загружен, это YaDiskError, а чекпойнты остаются: после обрыва сеанса продолжить можно только с них.
    """
    from yadisk_store import YaDiskError
    if store is not None:
        manifest = store.bundle_manifest("adapter")
        if manifest is not None:
            check_same_adapter(cfg, manifest, path)
        else:
            store.upload_bundle(path, "adapter")
            if store.bundle_manifest("adapter") is None:
                raise YaDiskError("после загрузки комплект адаптера неполный")
            log("Адаптер загружен на Диск и проверен")
    if cfg.keep_last_checkpoint:
        return
    if store is not None:
        try:
            store.delete("checkpoints")
        except YaDiskError as e:
            log(f"ВНИМАНИЕ: чекпойнты на Диске не удалены и занимают место ({e}). Их удалит повторный запуск ячейки")
    shutil.rmtree(cfg.run_dir / "checkpoints", ignore_errors=True)


def publish_or_warn(cfg: RunConfig, store, path: Path, log=print) -> None:
    """Конец обучения: если Диск не принял адаптер, карта не должна простаивать, генерации он на Диске не нужен."""
    from yadisk_store import YaDiskError
    try:
        publish_adapter(cfg, store, path, log)
    except YaDiskError as e:
        log(f"\n{LINE}\nВНИМАНИЕ: обучение закончено, но адаптер НЕ загружен на Яндекс Диск.\nПричина: {e}\n"
            f"Он есть только на этой машине: {path}\nГенерации это не мешает, переходим к ней. Последняя ячейка ноутбука "
            f"попробует загрузить адаптер ещё раз, до этого не завершайте сеанс.\n{LINE}")

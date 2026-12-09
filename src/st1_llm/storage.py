"""ST1 artifact paths and publication through the team YaDiskStore."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid
import zipfile

from yadisk_store import YaDiskError, YaDiskStore

from .evaluation import write_json


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inventory(path, exclude=()):
    return {str(file.relative_to(path)): {"size": file.stat().st_size, "sha256": sha256(file)}
            for file in sorted(path.rglob("*")) if file.is_file()
            and file.name not in exclude and not file.name.endswith(".tmp")}


class Storage:
    def __init__(self, destination):
        self.destination = destination.rstrip("/")
        self.local = destination == "local"
        self.yadisk = None
        if destination.startswith("yadisk:"):
            self.yadisk = YaDiskStore(os.environ.pop("YANDEX_DISK_TOKEN", ""),
                                      destination.removeprefix("yadisk:"))
        elif ":" in destination:
            raise ValueError("Use yadisk:<directory>, a persistent filesystem path, or local")

    def target(self, relative):
        root = f"disk:/{self.yadisk.root}" if self.yadisk else self.destination
        return f"{root}/{relative}"

    def preflight(self):
        if self.local:
            return
        if self.yadisk:
            info = self.yadisk.self_check(need_bytes=0)
            print(f"Яндекс Диск: свободно {info['free'] / 1e9:.1f} ГБ. "
                  f"Пробный файл проверен, загрузка {info['upload_mb_s']:.1f} МБ/с.", flush=True)
            return
        Path(self.destination).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe"
            path.write_bytes(b"DimABSA ST1 write/read check")
            self.put_file(path, f"_preflight/{uuid.uuid4().hex}")
    def put_file(self, file, relative):
        if self.local:
            return
        if self.yadisk:
            if not self.yadisk.has_same_file(self.yadisk.stat(relative), file):
                self.yadisk.upload_file(file, relative)
            return
        path = Path(self.target(relative))
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copy2(file, pending)
            if sha256(pending) != sha256(file):
                raise OSError(f"File verification failed for {path}")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

    def upload(self, path, relative):
        if not self.local:
            for file in sorted(path.rglob("*")):
                name = file.relative_to(path)
                if file.is_file() and "checkpoints" not in name.parts:
                    self.put_file(file, f"{relative}/{name}")

    def upload_checkpoint(self, path, relative):
        if self.yadisk:
            manifest = self.yadisk.upload_bundle(path, relative)
            if self.yadisk.bundle_manifest(relative) != manifest:
                raise OSError(f"Checkpoint bundle not confirmed: {relative}")
        else:
            self.upload(path, relative)

    def get_file(self, file, relative):
        if self.local:
            raise FileNotFoundError(file)
        if self.yadisk:
            try:
                self.yadisk.download_file(relative, file)
            except YaDiskError as error:
                if error.status == 404:
                    raise FileNotFoundError(relative) from error
                raise
            return
        file.parent.mkdir(parents=True, exist_ok=True)
        pending = file.with_suffix(file.suffix + ".download.tmp")
        try:
            shutil.copy2(self.target(relative), pending)
            pending.replace(file)
        finally:
            pending.unlink(missing_ok=True)

    def get_optional(self, file, relative):
        try:
            self.get_file(file, relative)
        except FileNotFoundError:
            return False
        return True

    def restore_checkpoint(self, path, relative, artifacts):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="restore-", dir=path.parent) as temp:
            restored = Path(temp) / "checkpoint"
            if self.yadisk:
                self.yadisk.download_bundle(relative, restored)
            else:
                for name in artifacts:
                    file = Path(name)
                    if file.is_absolute() or ".." in file.parts:
                        raise ValueError(f"Invalid checkpoint path: {name}")
                    self.get_file(restored / file, f"{relative}/{name}")
            if inventory(restored) != artifacts:
                raise OSError("Restored checkpoint differs from its manifest")
            if path.exists():
                shutil.rmtree(path)
            restored.rename(path)

    def pack_results(self, path, relative):
        archive_path = path / f"{path.name}_results.zip"
        artifacts = {name: info for name, info in inventory(
            path, {"manifest.json", "COMPLETED.json", archive_path.name, "latest.json"}).items()
            if "checkpoints" not in Path(name).parts}
        write_json(path / "manifest.json", {"artifacts": artifacts, "destination": self.target(relative)})
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(artifacts.keys() | {"manifest.json"}):
                file = Path(name)
                if ({"checkpoints", "validation_predictions"} & set(file.parts) or
                        file.suffix in {".pt", ".pth", ".safetensors", ".bin", ".ckpt"}):
                    continue
                # Include official submission-format outputs for team evaluation.
                if "predictions" in file.parts and (file.suffix != ".jsonl" or
                                                    {"individual", "cv", "tuning"} & set(file.parts)):
                    continue
                archive.write(path / name, name)
        artifacts[archive_path.name] = {"size": archive_path.stat().st_size, "sha256": sha256(archive_path)}
        write_json(path / "manifest.json", {"artifacts": artifacts, "destination": self.target(relative)})
        return archive_path

    def finish(self, path, relative):
        archive = path / f"{path.name}_results.zip"
        if not archive.is_file():
            self.pack_results(path, relative)
        self.put_file(archive, f"{relative}/{archive.name}")
        self.upload(path, relative)
        status = {"completed": True, "storage": "local" if self.local else "verified",
                  "manifest_sha256": sha256(path / "manifest.json")}
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "COMPLETED.json"
            write_json(marker, status)
            self.put_file(marker, f"{relative}/COMPLETED.json")
        write_json(path / "COMPLETED.json", status)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

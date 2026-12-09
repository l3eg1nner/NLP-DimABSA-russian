"""Versioned checkpoints and verified local or rclone publication."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid
import zipfile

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
        self.remote = ":" in destination
        self.local = destination == "local"

    @staticmethod
    def rclone(*args):
        return subprocess.run(["rclone", *args], check=True, stdout=subprocess.PIPE).stdout

    def target(self, relative):
        return f"{self.destination}/{relative}"

    def preflight(self):
        if self.local:
            return
        if self.remote:
            remote = self.destination.split(":", 1)[0] + ":"
            if remote not in self.rclone("listremotes").decode().splitlines():
                raise RuntimeError(f"Configure rclone remote {remote} or use a persistent filesystem path")
        else:
            Path(self.destination).mkdir(parents=True, exist_ok=True)
        marker = f"_preflight/{uuid.uuid4().hex}"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe"
            path.write_bytes(b"DimABSA ST1 write/read check")
            self.put_file(path, marker)

    def put_file(self, file, relative):
        if self.local:
            return
        target = self.target(relative)
        if self.remote:
            self.rclone("copyto", str(file), target)
            if self.rclone("cat", target) != file.read_bytes():
                raise OSError(f"File verification failed for {target}")
        else:
            path = Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            try:
                shutil.copy2(file, pending)
                if sha256(pending) != sha256(file):
                    raise OSError(f"File verification failed for {target}")
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)

    def upload(self, path, relative):
        if self.local:
            return
        target = self.target(relative)
        if self.remote:
            self.rclone("copy", str(path), target)
            self.rclone("check", str(path), target, "--one-way", "--download")
        else:
            for file in path.rglob("*"):
                if file.is_file():
                    self.put_file(file, f"{relative}/{file.relative_to(path)}")

    def get_file(self, file, relative):
        if self.local:
            raise FileNotFoundError(file)
        file.parent.mkdir(parents=True, exist_ok=True)
        target = self.target(relative)
        pending = file.with_suffix(file.suffix + ".download.tmp")
        try:
            if self.remote:
                self.rclone("copyto", target, str(pending))
            else:
                shutil.copy2(target, pending)
            pending.replace(file)
        finally:
            pending.unlink(missing_ok=True)

    def get_optional(self, file, relative):
        try:
            self.get_file(file, relative)
        except FileNotFoundError:
            return False
        except subprocess.CalledProcessError as error:
            if error.returncode in {3, 4}:
                return False
            raise
        return True

    def restore(self, path, relative):
        if self.local:
            if not path.is_dir():
                raise FileNotFoundError(path)
            return
        if self.remote:
            self.rclone("copy", self.target(relative), str(path))
        else:
            shutil.copytree(self.target(relative), path, dirs_exist_ok=True)

    def restore_checkpoint(self, path, relative, artifacts):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="restore-", dir=path.parent) as temp:
            restored = Path(temp) / "checkpoint"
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

    def finish(self, path, relative):
        artifacts = inventory(path, {"manifest.json", "COMPLETED.json", "results.zip", "latest.json"})
        write_json(path / "manifest.json", {"artifacts": artifacts, "destination": self.target(relative)})
        with zipfile.ZipFile(path / "results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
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
        archive_path = path / "results.zip"
        artifacts[archive_path.name] = {"size": archive_path.stat().st_size, "sha256": sha256(archive_path)}
        write_json(path / "manifest.json", {"artifacts": artifacts, "destination": self.target(relative)})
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

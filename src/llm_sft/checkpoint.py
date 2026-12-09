"""ST1 checkpoint and result files backed by the team's YaDiskStore."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from dimabsa.evaluate import write_json
from yadisk_store import YaDiskError


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inventory(path):
    return {file.relative_to(path).as_posix(): {"size": file.stat().st_size, "sha256": sha256(file)}
            for file in sorted(path.rglob("*")) if file.is_file() and not file.name.endswith(".tmp")}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fetch_file(store, file, relative):
    if store is None:
        raise FileNotFoundError(relative)
    try:
        store.download_file(relative, file)
    except YaDiskError as error:
        if error.status == 404:
            raise FileNotFoundError(relative) from error
        raise


def fetch_optional(store, file, relative):
    try:
        fetch_file(store, file, relative)
    except FileNotFoundError:
        return False
    return True


def upload_file(store, file, relative):
    if store is not None and not store.has_same_file(store.stat(relative), file):
        store.upload_file(file, relative)


def upload_bundle(store, path, relative):
    if store is None:
        return
    manifest = store.upload_bundle(path, relative)
    if store.bundle_manifest(relative) != manifest:
        raise OSError(f"Не подтверждён комплект {relative}")


def restore_checkpoint(store, path, relative, artifacts):
    if store is None:
        raise FileNotFoundError(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="restore-", dir=path.parent) as temp:
        restored = Path(temp) / "checkpoint"
        store.download_bundle(relative, restored)
        if inventory(restored) != artifacts:
            raise OSError("Restored checkpoint differs from its manifest")
        if path.exists():
            shutil.rmtree(path)
        restored.rename(path)


def pack_results(path, remote_root):
    archive = path / f"{path.name}_results.zip"
    artifacts = {}
    for name, metadata in inventory(path).items():
        file = Path(name)
        live_log = "logs" in file.parts and file.name.startswith(("pack_", "archive_"))
        if (live_log or "checkpoints" in file.parts or file.name in {
                "COMPLETED.json", "manifest.json", "latest.json", archive.name, "config.colab.json"}):
            continue
        artifacts[name] = metadata
    write_json(path / "manifest.json", {"artifacts": artifacts, "destination": remote_root})
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        for name in sorted(artifacts.keys() | {"manifest.json"}):
            file = Path(name)
            if ("validation_predictions" in file.parts or
                    file.suffix in {".pt", ".pth", ".safetensors", ".bin", ".ckpt"}):
                continue
            if "predictions" in file.parts and (file.suffix != ".jsonl" or
                                                {"individual", "cv", "tuning"} & set(file.parts)):
                continue
            output.write(path / name, f"{path.name}_results/{name}")
    artifacts[archive.name] = {"size": archive.stat().st_size, "sha256": sha256(archive)}
    write_json(path / "manifest.json", {"artifacts": artifacts, "destination": remote_root})
    return archive


def publish_results(store, path, relative):
    archive = path / f"{path.name}_results.zip"
    manifest = load_json(path / "manifest.json")
    upload_file(store, archive, f"{relative}/{archive.name}")
    for name in sorted(manifest["artifacts"].keys() | {"manifest.json"}):
        if name != archive.name:
            upload_file(store, path / name, f"{relative}/{name}")
    status = {"completed": True, "storage": "local-test" if store is None else "verified",
              "manifest_sha256": sha256(path / "manifest.json")}
    with tempfile.TemporaryDirectory() as folder:
        marker = Path(folder) / "COMPLETED.json"
        write_json(marker, status)
        upload_file(store, marker, f"{relative}/COMPLETED.json")
    write_json(path / "COMPLETED.json", status)

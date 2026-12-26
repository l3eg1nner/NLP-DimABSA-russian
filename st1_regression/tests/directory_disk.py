"""Filesystem test double for the YaDiskStore contract. Used only in CPU tests."""
import json
from pathlib import Path
import shutil

from llm_sft.checkpoint import inventory, sha256
from yadisk_store import YaDiskError


class DirectoryDisk:
    root = "nlp-project-DimABSA"

    def __init__(self, path):
        self.path = Path(path)

    def self_check(self, need_bytes):
        self.path.mkdir(exist_ok=True, parents=True)

    def stat(self, rel):
        path = self.path / rel
        return sha256(path) if path.is_file() else None

    def has_same_file(self, metadata, path):
        return metadata is not None and metadata == sha256(path)

    def upload_file(self, path, rel):
        dest = self.path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)

    def download_file(self, rel, path):
        source = self.path / rel
        if not source.is_file():
            raise YaDiskError("missing fixture file", status=404)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, path)

    def upload_bundle(self, path, rel):
        target = self.path / rel
        target.mkdir(parents=True, exist_ok=True)
        manifest = inventory(path)
        for name in manifest:
            self.upload_file(path / name, f"{rel}/{name}")
        (target / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def bundle_manifest(self, rel):
        return json.loads((self.path / rel / "MANIFEST.json").read_text())

    def download_bundle(self, rel, target):
        for name in self.bundle_manifest(rel):
            self.download_file(f"{rel}/{name}", target / name)

    def delete(self, rel):
        shutil.rmtree(self.path / rel)

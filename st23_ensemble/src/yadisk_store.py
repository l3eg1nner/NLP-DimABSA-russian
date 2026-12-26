"""Storage of results on Yandex Disk via the REST API.

A bundle is a folder with files and a manifest. The manifest is uploaded last, so a folder without it
or with missing parts is considered incomplete and is not used.

Large files are split into parts: without a subscription Yandex Disk accepts files up to 1 GB, and partial uploads are not resumed
after a break, only one part is repeated.

The token is kept only in the object and is sent only in the header of requests to cloud-api. Error messages
contain neither the token nor temporary links.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path, PurePosixPath

import requests

API_URL = "https://cloud-api.yandex.net/v1/disk"
MANIFEST = "MANIFEST.json"
PART_BYTES = 512 * 1024 * 1024
BLOCK = 4 * 1024 * 1024
RETRY_STATUSES = {408, 423, 429, 500, 502, 503, 504}


class YaDiskError(RuntimeError):
    """Yandex Disk error without secrets in the text."""

    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class UploadLimitReached(YaDiskError):
    """Yandex Disk no longer accepts files: the upload limit of the account is exhausted. Reading and deleting still work."""


class UploadCancelled(YaDiskError):
    """The upload was cancelled by the caller (see. YaDiskStore.cancel_on)."""


class _Slice:
    """A slice of a file that requests streams with the header Content-Length."""

    def __init__(self, fh, size: int, check=lambda: None):
        self.fh, self.left, self.size, self.check = fh, size, size, check

    def __len__(self) -> int:
        return self.size

    def read(self, n: int = -1) -> bytes:
        self.check()
        n = min(self.left, BLOCK if n is None or n < 0 else n)
        data = self.fh.read(n)
        self.left -= len(data)
        return data


def file_hashes(path, offset: int = 0, size: int | None = None) -> dict:
    """Size, md5 and sha256 of a file or a part of it."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    left = os.path.getsize(path) - offset if size is None else size
    total = left
    with open(path, "rb") as f:
        f.seek(offset)
        while left:
            block = f.read(min(BLOCK, left))
            if not block:
                raise OSError(f"File {path} is shorter than expected")
            md5.update(block)
            sha.update(block)
            left -= len(block)
    return {"size": total, "md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def _check_bundle_name(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or not p.parts or ".." in p.parts or "\\" in name:
        raise YaDiskError(f"Invalid file name in the bundle: {name!r}")
    return p


class YaDiskStore:
    """Access to the folder root on Yandex Disk. All paths in the methods are relative to root."""

    def __init__(self, token: str, root: str, *, api_url: str = API_URL, retries: int = 6,
                 backoff: float = 2.0, timeout: tuple = (20, 600), verify_seconds: float = 180,
                 part_bytes: int = PART_BYTES, log=print):
        if not token or not token.strip():
            raise YaDiskError("Empty Yandex Disk token")
        self._token = token.strip()
        self.root = str(_check_bundle_name(root.strip("/")))
        self.api_url = api_url.rstrip("/")
        self.retries, self.backoff, self.timeout = retries, backoff, timeout
        self.verify_seconds, self.part_bytes, self.log = verify_seconds, part_bytes, log
        self._known_dirs: set[str] = set()
        self._local = threading.local()
        self._put_bytes, self._put_seconds = 0, 0.0  # the last transfer, to estimate the speed

    def __repr__(self) -> str:
        return f"YaDiskStore(root={self.root!r})"

    def __getstate__(self):
        raise TypeError("YaDiskStore is not serializable: it contains the token")

    # ---------- HTTP ----------
    @property
    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.trust_env = False  # do not insert credentials from .netrc
            proxies = requests.utils.getproxies()
            self._local.session.proxies.update(proxies)
        return self._local.session

    def _safe(self, text: str) -> str:
        return text.replace(self._token, "***")

    @contextlib.contextmanager
    def cancel_on(self, event: threading.Event):
        """While the block runs, operations of this thread are interrupted with UploadCancelled if `event` is set."""
        self._local.cancel = event
        try:
            yield
        finally:
            self._local.cancel = None

    def _check_cancel(self) -> None:
        event = getattr(self._local, "cancel", None)
        if event is not None and event.is_set():
            raise UploadCancelled("Yandex Disk operation cancelled")

    def _sleep(self, seconds: float) -> None:
        event = getattr(self._local, "cancel", None)
        if event is None:
            time.sleep(seconds)
        else:
            event.wait(seconds)
            self._check_cancel()

    def _with_retries(self, what: str, fn):
        for attempt in range(1, self.retries + 1):
            self._check_cancel()
            error = None
            try:
                return fn()
            except YaDiskError as e:
                error = e
            except requests.RequestException as e:
                # The text of a requests exception may contain a temporary link: only the type is used.
                error = YaDiskError(f"{what}: network failure ({type(e).__name__})", retryable=True)
            if not error.retryable or attempt == self.retries:
                raise error from None
            delay = min(self.backoff * 2 ** (attempt - 1), 120)
            self.log(f"[yadisk] {error}; retry {attempt}/{self.retries - 1} in {delay:.0f} s")
            self._sleep(delay)

    def _raise_for(self, what: str, r: requests.Response) -> None:
        try:
            body = r.json()
            code, message = str(body.get("error") or ""), str(body.get("message") or "")
        except (ValueError, AttributeError):
            code = message = ""
        # Other 423 errors ("resource is locked by another operation", maintenance) are temporary and are retried.
        if r.status_code == 423 and ("TrafficLimit" in code or "ограничения по загрузке" in message):
            raise UploadLimitReached(
                f"{what}: HTTP 423, the file upload limit of Yandex Disk is exhausted (account traffic over 30 days). It does not recover "
                "within minutes, retries are useless. Downloads work. Options: wait, extend the limit with "
                "a subscription or use the token of another account", status=423)
        detail = message or code
        hints = {401: "the token is wrong or expired", 403: "the token lacks the required rights or Yandex Disk is full",
                 413: "the file exceeds the allowed size", 507: "no space left on Yandex Disk"}
        detail = hints.get(r.status_code) or detail[:300]
        raise YaDiskError(self._safe(f"{what}: HTTP {r.status_code} {detail}".strip()),
                          status=r.status_code, retryable=r.status_code in RETRY_STATUSES)

    def _api(self, method: str, endpoint: str, what: str, ok=(200, 201, 202, 204), **params):
        def call():
            r = self._session.request(method, self.api_url + endpoint, params=params, timeout=self.timeout,
                                      headers={"Authorization": f"OAuth {self._token}"})
            if r.status_code not in ok:
                self._raise_for(what, r)
            return r
        return self._with_retries(what, call)

    def _path(self, rel: str = "") -> str:
        rel = rel.strip("/")
        if rel:
            _check_bundle_name(rel)  # ".." would lead out of the run folder
        return f"disk:/{self.root}/{rel}" if rel else f"disk:/{self.root}"

    # ---------- Folders and metadata ----------
    def info(self) -> dict:
        d = self._api("GET", "", "Token check").json()
        return {"total": d["total_space"], "used": d["used_space"],
                "free": d["total_space"] - d["used_space"], "trash": d.get("trash_size", 0)}

    def makedirs(self, rel: str = "") -> None:
        current = ""
        for part in self._path(rel).removeprefix("disk:/").split("/"):
            current = f"{current}/{part}" if current else part
            if current in self._known_dirs:
                continue
            # 409 means that the folder already exists.
            self._api("PUT", "/resources", f"Creating folder {current}", ok=(201, 409), path=f"disk:/{current}")
            self._known_dirs.add(current)

    def stat(self, rel: str) -> dict | None:
        r = self._api("GET", "/resources", f"Metadata {rel}", ok=(200, 404), path=self._path(rel),
                      fields="name,type,size,md5,sha256", limit=0)
        return None if r.status_code == 404 else r.json()

    def listdir(self, rel: str = "") -> list[dict]:
        items, limit = [], 500
        while True:
            r = self._api("GET", "/resources", f"Listing {rel or '/'}", ok=(200, 404), path=self._path(rel),
                          limit=limit, offset=len(items), sort="name")
            if r.status_code == 404:
                return []
            try:  # an unclear response is an error, not an empty folder
                page = r.json()["_embedded"]
                new, total = page["items"], page.get("total")
            except (ValueError, KeyError, TypeError):
                raise YaDiskError(f"Listing {rel or '/'}: Yandex Disk sent an unclear response") from None
            items += new
            if len(items) >= (len(items) if total is None else total):
                return items
            if not new:
                raise YaDiskError(f"Listing {rel or '/'}: received {len(items)} records of {total}")

    def delete(self, rel: str) -> None:
        """Deletes bypassing the trash: files in the trash also take up space. An error if the folder has not disappeared within verify_seconds."""
        if not rel.strip("/"):
            raise YaDiskError("The root folder is never deleted")
        self._known_dirs.clear()
        r = self._api("DELETE", "/resources", f"Deleting {rel}", ok=(202, 204, 404), path=self._path(rel),
                      permanently="true")
        deadline = time.time() + self.verify_seconds
        while r.status_code == 202 and self.stat(rel) is not None:  # a non-empty folder is deleted asynchronously
            if time.time() >= deadline:
                raise YaDiskError(f"Deleting {rel}: the folder did not disappear within {self.verify_seconds:.0f} s")
            self._sleep(min(2.0, self.backoff))

    # ---------- Files ----------
    def _matches(self, meta: dict | None, want: dict) -> bool | None:
        """True — the file is intact, False: corrupted, None: hashes are not computed yet."""
        if meta is None or meta.get("size") is None:
            return None
        if meta["size"] != want["size"]:
            return False
        known = [k for k in ("md5", "sha256") if meta.get(k)]
        if not known:
            return None
        return all(meta[k].lower() == want[k] for k in known)

    def _upload_part(self, path: Path, rel: str, offset: int, want: dict) -> None:
        def call():
            href = self._api("GET", "/resources/upload", f"Upload link {rel}", path=self._path(rel),
                             overwrite="true").json()["href"]
            with open(path, "rb") as f:
                f.seek(offset)
                # For an empty body with a stream requests does not set Content-Length, so we pass b"".
                data = _Slice(f, want["size"], self._check_cancel) if want["size"] else b""
                started = time.time()
                r = self._session.put(href, data=data, timeout=self.timeout)
                self._put_bytes, self._put_seconds = want["size"], time.time() - started
            if r.status_code not in (201, 202):
                self._raise_for(f"Upload {rel}", r)
            deadline = time.time() + self.verify_seconds
            while True:  # after a 202 response the file appears with a delay
                state = self._matches(self.stat(rel), want)
                if state:
                    return
                if state is False:
                    raise YaDiskError(f"Upload {rel}: size or hash mismatch", retryable=True)
                if time.time() >= deadline:
                    raise YaDiskError(f"Upload {rel}: Yandex Disk did not confirm the file hash", retryable=True)
                self._sleep(min(2.0, self.backoff))
        self._with_retries(f"Upload {rel}", call)

    def upload_file(self, path, rel: str) -> dict:
        """Upload of one small file (log, metrics) with a hash check."""
        path = Path(path)
        self.makedirs(str(PurePosixPath(rel).parent) if "/" in rel else "")
        want = file_hashes(path)
        if want["size"] > self.part_bytes:
            raise YaDiskError(f"{path.name}: upload large files as a bundle (upload_bundle)")
        self._upload_part(path, rel, 0, want)
        return want

    def has_same_file(self, meta: dict | None, path) -> bool:
        """Does the local file match a record from listdir. If there are no hashes yet, the answer is no."""
        return meta is not None and self._matches(meta, file_hashes(path)) is True

    def _download_to(self, rel: str, fh) -> None:
        start = fh.tell()

        def call():
            fh.seek(start)
            fh.truncate()
            href = self._api("GET", "/resources/download", f"Download link {rel}",
                             path=self._path(rel)).json()["href"]
            with self._session.get(href, stream=True, timeout=self.timeout) as r:
                if r.status_code != 200:
                    self._raise_for(f"Download {rel}", r)
                for block in r.iter_content(BLOCK):
                    fh.write(block)
        self._with_retries(f"Download {rel}", call)

    def download_file(self, rel: str, path) -> None:
        """Download one file, check its size and hash against the metadata and only then give it the name path."""
        path, meta = Path(path), self.stat(rel)
        if meta is None:
            raise YaDiskError(f"{rel}: no such file on Yandex Disk", status=404)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.partial")
        with open(tmp, "w+b") as fh:
            self._download_to(rel, fh)
        if self._matches(meta, file_hashes(tmp)) is not True:
            raise YaDiskError(f"{rel}: size or hash mismatch after the download")
        tmp.rename(path)

    def read_json(self, rel: str):
        """JSON file from Yandex Disk, or None if it is missing."""
        import io
        if self.stat(rel) is None:
            return None
        buf = io.BytesIO()
        self._download_to(rel, buf)
        return json.loads(buf.getvalue().decode("utf-8"))

    # ---------- Bundles ----------
    def upload_bundle(self, local_dir, rel: str, meta: dict | None = None) -> dict:
        """Upload a whole folder. Parts already uploaded intact are not sent again."""
        local_dir = Path(local_dir)
        self.makedirs(rel)
        # The old manifest is removed first: a bundle must not look complete while it is being overwritten.
        existing = {i["name"]: i for i in self.listdir(rel)}
        if MANIFEST in existing:
            self.delete(f"{rel}/{MANIFEST}")
        files = []
        for path in sorted(p for p in local_dir.rglob("*") if p.is_file() and p.name != MANIFEST):
            name = path.relative_to(local_dir).as_posix()
            whole, parts = file_hashes(path), []
            for n, offset in enumerate(range(0, max(whole["size"], 1), self.part_bytes)):
                size = min(self.part_bytes, whole["size"] - offset)
                # A name without an extension: for .dat, .zip and similar Yandex Disk is reported to limit the speed.
                part_name = f"{name.replace('/', '__').replace('.', '_')}-p{n:03d}"
                want = whole if size == whole["size"] else file_hashes(path, offset, size)
                if not self._matches(existing.get(part_name), want):
                    self._upload_part(path, f"{rel}/{part_name}", offset, want)
                parts.append({"part": part_name, **want})
            files.append({"name": name, "size": whole["size"], "sha256": whole["sha256"], "parts": parts})
        names = [p["part"] for f in files for p in f["parts"]]
        if len(names) != len(set(names)):
            raise YaDiskError("Names of the bundle parts coincide")
        manifest = {"files": files, "meta": meta or {}}
        tmp = local_dir.parent / f".{local_dir.name}.{MANIFEST}"
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        try:
            self._upload_part(tmp, f"{rel}/{MANIFEST}", 0, file_hashes(tmp))
        finally:
            tmp.unlink()
        return manifest

    def bundle_manifest(self, rel: str) -> dict | None:
        """The manifest, only if the bundle is complete: all parts are present with the right size."""
        existing = {i["name"]: i for i in self.listdir(rel)}
        if MANIFEST not in existing:
            return None
        manifest = self.read_json(f"{rel}/{MANIFEST}")
        if manifest is None:
            return None
        for f in manifest["files"]:
            for p in f["parts"]:
                meta = existing.get(p["part"])
                # A hash may be temporarily missing in the listing. If the size is right, the part is there; the download checks sha256.
                if meta is None or meta.get("size") != p["size"] or self._matches(meta, p) is False:
                    return None
        return manifest

    def download_bundle(self, rel: str, local_dir) -> dict:
        """Download a complete bundle to a temporary folder, check sha256 and only then rename it."""
        manifest = self.bundle_manifest(rel)
        if manifest is None:
            raise YaDiskError(f"Bundle {rel} is missing or incomplete")
        local_dir = Path(local_dir)
        tmp = local_dir.with_name(local_dir.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for f in manifest["files"]:
            target = tmp / _check_bundle_name(f["name"])
            target.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(3):
                with open(target, "wb") as fh:
                    for p in f["parts"]:
                        self._download_to(f"{rel}/{p['part']}", fh)
                if file_hashes(target)["sha256"] == f["sha256"]:
                    break
                self.log(f"[yadisk] {rel}/{f['name']}: hash mismatch after the download")
            else:
                raise YaDiskError(f"{rel}/{f['name']}: the file is corrupted")
        shutil.rmtree(local_dir, ignore_errors=True)
        tmp.rename(local_dir)
        return manifest

    # ---------- Check before a run ----------
    def self_check(self, need_bytes: int, probe_bytes: int = 32 * 1024 * 1024) -> dict:
        """Token, free space, trial upload, download and deletion of a small file."""
        import tempfile
        info = self.info()
        if info["free"] < need_bytes:
            raise YaDiskError(f"Yandex Disk has {info['free'] / 1e9:.1f} GB free, {need_bytes / 1e9:.1f} GB needed "
                              f"({info['trash'] / 1e9:.1f} GB in the trash)")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "probe"
            src.mkdir()
            (src / "probe.safetensors").write_bytes(os.urandom(probe_bytes))
            rel = f"_probe_{int(time.time())}_{os.getpid()}"
            self.makedirs(rel)
            try:
                probe = src / "probe.safetensors"
                self._upload_part(probe, f"{rel}/speed", 0, file_hashes(probe))
                speed = self._put_bytes / 1e6 / max(self._put_seconds, 1e-6)  # without folder creation and waiting for hashes
                (src / "probe.safetensors").write_bytes(os.urandom(min(probe_bytes, 10 ** 6)))
                self.upload_bundle(src, rel)
                self.download_bundle(rel, Path(tmp) / "back")
            finally:
                try:
                    self.delete(rel)
                except YaDiskError as e:
                    self.log(f"WARNING: the trial folder {self.root}/{rel} was not deleted, delete it manually: {e}")
        return {**info, "upload_mb_s": speed}

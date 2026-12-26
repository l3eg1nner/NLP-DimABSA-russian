"""Хранение результатов на Яндекс Диске через REST API.

Комплект (bundle) — папка с файлами и манифестом. Манифест загружается последним, поэтому папка без него
или с недостающими частями считается незаконченной и не используется.

Большие файлы режутся на части: без подписки Диск принимает файлы до 1 ГБ, а догрузки после обрыва
мы не делаем, повторяется только одна часть.

Токен хранится только в объекте и уходит только в заголовке запросов к cloud-api. В тексты ошибок
не попадают ни токен, ни временные ссылки.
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
    """Ошибка Яндекс Диска без секретов в тексте."""

    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class UploadLimitReached(YaDiskError):
    """Диск больше не принимает файлы: исчерпан лимит загрузки аккаунта. Читать и удалять по-прежнему можно."""


class UploadCancelled(YaDiskError):
    """Загрузку отменил вызывающий код (см. YaDiskStore.cancel_on)."""


class _Slice:
    """Кусок файла, который requests отправляет потоком с заголовком Content-Length."""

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
    """Размер, md5 и sha256 файла или его части."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    left = os.path.getsize(path) - offset if size is None else size
    total = left
    with open(path, "rb") as f:
        f.seek(offset)
        while left:
            block = f.read(min(BLOCK, left))
            if not block:
                raise OSError(f"Файл {path} короче ожидаемого")
            md5.update(block)
            sha.update(block)
            left -= len(block)
    return {"size": total, "md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def _check_bundle_name(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or not p.parts or ".." in p.parts or "\\" in name:
        raise YaDiskError(f"Недопустимое имя файла в комплекте: {name!r}")
    return p


class YaDiskStore:
    """Доступ к папке root на Диске. Все пути в методах — относительно root."""

    def __init__(self, token: str, root: str, *, api_url: str = API_URL, retries: int = 6,
                 backoff: float = 2.0, timeout: tuple = (20, 600), verify_seconds: float = 180,
                 part_bytes: int = PART_BYTES, log=print):
        if not token or not token.strip():
            raise YaDiskError("Пустой токен Яндекс Диска")
        self._token = token.strip()
        self.root = str(_check_bundle_name(root.strip("/")))
        self.api_url = api_url.rstrip("/")
        self.retries, self.backoff, self.timeout = retries, backoff, timeout
        self.verify_seconds, self.part_bytes, self.log = verify_seconds, part_bytes, log
        self._known_dirs: set[str] = set()
        self._local = threading.local()
        self._put_bytes, self._put_seconds = 0, 0.0  # последняя передача, для оценки скорости

    def __repr__(self) -> str:
        return f"YaDiskStore(root={self.root!r})"

    def __getstate__(self):
        raise TypeError("YaDiskStore не сериализуется: внутри токен")

    # ---------- HTTP ----------
    @property
    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.trust_env = False  # не подставлять учётные данные из .netrc
            proxies = requests.utils.getproxies()
            self._local.session.proxies.update(proxies)
        return self._local.session

    def _safe(self, text: str) -> str:
        return text.replace(self._token, "***")

    @contextlib.contextmanager
    def cancel_on(self, event: threading.Event):
        """Пока блок выполняется, операции этого потока прерываются исключением UploadCancelled, если взведён event."""
        self._local.cancel = event
        try:
            yield
        finally:
            self._local.cancel = None

    def _check_cancel(self) -> None:
        event = getattr(self._local, "cancel", None)
        if event is not None and event.is_set():
            raise UploadCancelled("Операция с Диском отменена")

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
                # Текст исключения requests может содержать временную ссылку: берём только тип.
                error = YaDiskError(f"{what}: сбой сети ({type(e).__name__})", retryable=True)
            if not error.retryable or attempt == self.retries:
                raise error from None
            delay = min(self.backoff * 2 ** (attempt - 1), 120)
            self.log(f"[yadisk] {error}; повтор {attempt}/{self.retries - 1} через {delay:.0f} с")
            self._sleep(delay)

    def _raise_for(self, what: str, r: requests.Response) -> None:
        try:
            body = r.json()
            code, message = str(body.get("error") or ""), str(body.get("message") or "")
        except (ValueError, AttributeError):
            code = message = ""
        # Остальные 423 («ресурс заблокирован другой операцией», технические работы) временные, их повторяем.
        if r.status_code == 423 and ("TrafficLimit" in code or "ограничения по загрузке" in message):
            raise UploadLimitReached(
                f"{what}: HTTP 423, исчерпан лимит загрузки файлов на Яндекс Диск (трафик аккаунта за 30 дней). За минуты он "
                "не восстановится, повторы бесполезны. Скачивание работает. Что делать: подождать, расширить лимит "
                "подпиской или взять токен другого аккаунта", status=423)
        detail = message or code
        hints = {401: "токен неверный или просрочен", 403: "у токена нет нужных прав или Диск переполнен",
                 413: "файл больше допустимого размера", 507: "на Диске нет места"}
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
            _check_bundle_name(rel)  # «..» вывело бы из папки запуска
        return f"disk:/{self.root}/{rel}" if rel else f"disk:/{self.root}"

    # ---------- Папки и метаданные ----------
    def info(self) -> dict:
        d = self._api("GET", "", "Проверка токена").json()
        return {"total": d["total_space"], "used": d["used_space"],
                "free": d["total_space"] - d["used_space"], "trash": d.get("trash_size", 0)}

    def makedirs(self, rel: str = "") -> None:
        current = ""
        for part in self._path(rel).removeprefix("disk:/").split("/"):
            current = f"{current}/{part}" if current else part
            if current in self._known_dirs:
                continue
            # 409 значит, что папка уже есть.
            self._api("PUT", "/resources", f"Создание папки {current}", ok=(201, 409), path=f"disk:/{current}")
            self._known_dirs.add(current)

    def stat(self, rel: str) -> dict | None:
        r = self._api("GET", "/resources", f"Метаданные {rel}", ok=(200, 404), path=self._path(rel),
                      fields="name,type,size,md5,sha256", limit=0)
        return None if r.status_code == 404 else r.json()

    def listdir(self, rel: str = "") -> list[dict]:
        items, limit = [], 500
        while True:
            r = self._api("GET", "/resources", f"Список {rel or '/'}", ok=(200, 404), path=self._path(rel),
                          limit=limit, offset=len(items), sort="name")
            if r.status_code == 404:
                return []
            try:  # непонятный ответ — это ошибка, а не пустая папка
                page = r.json()["_embedded"]
                new, total = page["items"], page.get("total")
            except (ValueError, KeyError, TypeError):
                raise YaDiskError(f"Список {rel or '/'}: Диск прислал непонятный ответ") from None
            items += new
            if len(items) >= (len(items) if total is None else total):
                return items
            if not new:
                raise YaDiskError(f"Список {rel or '/'}: получено {len(items)} записей из {total}")

    def delete(self, rel: str) -> None:
        """Удаляет мимо корзины: файлы в корзине тоже занимают место. Если папка не исчезла за verify_seconds — ошибка."""
        if not rel.strip("/"):
            raise YaDiskError("Корневую папку не удаляем")
        self._known_dirs.clear()
        r = self._api("DELETE", "/resources", f"Удаление {rel}", ok=(202, 204, 404), path=self._path(rel),
                      permanently="true")
        deadline = time.time() + self.verify_seconds
        while r.status_code == 202 and self.stat(rel) is not None:  # непустая папка удаляется асинхронно
            if time.time() >= deadline:
                raise YaDiskError(f"Удаление {rel}: папка не исчезла за {self.verify_seconds:.0f} с")
            self._sleep(min(2.0, self.backoff))

    # ---------- Файлы ----------
    def _matches(self, meta: dict | None, want: dict) -> bool | None:
        """True — файл цел, False — испорчен, None — хэши ещё не посчитаны."""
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
            href = self._api("GET", "/resources/upload", f"Ссылка для загрузки {rel}", path=self._path(rel),
                             overwrite="true").json()["href"]
            with open(path, "rb") as f:
                f.seek(offset)
                # Для пустого тела requests с потоком не ставит Content-Length, поэтому отдаём b"".
                data = _Slice(f, want["size"], self._check_cancel) if want["size"] else b""
                started = time.time()
                r = self._session.put(href, data=data, timeout=self.timeout)
                self._put_bytes, self._put_seconds = want["size"], time.time() - started
            if r.status_code not in (201, 202):
                self._raise_for(f"Загрузка {rel}", r)
            deadline = time.time() + self.verify_seconds
            while True:  # после ответа 202 файл появляется с задержкой
                state = self._matches(self.stat(rel), want)
                if state:
                    return
                if state is False:
                    raise YaDiskError(f"Загрузка {rel}: размер или хэш не совпал", retryable=True)
                if time.time() >= deadline:
                    raise YaDiskError(f"Загрузка {rel}: Диск не подтвердил хэш файла", retryable=True)
                self._sleep(min(2.0, self.backoff))
        self._with_retries(f"Загрузка {rel}", call)

    def upload_file(self, path, rel: str) -> dict:
        """Загрузка одного небольшого файла (лог, метрики) с проверкой хэша."""
        path = Path(path)
        self.makedirs(str(PurePosixPath(rel).parent) if "/" in rel else "")
        want = file_hashes(path)
        if want["size"] > self.part_bytes:
            raise YaDiskError(f"{path.name}: большой файл загружайте комплектом (upload_bundle)")
        self._upload_part(path, rel, 0, want)
        return want

    def has_same_file(self, meta: dict | None, path) -> bool:
        """Совпадает ли локальный файл с записью из listdir. Если хэшей ещё нет, считаем, что нет."""
        return meta is not None and self._matches(meta, file_hashes(path)) is True

    def _download_to(self, rel: str, fh) -> None:
        start = fh.tell()

        def call():
            fh.seek(start)
            fh.truncate()
            href = self._api("GET", "/resources/download", f"Ссылка на скачивание {rel}",
                             path=self._path(rel)).json()["href"]
            with self._session.get(href, stream=True, timeout=self.timeout) as r:
                if r.status_code != 200:
                    self._raise_for(f"Скачивание {rel}", r)
                for block in r.iter_content(BLOCK):
                    fh.write(block)
        self._with_retries(f"Скачивание {rel}", call)

    def download_file(self, rel: str, path) -> None:
        """Скачать один файл, проверить размер и хэш из метаданных и только потом дать ему имя path."""
        path, meta = Path(path), self.stat(rel)
        if meta is None:
            raise YaDiskError(f"{rel}: файла нет на Диске", status=404)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.partial")
        with open(tmp, "w+b") as fh:
            self._download_to(rel, fh)
        if self._matches(meta, file_hashes(tmp)) is not True:
            raise YaDiskError(f"{rel}: размер или хэш не совпал после скачивания")
        tmp.rename(path)

    def read_json(self, rel: str):
        """JSON-файл с Диска или None, если его нет."""
        import io
        if self.stat(rel) is None:
            return None
        buf = io.BytesIO()
        self._download_to(rel, buf)
        return json.loads(buf.getvalue().decode("utf-8"))

    # ---------- Комплекты ----------
    def upload_bundle(self, local_dir, rel: str, meta: dict | None = None) -> dict:
        """Загрузить папку целиком. Уже загруженные целые части не пересылаются."""
        local_dir = Path(local_dir)
        self.makedirs(rel)
        # Старый манифест убираем первым: во время перезаписи комплект не должен выглядеть полным.
        existing = {i["name"]: i for i in self.listdir(rel)}
        if MANIFEST in existing:
            self.delete(f"{rel}/{MANIFEST}")
        files = []
        for path in sorted(p for p in local_dir.rglob("*") if p.is_file() and p.name != MANIFEST):
            name = path.relative_to(local_dir).as_posix()
            whole, parts = file_hashes(path), []
            for n, offset in enumerate(range(0, max(whole["size"], 1), self.part_bytes)):
                size = min(self.part_bytes, whole["size"] - offset)
                # Имя без расширения: для .dat, .zip и подобных Диск, по сообщениям, режет скорость.
                part_name = f"{name.replace('/', '__').replace('.', '_')}-p{n:03d}"
                want = whole if size == whole["size"] else file_hashes(path, offset, size)
                if not self._matches(existing.get(part_name), want):
                    self._upload_part(path, f"{rel}/{part_name}", offset, want)
                parts.append({"part": part_name, **want})
            files.append({"name": name, "size": whole["size"], "sha256": whole["sha256"], "parts": parts})
        names = [p["part"] for f in files for p in f["parts"]]
        if len(names) != len(set(names)):
            raise YaDiskError("Имена частей комплекта совпали")
        manifest = {"files": files, "meta": meta or {}}
        tmp = local_dir.parent / f".{local_dir.name}.{MANIFEST}"
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        try:
            self._upload_part(tmp, f"{rel}/{MANIFEST}", 0, file_hashes(tmp))
        finally:
            tmp.unlink()
        return manifest

    def bundle_manifest(self, rel: str) -> dict | None:
        """Манифест, только если комплект полный: все части на месте и нужного размера."""
        existing = {i["name"]: i for i in self.listdir(rel)}
        if MANIFEST not in existing:
            return None
        manifest = self.read_json(f"{rel}/{MANIFEST}")
        if manifest is None:
            return None
        for f in manifest["files"]:
            for p in f["parts"]:
                meta = existing.get(p["part"])
                # Хэша в списке может временно не быть. Размер верный — часть на месте, sha256 проверит скачивание.
                if meta is None or meta.get("size") != p["size"] or self._matches(meta, p) is False:
                    return None
        return manifest

    def download_bundle(self, rel: str, local_dir) -> dict:
        """Скачать полный комплект во временную папку, проверить sha256 и только потом переименовать."""
        manifest = self.bundle_manifest(rel)
        if manifest is None:
            raise YaDiskError(f"Комплект {rel} отсутствует или неполный")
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
                self.log(f"[yadisk] {rel}/{f['name']}: хэш не совпал после скачивания")
            else:
                raise YaDiskError(f"{rel}/{f['name']}: файл испорчен")
        shutil.rmtree(local_dir, ignore_errors=True)
        tmp.rename(local_dir)
        return manifest

    # ---------- Проверка перед запуском ----------
    def self_check(self, need_bytes: int, probe_bytes: int = 32 * 1024 * 1024) -> dict:
        """Токен, свободное место, пробная загрузка, скачивание и удаление маленького файла."""
        import tempfile
        info = self.info()
        if info["free"] < need_bytes:
            raise YaDiskError(f"На Диске свободно {info['free'] / 1e9:.1f} ГБ, нужно {need_bytes / 1e9:.1f} ГБ "
                              f"(в корзине {info['trash'] / 1e9:.1f} ГБ)")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "probe"
            src.mkdir()
            (src / "probe.safetensors").write_bytes(os.urandom(probe_bytes))
            rel = f"_probe_{int(time.time())}_{os.getpid()}"
            self.makedirs(rel)
            try:
                probe = src / "probe.safetensors"
                self._upload_part(probe, f"{rel}/speed", 0, file_hashes(probe))
                speed = self._put_bytes / 1e6 / max(self._put_seconds, 1e-6)  # без создания папок и ожидания хэша
                (src / "probe.safetensors").write_bytes(os.urandom(min(probe_bytes, 10 ** 6)))
                self.upload_bundle(src, rel)
                self.download_bundle(rel, Path(tmp) / "back")
            finally:
                try:
                    self.delete(rel)
                except YaDiskError as e:
                    self.log(f"ВНИМАНИЕ: пробная папка {self.root}/{rel} не удалена, удалите её вручную: {e}")
        return {**info, "upload_mb_s": speed}

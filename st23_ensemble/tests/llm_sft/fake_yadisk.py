"""Fake REST API of Yandex Disk on a local HTTP server, with controlled failures."""
import hashlib
import json
import socket
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

TOKEN = "y0_SECRET-token-123"
# Reply of the real Yandex Disk to any upload after the limit is exhausted, and an ordinary temporary lock.
LIMIT_423 = {"error": "DiskUploadTrafficLimitExceeded",
             "message": "Загрузка файлов недоступна, можно только просматривать и скачивать. Вы достигли ограничения по загрузке файлов."}
BUSY_423 = {"error": "DiskResourceLockedError", "message": "Ресурс заблокирован. Возможно, над ним выполняется другая операция."}


class FakeDisk:
    def __init__(self, total=10 ** 10):
        self.files, self.dirs = {}, {""}
        self.faults = []  # functions (method, path, disk) -> name of the failure or None
        self.put_count, self.auth_on_href, self.total = Counter(), [], total
        self.pending_hash = Counter()  # path -> how many more times metadata are returned without hashes
        disk = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def reply(self, code, obj=None, raw=None):
                data = raw if raw is not None else json.dumps(obj or {}).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if code != 204:
                    self.wfile.write(data)

            def handle_any(self):
                url = urlparse(self.path)
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                body = b""
                if self.command == "PUT" and url.path.startswith("/up/"):
                    fault = disk.fault(self.command, unquote(url.path[4:]))
                    if fault == "drop":  # break in the middle of sending
                        self.rfile.read(min(10, int(self.headers["Content-Length"])))
                        self.connection.shutdown(socket.SHUT_RDWR)
                        self.close_connection = True
                        return
                    body = self.rfile.read(int(self.headers["Content-Length"]))
                    disk.auth_on_href.append(self.headers.get("Authorization"))
                    path = unquote(url.path[4:])
                    disk.put_count[path] += 1
                    if fault == "corrupt":
                        body = b"X" + body[1:]
                    if fault == "507":
                        return self.reply(507)
                    disk.files[path] = body
                    return self.reply(202 if disk.pending_hash[path] else 201)
                if url.path.startswith("/down/"):
                    path = unquote(url.path[6:])
                    disk.auth_on_href.append(self.headers.get("Authorization"))
                    if disk.fault("DOWN", path) == "drop":
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(disk.files[path])))
                        self.end_headers()
                        self.wfile.write(disk.files[path][: len(disk.files[path]) // 2])
                        self.wfile.flush()
                        self.connection.shutdown(socket.SHUT_RDWR)
                        self.close_connection = True
                        return
                    return self.reply(200, raw=disk.files[path])
                if self.headers.get("Authorization") != f"OAuth {TOKEN}":
                    # A malicious server returns the token in the error text.
                    return self.reply(401, {"message": f"bad {self.headers.get('Authorization')}"})
                path = q.get("path", "").removeprefix("disk:/").strip("/")
                fault = disk.fault(self.command + " " + url.path, path)
                if fault in ("limit", "busy"):
                    return self.reply(423, LIMIT_423 if fault == "limit" else BUSY_423)
                if fault:
                    return self.reply(int(fault), {"message": f"failure {self.headers.get('Authorization')}"})
                if url.path == "/v1/disk":
                    used = sum(map(len, disk.files.values()))
                    return self.reply(200, {"total_space": disk.total, "used_space": used, "trash_size": 0})
                host = f"http://{self.headers['Host']}"
                if url.path.endswith("/upload"):
                    if path.rpartition("/")[0] not in disk.dirs:
                        return self.reply(409, {"message": "no parent folder"})
                    return self.reply(200, {"href": f"{host}/up/{quote(path)}?sign=HREFSECRET"})
                if url.path.endswith("/download"):
                    if path not in disk.files:
                        return self.reply(404)
                    return self.reply(200, {"href": f"{host}/down/{quote(path)}?sign=HREFSECRET"})
                if self.command == "PUT":
                    if path in disk.dirs:
                        return self.reply(409, {"error": "DiskPathPointsToExistentDirectoryError"})
                    disk.dirs.add(path)
                    return self.reply(201)
                if self.command == "DELETE":
                    if path in disk.files:
                        del disk.files[path]
                        return self.reply(204)
                    if path not in disk.dirs:
                        return self.reply(404)
                    assert q.get("permanently") == "true"
                    disk.files = {k: v for k, v in disk.files.items() if not k.startswith(path + "/")}
                    disk.dirs = {d for d in disk.dirs if d != path and not d.startswith(path + "/")}
                    return self.reply(202)
                if path in disk.files:
                    return self.reply(200, disk.meta(path))
                if path not in disk.dirs:
                    return self.reply(404)
                kids = [disk.meta(f) for f in sorted(disk.files) if f.rpartition("/")[0] == path]
                kids += [{"name": d.rpartition("/")[2], "type": "dir"} for d in sorted(disk.dirs)
                         if d and d != path and d.rpartition("/")[0] == path]
                off, lim = int(q.get("offset", 0)), int(q.get("limit", 20))
                return self.reply(200, {"type": "dir", "_embedded": {"items": kids[off:off + lim], "total": len(kids)}})

            do_GET = do_PUT = do_DELETE = handle_any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/disk"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def meta(self, path):
        data = self.files[path]
        m = {"name": path.rpartition("/")[2], "type": "file", "size": len(data)}
        if self.pending_hash[path] > 0:
            self.pending_hash[path] -= 1
            return m
        return {**m, "md5": hashlib.md5(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest()}

    def fault(self, method, path):
        for f in self.faults:
            if name := f(method, path, self):
                return name
        return None

    def exhaust_limit(self):
        """From now on Yandex Disk gives no upload links. Returns a counter of such requests."""
        asked = Counter()

        def rule(method, path, _):
            if method == "GET /v1/disk/resources/upload":
                asked[path.rpartition("/")[2]] += 1
                return "limit"
        self.faults.append(rule)
        return asked

    def fail_times(self, method, path_part, name, times):
        left = [times]

        def rule(m, p, _):
            if left[0] and m == method and path_part in p:
                left[0] -= 1
                return name
        self.faults.append(rule)

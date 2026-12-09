"""Присмотр за процессами одного этапа. Запускается как отдельный скрипт, только стандартная библиотека.

Ядро ноутбука запускает этот скрипт в новом сеансе (setsid), а он запускает сам этап. vLLM держит видеопамять
в отдельном процессе EngineCore, поэтому завершать нужно всё дерево. Скрипт делает это в двух случаях:
основной процесс этапа закончился или упал; ядро закрыло канал stdin (остановка ячейки) либо умерло само.
"""
from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import threading
import time

PR_SET_CHILD_SUBREAPER = 36


def process_table() -> dict[int, tuple[int, int, str]]:
    """pid -> (pid родителя, сеанс, время запуска). Завершившиеся процессы (зомби) не считаются."""
    table = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as f:
                fields = f.read().rpartition(")")[2].split()
        except OSError:  # процесс успел закончиться
            continue
        if fields[0] not in "ZX":
            table[int(name)] = (int(fields[1]), int(fields[3]), fields[19])
    return table


def stage_processes(leader: int) -> dict[int, str]:
    """Процессы, запущенные этапом: его сеанс и все их потомки. Чужие процессы сюда попасть не могут."""
    if leader == os.getsid(0) and leader != os.getpid():
        raise ValueError("Это сеанс самого вызывающего процесса")
    table = process_table()
    found = {p for p, (_, session, _) in table.items() if session == leader}
    while new := {p for p, (parent, _, _) in table.items() if parent in found} - found:
        found |= new
    return {p: table[p][2] for p in found}


def stop_stage(leader: int, grace: float = 10, keep: int | None = None) -> list[int]:
    """SIGTERM, через grace секунд SIGKILL. Возвращает номера процессов, которые не удалось завершить."""
    seen: dict[int, str] = {}

    def alive() -> list[int]:
        seen.update(stage_processes(leader))
        table = process_table()  # время запуска защищает от повторно выданного номера
        return [p for p, start in seen.items() if p != keep and p in table and table[p][2] == start]

    for sig, seconds in ((signal.SIGTERM, grace), (signal.SIGKILL, 10)):
        for pid in alive():
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.time() + seconds
        while alive() and time.time() < deadline:
            time.sleep(0.1)
    return alive()


def main(cmd: list[str]) -> int:
    me = os.getpid()
    if os.getsid(0) != me:
        raise SystemExit("supervise.py нужно запускать в отдельном сеансе")
    # Осиротевшие процессы этапа переходят к нам, а не к init: так видны и те, что сменили сеанс.
    ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)

    def watch_kernel() -> None:
        while os.read(0, 4096):
            pass
        stop_stage(me, keep=me)

    threading.Thread(target=watch_kernel, daemon=True).start()
    code = child.wait()
    stop_stage(me, keep=me)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

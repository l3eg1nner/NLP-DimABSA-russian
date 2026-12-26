"""Process supervision for one stage. Runs as a separate script, standard library only.

The notebook kernel starts this script in a new session (setsid), and the script starts the stage itself. Child
processes may hold GPU memory, so the whole tree has to be terminated. The script does this in two cases: the main
process of the stage has finished or crashed; the kernel has closed stdin (cell interrupted) or has died.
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
    """pid -> (parent pid, session, start time). Finished processes (zombies) are skipped."""
    table = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as f:
                fields = f.read().rpartition(")")[2].split()
        except OSError:  # the process has already finished
            continue
        if fields[0] not in "ZX":
            table[int(name)] = (int(fields[1]), int(fields[3]), fields[19])
    return table


def stage_processes(leader: int) -> dict[int, str]:
    """Processes started by the stage: its session and all descendants. Unrelated processes cannot appear here."""
    if leader == os.getsid(0) and leader != os.getpid():
        raise ValueError("This is the session of the calling process itself")
    table = process_table()
    found = {p for p, (_, session, _) in table.items() if session == leader}
    while new := {p for p, (parent, _, _) in table.items() if parent in found} - found:
        found |= new
    return {p: table[p][2] for p in found}


def stop_stage(leader: int, grace: float = 10, keep: int | None = None) -> list[int]:
    """SIGTERM, then SIGKILL after grace seconds. Returns the pids that could not be terminated."""
    seen: dict[int, str] = {}

    def alive() -> list[int]:
        seen.update(stage_processes(leader))
        table = process_table()  # the start time guards against a reused pid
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
        raise SystemExit("supervise.py must run in a separate session")
    # Orphaned stage processes are reparented here, not to init, so those that changed session stay visible.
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

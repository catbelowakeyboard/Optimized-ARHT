"""Crash reports: one text file per failure in ``crash-reports/`` (the project folder), for the rare crash.

Written for a run that fails (an exception or a GPU fault), frame compression that fails, the watchdog
restarting a stuck server (with every thread's stack), an uncaught exception in any server thread, and,
by the supervisor, a server process that ends unexpectedly.  For the last, the server keeps Python's
``faulthandler`` writing to ``FAULT_ENV``'s file, so even a native crash (an access violation inside
CUDA or a compiled kernel) leaves its thread stacks; the supervisor puts them in the report and removes
the file.  Only the newest KEEP reports are kept.  Writing a report never raises.
"""
from __future__ import annotations

import datetime as dt
import faulthandler
import os
import platform
import sys
import threading
import traceback
from pathlib import Path

from . import PROJECT

DIR = PROJECT / "crash-reports"
KEEP = 50
FAULT_ENV = "ARHTMODELVIEWER_FAULT_LOG"
_fault_file = None


def write(kind: str, text: str, **info) -> Path | None:
    """Save a report: ``kind`` names it (run-failed, gpu-fault, stuck, ...), ``text`` its body (a traceback,
    stacks), ``info`` short facts (run id, model time, exit code).  Returns its path, or None."""
    try:
        DIR.mkdir(parents=True, exist_ok=True)
        now = dt.datetime.now()
        path = DIR / f"{now:%Y%m%d-%H%M%S}-{os.getpid()}-{kind}.txt"
        head = [f"OARHT crash report: {kind}", f"time: {now.isoformat(timespec='seconds')}",
                f"python: {sys.version.split()[0]}  platform: {platform.platform()}",
                f"backend: {os.environ.get('ARHTMODELVIEWER_BACKEND', 'auto')}"]
        head += [f"{k}: {v}" for k, v in info.items()]
        path.write_text("\n".join(head) + "\n\n" + (text or "").rstrip() + "\n", encoding="utf-8")
        _prune()
        return path
    except Exception:          # noqa: BLE001 - a report must never be what breaks the server
        return None


def _prune() -> None:
    reports = sorted(DIR.glob("*.txt"))
    for old in reports[:-KEEP]:
        try:
            old.unlink()
        except OSError:
            pass


def thread_stacks() -> str:
    """Every thread's current stack (for a stuck server)."""
    names = {t.ident: t.name for t in threading.enumerate()}
    out = []
    for ident, frame in sys._current_frames().items():
        out.append(f"--- thread {names.get(ident, ident)}\n" + "".join(traceback.format_stack(frame)))
    return "\n".join(out)


def install_server_hooks() -> None:
    """In the server process: native-crash stacks to the supervisor's fault file, and a report for an
    uncaught exception in any thread."""
    global _fault_file
    path = os.environ.get(FAULT_ENV)
    if path and _fault_file is None:
        try:
            _fault_file = open(path, "w", encoding="utf-8")
            faulthandler.enable(_fault_file, all_threads=True)
        except OSError:
            _fault_file = None
    previous = threading.excepthook

    def thread_hook(args):
        if args.exc_type is not SystemExit:
            write("thread-error", "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)),
                  thread=getattr(args.thread, "name", "?"))
        previous(args)
    threading.excepthook = thread_hook
    main_previous = sys.excepthook

    def main_hook(exc_type, exc, tb):
        if not issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            write("server-error", "".join(traceback.format_exception(exc_type, exc, tb)))
        main_previous(exc_type, exc, tb)
    sys.excepthook = main_hook


def exit_code_text(code: int) -> str:
    """A process exit code, with the Windows NTSTATUS a native crash leaves (0xC0000005 ...)."""
    u = code & 0xFFFFFFFF
    known = {0xC0000005: "access violation", 0xC00000FD: "stack overflow", 0xC0000409: "stack buffer overrun",
             0xC000001D: "illegal instruction", 0xC0000374: "heap corruption", 0xC0000017: "out of memory"}
    return f"{code} (0x{u:08X} {known[u]})" if u in known else str(code)

"""The server's terminal window: short coloured lines, the run's events with their model time, repeats of a message
kept out for a while (the page's Log tab still has every one), and a live status line at the bottom (the run's
state, model time, speed, frames, GPU memory) redrawn every second.

Without a console (output redirected to a file) or with NO_COLOR set, the lines are plain and there is no status
line."""
from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import threading
import time
import traceback

REPEAT_WINDOW = 60.0          # s: a message like one shown within this long is held back (and counted)
QUIET = ("urllib3", "PIL", "matplotlib", "numba", "asyncio", "websockets", "fsspec", "h5py", "cupy")

_RESET, _DIM, _BOLD = "\x1b[0m", "\x1b[90m", "\x1b[1m"
_LEVEL = {logging.WARNING: "\x1b[93m", logging.ERROR: "\x1b[91m", logging.CRITICAL: "\x1b[91m"}
_KIND = "\x1b[96m"
_STATE = {"running": "\x1b[92m", "paused": "\x1b[93m", "building": "\x1b[94m", "error": "\x1b[91m",
          "stopped": "\x1b[90m"}
_NUM = re.compile(r"[-+]?\d[\d.,:]*")


def _vt(stream) -> bool:
    """Whether stream is a console that takes ANSI colours (switched on in Windows' console if it can)."""
    if os.environ.get("NO_COLOR") or not getattr(stream, "isatty", lambda: False)():
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-12 if stream is sys.stderr else -11)
        mode = ctypes.c_uint32()
        return bool(k.GetConsoleMode(h, ctypes.byref(mode)) and k.SetConsoleMode(h, mode.value | 0x0004))
    except Exception:
        return False


def hms(t: float) -> str:
    t = int(max(t, 0.0))
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"


class ConsoleHandler(logging.Handler):
    def __init__(self, stream=None, color=None):
        super().__init__(logging.INFO)
        self.stream = stream or sys.stderr
        self.color = _vt(self.stream) if color is None else color
        self.out = threading.Lock()
        self.status = ""
        self.seen = {}                        # message shape -> [when shown, how many held back since]

    def _c(self, code: str, text: str) -> str:
        return f"{code}{text}{_RESET}" if self.color and code else text

    def format_line(self, record: logging.LogRecord) -> str | None:
        msg = record.getMessage()
        key = (record.name, record.levelno, _NUM.sub("#", msg))
        now = time.monotonic()
        last = self.seen.get(key)
        if last is not None and now - last[0] < REPEAT_WINDOW and not record.exc_info:
            last[1] += 1
            return None
        held = last[1] if last is not None else 0
        self.seen[key] = [now, 0]
        if len(self.seen) > 2000:
            self.seen = {k: v for k, v in self.seen.items() if now - v[0] < REPEAT_WINDOW}
        stamp = self._c(_DIM, time.strftime("%H:%M:%S", time.localtime(record.created)))
        kind = getattr(record, "kind", None)
        if kind is not None:                                  # one of the run's events (engine.note)
            tag = self._c(_DIM, "+" + hms(getattr(record, "model_t", 0.0))) + " " + self._c(_KIND, f"{kind:<10}")
        else:
            name = record.name.rsplit(".", 1)[-1]
            tag = self._c(_LEVEL.get(record.levelno, _DIM), f"{name:<10}")
        if record.levelno >= logging.WARNING:
            msg = self._c(_LEVEL.get(record.levelno, ""), msg)
        line = f"{stamp}  {tag} {msg}"
        if held:
            line += self._c(_DIM, f"  (+{held} like it)")
        if record.exc_info:
            line += "\n" + "".join(traceback.format_exception(*record.exc_info)).rstrip()
        return line

    def emit(self, record):
        try:
            line = self.format_line(record)
            if line is None:
                return
            with self.out:
                if self.color and self.status:
                    self.stream.write("\r\x1b[2K")
                self.stream.write(line + "\n")
                if self.color and self.status:
                    self.stream.write(self.status)
                self.stream.flush()
        except Exception:
            self.handleError(record)

    def set_status(self, text: str) -> None:
        if not self.color:
            return
        width = shutil.get_terminal_size((100, 20)).columns - 1
        # its visible length without the colour codes, cut to the window's width (a wrapped line cannot be redrawn)
        plain = re.sub(r"\x1b\[[0-9;]*m", "", text)
        if len(plain) > width:
            text = plain[:max(width - 1, 0)] + "…"
        with self.out:
            self.status = text
            self.stream.write("\r\x1b[2K" + text)
            self.stream.flush()


_HANDLER: ConsoleHandler | None = None


def install(status=None) -> ConsoleHandler:
    """The console handler on the root logger (in place of logging.basicConfig), the chatty libraries kept to
    warnings; ``status()``, if given, returns the status line's text, redrawn every second."""
    global _HANDLER
    root = logging.getLogger()
    if _HANDLER is not None:
        return _HANDLER
    h = _HANDLER = ConsoleHandler()
    root.addHandler(h)
    root.setLevel(logging.INFO)
    for name in QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)
    if status is not None and h.color:
        def loop():
            while True:
                try:
                    h.set_status(status(h))
                except Exception:
                    pass
                time.sleep(1.0)
        threading.Thread(target=loop, name="console-status", daemon=True).start()
    return h


def run_status(h: ConsoleHandler, sim, url: str) -> str:
    """The status line: the run's state, model time, how fast it runs, its frames and the GPU memory held."""
    c = h._c
    if sim is None:
        return c(_DIM, "● ") + "no run" + c(_DIM, f"  ·  {url}")
    state = str(getattr(sim, "status", "?"))
    parts = [c(_STATE.get(state, ""), "● " + state)]
    eng = getattr(sim, "engine", None)
    if eng is not None:
        parts.append(c(_BOLD, "model " + hms(eng.t)))
        try:
            parts.append(f"{sim.real_speed():.1f}× real time")
        except Exception:
            pass
        parts.append(f"{len(sim.frames)} frames")
    try:
        from .sim import gpu_held
        parts.append(f"GPU {gpu_held() / 1e9:.1f} GB")
    except Exception:
        pass
    return c(_DIM, "  ·  ").join(parts) + c(_DIM, f"  ·  {url}")

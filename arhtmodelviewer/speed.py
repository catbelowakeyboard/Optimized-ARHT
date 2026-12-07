"""This computer's measured model speed, for the estimates the page shows before a run.

A model step costs a fixed part (thousands of small GPU launches and a few host reads, whatever the grid) and
a part per cell, so the time of one step is ``fixed + per_cell * cells``.  Runs on this computer record the
median wall time of the solver's steps (Engine.step_seconds: no radar or frames) at each domain size; with
sizes far enough apart both parts are fitted, otherwise the measured shape below is scaled to them.  One
record per backend (each GPU, the CPU backend).
"""
from __future__ import annotations

import json
import statistics
import threading

from . import PROJECT

SPEED_FILE = PROJECT / "config" / "speed.json"
MAX_SAMPLES = 40          # per backend, newest kept
WINDOW = 50               # steps at one domain size per sample (their median)
# RTX 5060 Ti, 900 km hurricane domain at 12 / 5 / 3 km (2026-10-31): 52 / 97 / 233 ms a step
PRIOR = (0.045, 45e-9)    # s per step, s per cell
_LOCK = threading.Lock()


def _load() -> dict:
    try:
        data = json.loads(SPEED_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def fit(samples: list) -> tuple[float, float]:
    """(fixed s, s per cell) from [cells, step s] samples: least squares with both parts >= 0 when the sizes
    differ by 2x or more, else PRIOR scaled to them."""
    pts = [(float(c), float(s)) for c, s in samples if c > 0 and s > 0]
    if not pts:
        return PRIOR
    cs = [c for c, _ in pts]
    if max(cs) >= 2.0 * min(cs) and len(pts) >= 2:
        mc, ms = statistics.fmean(cs), statistics.fmean(s for _, s in pts)
        var = sum((c - mc) ** 2 for c in cs)
        b = sum((c - mc) * (s - ms) for c, s in pts) / var
        a = ms - b * mc
        if a >= 0.0 and b > 0.0:
            return a, b
    k = statistics.median(s / (PRIOR[0] + PRIOR[1] * c) for c, s in pts)
    return PRIOR[0] * k, PRIOR[1] * k


def estimate(backend: str) -> dict:
    """What the page needs: the fitted parts and how many samples they come from (0: PRIOR alone)."""
    samples = _load().get(backend) or []
    a, b = fit(samples)
    return {"fixed_s": a, "per_cell_s": b, "samples": len(samples)}


class Recorder:
    """Collects one run's step times on the simulation thread; ``save`` adds its samples to the file."""

    def __init__(self, backend: str):
        self.backend = backend
        self._cells, self._times, self.samples = 0, [], []

    def step(self, cells: int, seconds: float) -> None:
        if cells != self._cells:                 # a new domain size: start over
            self._cells, self._times = cells, []
        if cells <= 0 or seconds <= 0:
            return
        self._times.append(seconds)
        if len(self._times) >= WINDOW:
            self.samples.append([cells, statistics.median(self._times)])
            self._times = []

    def save(self) -> None:
        if not self.samples:
            return
        with _LOCK:
            data = _load()
            data[self.backend] = ((data.get(self.backend) or []) + self.samples)[-MAX_SAMPLES:]
            try:
                SPEED_FILE.parent.mkdir(parents=True, exist_ok=True)
                tmp = SPEED_FILE.with_suffix(".json.part")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                tmp.replace(SPEED_FILE)
            except OSError:
                pass                             # an estimate only: never fail a run over it
        self.samples = []

"""The PC's performance for the viewer's PC tab: CPU (and each core), memory, the GPU, disk and network traffic,
OARHT's own process and the run's speed -- one sample every 2 s, the last 10 minutes kept.

Windows only, and nothing to install: the CPU, disk and network figures are Windows' performance counters (PDH, by
their English names), memory and the process come from kernel32 / psapi, the GPU from nvidia-smi.  The sampler runs
only while someone has the tab open (a request in the last minute), so it costs nothing otherwise.  A figure the PC
cannot give is None."""
from __future__ import annotations

import collections
import ctypes
import os
import platform
import shutil
import subprocess
import threading
import time
from ctypes import wintypes

from . import PROJECT

EVERY = 2.0                     # s between samples
KEEP = 300                      # samples kept: 10 minutes
IDLE_AFTER = 60.0               # s without a request before the sampler stops
WIN = os.name == "nt"


# ---------------------------------------------------------------- Windows performance counters (PDH)
class _Value(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _Item(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _Value)]


PDH_FMT_DOUBLE, PDH_FMT_NOCAP100, PDH_MORE_DATA = 0x200, 0x8000, 0x800007D2


class Counters:
    """A PDH query: rates need two collections, so the first sample of each counter is None."""
    PATHS = {
        "cpu": r"\Processor(_Total)\% Processor Time",
        "cores": r"\Processor(*)\% Processor Time",
        "disk_read": r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
        "disk_write": r"\PhysicalDisk(_Total)\Disk Write Bytes/sec",
        "net_rx": r"\Network Interface(*)\Bytes Received/sec",
        "net_tx": r"\Network Interface(*)\Bytes Sent/sec",
    }

    def __init__(self):
        self.pdh = ctypes.WinDLL("pdh")
        for fn in ("PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhCollectQueryData", "PdhGetFormattedCounterValue",
                   "PdhGetFormattedCounterArrayW"):
            getattr(self.pdh, fn).restype = wintypes.DWORD      # PDH_STATUS: PDH_MORE_DATA is not a negative int
        self.query = wintypes.HANDLE()
        if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query)):
            raise OSError("PdhOpenQuery failed")
        self.handles = {}
        for k, p in self.PATHS.items():
            h = wintypes.HANDLE()
            if not self.pdh.PdhAddEnglishCounterW(self.query, p, None, ctypes.byref(h)):
                self.handles[k] = h
        self.pdh.PdhCollectQueryData(self.query)

    def _one(self, h):
        v = _Value()
        if self.pdh.PdhGetFormattedCounterValue(h, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, None, ctypes.byref(v)):
            return None
        return v.doubleValue

    def _many(self, h) -> dict:
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        r = self.pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, ctypes.byref(size),
                                                  ctypes.byref(count), None)
        if r != PDH_MORE_DATA or not size.value:
            return {}
        buf = (ctypes.c_byte * size.value)()
        if self.pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, ctypes.byref(size),
                                                 ctypes.byref(count), buf):
            return {}
        items = ctypes.cast(buf, ctypes.POINTER(_Item))
        return {items[i].szName: items[i].FmtValue.doubleValue for i in range(count.value)
                if items[i].FmtValue.CStatus in (0, 1)}

    def read(self) -> dict:
        self.pdh.PdhCollectQueryData(self.query)
        out = {}
        for k, h in self.handles.items():
            if k == "cores":
                per = self._many(h)
                # "0", "1", ... (or "0,0", "0,1" with processor groups), not "_Total"
                names = sorted((n for n in per if not n.startswith("_")),
                               key=lambda n: tuple(int(x) for x in n.split(",") if x.isdigit()))
                out[k] = [round(min(100.0, max(0.0, per[n])), 1) for n in names]
            elif k in ("net_rx", "net_tx"):
                per = self._many(h)
                out[k] = round(sum(v for n, v in per.items() if "loopback" not in n.lower() and "isatap" not in n.lower()))
            else:
                v = self._one(h)
                out[k] = None if v is None else (round(min(100.0, max(0.0, v)), 1) if k == "cpu" else round(v))
        return out


# ---------------------------------------------------------------- memory and this process (kernel32 / psapi)
class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class _ProcMem(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


def memory() -> dict:
    m = _MemStatus()
    m.dwLength = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return {}
    return {"mem_used": m.ullTotalPhys - m.ullAvailPhys, "mem_total": m.ullTotalPhys,
            "commit_used": m.ullTotalPageFile - m.ullAvailPageFile, "commit_total": m.ullTotalPageFile}


class Process:
    """OARHT's own process: its CPU (% of the whole PC) and memory."""

    def __init__(self):
        self.k32 = ctypes.WinDLL("kernel32")
        self.psapi = ctypes.WinDLL("psapi")
        self.k32.GetCurrentProcess.restype = wintypes.HANDLE      # the pseudo-handle -1: not a C int
        ft = ctypes.POINTER(wintypes.FILETIME)
        self.k32.GetProcessTimes.argtypes = [wintypes.HANDLE, ft, ft, ft, ft]
        self.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        self.h = self.k32.GetCurrentProcess()
        self.last = None

    def _cpu_seconds(self) -> float:
        c, e, k, u = (wintypes.FILETIME() for _ in range(4))
        self.k32.GetProcessTimes(self.h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u))
        ft = lambda f: (f.dwHighDateTime << 32 | f.dwLowDateTime) / 1e7
        return ft(k) + ft(u)

    def read(self) -> dict:
        now, cpu = time.perf_counter(), self._cpu_seconds()
        pct = None
        if self.last is not None and now > self.last[0]:
            pct = round(100.0 * (cpu - self.last[1]) / (now - self.last[0]) / (os.cpu_count() or 1), 1)
        self.last = (now, cpu)
        pm = _ProcMem()
        pm.cb = ctypes.sizeof(pm)
        ok = self.psapi.GetProcessMemoryInfo(self.h, ctypes.byref(pm), pm.cb)
        return {"proc_cpu": pct, "proc_mem": pm.WorkingSetSize if ok else None}


# ---------------------------------------------------------------- the GPU (nvidia-smi)
GPU_FIELDS = ("name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw",
              "power.limit", "clocks.sm", "clocks.max.sm", "fan.speed", "driver_version")


def gpu() -> dict | None:
    """The first NVIDIA GPU, or None (no NVIDIA driver)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=4,
                           creationflags=0x08000000 if WIN else 0)       # no console window
    except (OSError, subprocess.SubprocessError):
        return None
    line = (r.stdout or "").strip().splitlines()[:1]
    if r.returncode or not line:
        return None
    vals = [v.strip() for v in line[0].split(",")]
    if len(vals) != len(GPU_FIELDS):
        return None

    def num(v):
        try:
            return float(v)
        except ValueError:
            return None                                                   # "[N/A]", "[Not Supported]"

    d = dict(zip(GPU_FIELDS, vals))
    return {"name": d["name"], "driver": d["driver_version"], "util": num(d["utilization.gpu"]),
            "mem_used": num(d["memory.used"]), "mem_total": num(d["memory.total"]),      # MiB
            "temp": num(d["temperature.gpu"]), "power": num(d["power.draw"]), "power_limit": num(d["power.limit"]),
            "clock": num(d["clocks.sm"]), "clock_max": num(d["clocks.max.sm"]), "fan": num(d["fan.speed"])}


def cpu_name() -> str:
    if WIN:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "CPU"


# ---------------------------------------------------------------- the sampler
class Monitor:
    def __init__(self):
        self.lock = threading.Lock()
        self.samples: collections.deque = collections.deque(maxlen=KEEP)
        self.thread = None
        self.asked = 0.0
        self.sim_stats = lambda: None
        self._info = None

    def info(self) -> dict:
        if self._info is None:
            g = gpu()
            try:
                drive = os.path.splitdrive(str(PROJECT))[0] or "/"
            except Exception:
                drive = "/"
            self._info = {"cpu": cpu_name(), "threads": os.cpu_count(), "os": platform.platform(terse=True),
                          "python": platform.python_version(), "gpu": g and g["name"], "driver": g and g["driver"],
                          "drive": drive, "every": EVERY, "keep": KEEP}
        return self._info

    def history(self, since: float = 0.0, sim_stats=None) -> dict:
        """The samples newer than `since` (all with 0); starts the sampler if it was idle."""
        if sim_stats is not None:
            self.sim_stats = sim_stats
        with self.lock:
            self.asked = time.time()
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, name="oarht-sysmon", daemon=True)
                self.thread.start()
            out = [s for s in self.samples if s["t"] > since]
        return {"info": self.info(), "samples": out, "supported": WIN}

    def _run(self):
        counters = proc = None
        if WIN:
            try:
                counters = Counters()
            except OSError:
                counters = None
            try:
                proc = Process()
                proc.read()
            except (OSError, ctypes.ArgumentError, AttributeError):
                proc = None
        while time.time() - self.asked < IDLE_AFTER:
            t0 = time.time()
            s = {"t": round(t0, 2)}
            try:
                if counters:
                    s.update(counters.read())
                if WIN:
                    s.update(memory())
                if proc:
                    s.update(proc.read())
                du = shutil.disk_usage(self.info()["drive"] + os.sep)
                s.update(drive_used=du.used, drive_total=du.total)
                s["gpu"] = gpu()
                s["sim"] = self.sim_stats()
            except Exception as e:                       # one bad sample must not stop the tab
                s["error"] = str(e)
            with self.lock:
                self.samples.append(s)
            time.sleep(max(0.2, EVERY - (time.time() - t0)))
        with self.lock:
            self.thread = None


MONITOR = Monitor()

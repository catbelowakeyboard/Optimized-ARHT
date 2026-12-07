"""Crash reports (arhtmodelviewer/crash.py): a native crash under the supervisor, thread errors, pruning."""
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from arhtmodelviewer import __main__ as entry, crash

ROOT = Path(__file__).resolve().parents[1]


class CrashReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "crash-reports"
        self.p = patch.object(crash, "DIR", self.dir)
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def test_native_crash_under_the_supervisor_leaves_a_report_with_its_stack(self):
        real_popen = subprocess.Popen
        # a real native crash (faulthandler's own segfault), not a Python exception
        child = ("import sys; from pathlib import Path; sys.path.insert(0, %r)\n"
                 "from arhtmodelviewer import crash\n"
                 "crash.DIR = Path(%r)\n"
                 "crash.install_server_hooks()\n"
                 "import faulthandler\n"
                 "def deliberately_crash():\n"
                 "    faulthandler._sigsegv()\n"
                 "deliberately_crash()\n") % (str(ROOT), str(self.dir))

        def popen(cmd, env=None):
            return real_popen([sys.executable, "-c", child], env=env, stderr=subprocess.DEVNULL)
        with patch.object(entry.subprocess, "Popen", popen), patch("builtins.print"):
            with self.assertRaises(SystemExit) as stop:
                entry.supervise(8899, open_browser=False)
        self.assertNotIn(stop.exception.code, (0, entry.RESTART_CODE))
        reports = list(self.dir.glob("*-server-exit.txt"))
        self.assertEqual(len(reports), 1)
        text = reports[0].read_text(encoding="utf-8")
        self.assertIn("exit_code:", text)
        self.assertIn("Fatal Python error", text)
        self.assertIn("deliberately_crash", text)
        self.assertEqual(list(self.dir.glob(".server-*.faulthandler")), [], "the fault file is cleaned up")

    def test_normal_stop_and_gpu_restart_write_no_server_exit_report(self):
        codes = iter([entry.RESTART_CODE, 0])

        class Proc:
            def wait(self):
                return next(codes)
        with patch.object(entry.subprocess, "Popen", lambda cmd, env=None: Proc()), \
                patch.object(entry.time, "sleep"), patch("builtins.print"):
            with self.assertRaises(SystemExit) as stop:
                entry.supervise(8899, open_browser=False)
        self.assertEqual(stop.exception.code, 0)
        self.assertEqual(list(self.dir.glob("*.txt")), [])

    def test_uncaught_thread_exception_is_reported(self):
        saved = (threading.excepthook, sys.excepthook)
        try:
            crash.install_server_hooks()

            def boom():
                raise RuntimeError("radar worker exploded")
            with patch("sys.stderr"):
                t = threading.Thread(target=boom, name="radar-worker")
                t.start(); t.join()
        finally:
            threading.excepthook, sys.excepthook = saved
        text = next(self.dir.glob("*-thread-error.txt")).read_text(encoding="utf-8")
        self.assertIn("radar worker exploded", text)
        self.assertIn("thread: radar-worker", text)

    def test_only_the_newest_reports_are_kept_and_writing_never_raises(self):
        with patch.object(crash, "KEEP", 3):
            for i in range(5):
                (self.dir).mkdir(parents=True, exist_ok=True)
                (self.dir / f"20260101-00000{i}-1-old.txt").write_text("x")
            crash.write("run-failed", "Traceback ...", run_id="r1")
            self.assertEqual(len(list(self.dir.glob("*.txt"))), 3)
        with patch.object(crash, "DIR", Path(self.tmp.name) / "file-in-the-way"):
            (Path(self.tmp.name) / "file-in-the-way").write_text("not a folder")
            self.assertIsNone(crash.write("run-failed", "x"))

    def test_windows_crash_codes_are_named(self):
        self.assertIn("access violation", crash.exit_code_text(-1073741819))
        self.assertIn("0xC0000005", crash.exit_code_text(3221225477))
        self.assertEqual(crash.exit_code_text(1), "1")


if __name__ == "__main__":
    unittest.main()

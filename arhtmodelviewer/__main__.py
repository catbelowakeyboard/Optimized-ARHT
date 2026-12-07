"""python -m arhtmodelviewer serve [port] [--no-browser] [--lan]

--lan lets other computers poll the radars (GR2Analyst), not use the page.

The server runs as a child process under a small supervisor.  A GPU fault
(CUDA "illegal memory access" and the like) poisons the whole process -- every
later GPU call fails the same way -- so the child exits with RESTART_CODE and
the supervisor starts a fresh one on the same port."""
import os
import subprocess
import sys
import threading
import time

RESTART_CODE = 75
UPDATE_CODE = 76          # (sim.UPDATE_CODE) the page asked for the new code: restarted on it


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "serve":
        argv = argv[1:]
    port = 8830
    nums = [a for a in argv if a.isdigit()]
    if nums:
        port = int(nums[0])
    open_browser = "--no-browser" not in argv
    lan = "--lan" in argv
    if "--child" in argv or "--no-supervisor" in argv:
        from .server import serve
        serve(port, open_browser=open_browser and "--child" not in argv, lan=lan)
        return
    supervise(port, open_browser, lan)


def supervise(port: int, open_browser: bool, lan: bool = False) -> None:
    from . import crash
    cmd = [sys.executable, "-m", "oarht", "serve", str(port), "--no-browser", "--child"] + (["--lan"] if lan else [])
    env = dict(os.environ, ARHTMODELVIEWER_SUPERVISED="1", ARHTMODELVIEWER_PARENT=str(os.getpid()))
    crash.DIR.mkdir(parents=True, exist_ok=True)
    for stale in crash.DIR.glob(".server-*.faulthandler"):      # left by a closed console window
        try:
            stale.unlink()
        except OSError:                                         # still open: another copy is running
            pass
    fault_log = crash.DIR / f".server-{os.getpid()}.faulthandler"   # the server's native-crash stacks
    env[crash.FAULT_ENV] = str(fault_log)
    first = True
    while True:
        if first and open_browser:
            import webbrowser
            threading.Timer(2.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}/")).start()
        first = False
        proc = subprocess.Popen(cmd, env=env)
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            fault_log.unlink(missing_ok=True)
            return
        try:
            stacks = fault_log.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            stacks = ""
        fault_log.unlink(missing_ok=True)
        # exit 0 is a normal stop, RESTART_CODE a GPU fault or a stuck run the server reported itself and
        # UPDATE_CODE a restart on new code the page asked for; stacks alone are no crash (Windows logs C++
        # exceptions that were caught)
        if code not in (0, RESTART_CODE, UPDATE_CODE):
            got = crash.write("server-exit", stacks or "(no Python stack: see the console above)",
                              exit_code=crash.exit_code_text(code))
            if got:
                print(f"OARHT's server stopped unexpectedly; crash report: {got}", flush=True)
        if code == UPDATE_CODE:
            print("OARHT was updated; restarting on the new code (your browser page reloads by itself)...",
                  flush=True)
            time.sleep(0.5)
            continue
        if code != RESTART_CODE:
            sys.exit(code)
        print("The GPU engine hit an error; restarting OARHT (your browser page reconnects by itself)...",
              flush=True)
        time.sleep(1.0)


if __name__ == "__main__":
    main()

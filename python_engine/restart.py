"""Restart the AI engine from the dashboard.

The running engine starts a copy of itself, closes open recordings and exits.
The copy waits until the old process is gone, so the cameras and the port are
free before it opens them.
"""

import os
import subprocess
import sys
import threading
import time

import config

WAIT_VARIABLE = "NIGRAAN_WAIT_FOR_PID"
PID_FILE = os.path.join(config.DATA_DIR, "logs", "engine.pid")


def _is_running(pid):
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes

    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102  # still running
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def wait_for_previous(timeout=30.0):
    """Called at start-up: wait for the engine that is being replaced, then record our PID."""
    pid = os.environ.pop(WAIT_VARIABLE, "")
    deadline = time.monotonic() + timeout
    while pid.isdigit() and _is_running(int(pid)) and time.monotonic() < deadline:
        time.sleep(0.2)
    try:
        os.makedirs(os.path.dirname(PID_FILE), exist_ok=True)
        with open(PID_FILE, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
    except OSError:
        pass


def restart(before_exit=None, delay=0.5):
    """Start the replacement now and exit this process after the reply is sent."""
    env = {**os.environ, WAIT_VARIABLE: str(os.getpid())}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.Popen([sys.executable, "-u", os.path.join(root, "main.py")], cwd=root, env=env)

    def leave():
        time.sleep(delay)
        try:
            if before_exit:
                before_exit()
        finally:
            os._exit(0)

    threading.Thread(target=leave, name="engine-restart").start()

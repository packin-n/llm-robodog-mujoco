"""Thread-safe line logging (sim, camera, executor and chat threads all print)."""
import sys
import threading

_lock = threading.Lock()


def log(msg: str):
    with _lock:
        sys.stdout.write(str(msg) + "\n")
        sys.stdout.flush()

"""Training child process; verification runs after training exits."""

import sys
from .trainer import train

if __name__ == "__main__":
    # Ensure training/inference children cannot outlive the API process on Linux.
    import ctypes, os, signal

    parent = int(os.environ.get("BERNIX_PARENT_PID", os.getppid()))
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    if os.getppid() != parent:
        raise SystemExit(1)
    train(
        sys.argv[1], sys.argv[2], max_steps=int(sys.argv[3]) if len(sys.argv) > 3 else 5
    )

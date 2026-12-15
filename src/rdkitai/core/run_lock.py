"""Small per-run lock manifest used to identify abandoned caches."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def _pid_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    if pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) is CTRL_C_EVENT on Windows: it signals the console
        # group instead of probing, so ask the process table directly.
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: exists, not ours
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class RunLock:
    def __init__(self, directory: str | Path, *, max_age_days: int = 7) -> None:
        self.directory = Path(directory)
        self.path = self.directory / "lock.json"
        self.max_age = max(1, int(max_age_days)) * 86400

    def is_stale(self) -> bool:
        if not self.path.exists():
            return True
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(data["pid"])
            started = float(data["started"])
        except (OSError, ValueError, KeyError, TypeError):
            return True
        # Stale when the owner is gone, or when the manifest is older than
        # max_age (its pid may have been recycled by an unrelated process).
        # The previous `A or B and A` relied on precedence and ignored max_age.
        return not _pid_alive(pid) or (time.time() - started) > self.max_age

    def acquire(self) -> bool:
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not self.is_stale():
            return False
        self.path.write_text(
            json.dumps({"pid": os.getpid(), "started": time.time()}),
            encoding="utf-8",
        )
        return True

    def release(self) -> None:
        self.path.unlink(missing_ok=True)


def sweep_orphans(cache_root: str | Path) -> int:
    """Remove stale run directories under an undo cache root."""
    root = Path(cache_root)
    removed = 0
    if not root.exists():
        return 0
    for child in root.iterdir():
        if not child.is_dir():
            continue
        lock = RunLock(child)
        if lock.is_stale():
            import shutil

            shutil.rmtree(child, ignore_errors=True)
            removed += 1
    return removed

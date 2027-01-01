"""Small JSON files that hold what people typed in: journal notes, calendar events, price alerts.

A damaged file is never taken for an empty one, so the next save cannot wipe it,
and `edit` makes read, change and save one step across threads and web workers.
"""

import fcntl
import json
import os
import tempfile
import threading
from contextlib import contextmanager

_lock = threading.RLock()


class Unreadable(RuntimeError):
    """The file exists but does not hold what it should."""


def read(path: str, empty):
    """The saved list or dict, or a copy of `empty` when nothing was saved yet."""
    try:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
    except FileNotFoundError:
        return type(empty)(empty)
    except (OSError, ValueError) as exc:
        problem = str(exc)
    else:
        if isinstance(saved, type(empty)):
            return saved
        problem = f"expected a {type(empty).__name__}"
    raise Unreadable(f"{os.path.basename(path)} is damaged ({problem}). Restore it from a backup, or move it away to start a new one")


@contextmanager
def edit(path: str, empty):
    """`with edit(path, []) as notes: notes.append(...)`. Nothing is saved when the block raises."""
    with _lock, open(path + ".lock", "a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)              # released when the file closes
        value = read(path, empty)
        before = json.dumps(value, default=str)
        yield value
        if json.dumps(value, default=str) == before:
            return
        fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}-", dir=os.path.dirname(os.path.abspath(path)))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(value, f, indent=2, default=str)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

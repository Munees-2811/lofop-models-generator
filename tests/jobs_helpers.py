"""Module-level functions for worker-process tests (a child must import them)."""

import os
import time


def double(value, *, progress):
    progress("working")
    progress({"step": 1})
    return value * 2


def boom(*, progress):
    raise ValueError("bad input")


def slow(*args, progress, **kwargs):
    for index in range(600):
        progress(f"tick {index}")
        time.sleep(0.1)


def fake_download(name, *, progress):
    total = 10 * 1024 ** 2
    for step in range(1, 600):
        progress({"kind": "download", "phase": "download", "file": "zips/train.zip",
                  "index": 1, "files": 2, "received": step * 1024 ** 2 // 10,
                  "total": total, "done_bytes": step * 1024 ** 2 // 10, "all_bytes": total})
        time.sleep(0.05)


def die(*, progress):
    os._exit(3)

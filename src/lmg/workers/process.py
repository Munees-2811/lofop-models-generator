"""Cancellable jobs: a task function run in a child process.

A thread cannot be stopped from outside while LOFOP is busy inside a
download, an evaluation or an export, so these jobs run in a separate
process. Cancel terminates it immediately and frees its memory and GPU;
LOFOP's downloads resume from their partial files next time.

The child is started with ``spawn`` on every platform (the only start method
on Windows, and the one that is safe with CUDA). Frozen builds must call
``multiprocessing.freeze_support()`` first thing; :func:`lmg.app.main` does.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import os
import queue as queue_module
import sys
import traceback
import weakref
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

_CONTEXT = mp.get_context("spawn")


class _QueueLog(logging.Handler):
    def __init__(self, report: Callable[[Any], None]) -> None:
        super().__init__(logging.INFO)
        self.report = report

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):  # logging must never raise
            self.report(record.getMessage())


def _child(channel: Any, fn: Callable, args: tuple, kwargs: dict) -> None:
    """The child process: run ``fn`` and send progress and the outcome back."""
    for name in ("stdout", "stderr"):  # windowed builds start without them
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))  # noqa: SIM115 - lives with the process

    def report(message: Any) -> None:
        channel.put(("progress", message))

    lofop_log = logging.getLogger("lofop")
    lofop_log.addHandler(_QueueLog(report))
    lofop_log.setLevel(logging.INFO)
    try:
        channel.put(("done", fn(*args, progress=report, **kwargs)))
    except BaseException as error:  # noqa: BLE001 - every failure goes to the app
        channel.put(("error", f"{type(error).__name__}: {error}",
                     traceback.format_exc()))


class ProcessJob(QObject):
    """``fn(*args, progress=..., **kwargs)`` in a child process, cancellable.

    Signals arrive on the UI thread: ``progress(object)`` (text or a dict),
    ``finished(result)``, ``failed(message)`` and ``cancelled()``; exactly
    one of the last three ends a job.
    """

    progress = Signal(object)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    _live: weakref.WeakSet[ProcessJob] = weakref.WeakSet()

    def __init__(self, fn: Callable, *args: Any, parent: QObject | None = None,
                 poll_ms: int = 100, **kwargs: Any) -> None:
        super().__init__(parent)
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.process: Any = None
        self.channel: Any = None
        self.state = "idle"  # idle, running, finished, failed, cancelled
        self.details = ""
        self._timer = QTimer(self)
        self._timer.setInterval(poll_ms)
        self._timer.timeout.connect(self._poll)

    @property
    def running(self) -> bool:
        return self.state == "running"

    def start(self) -> ProcessJob:
        self.channel = _CONTEXT.Queue()
        self.process = _CONTEXT.Process(target=_child, name=f"lmg-{self.fn.__name__}",
                                        args=(self.channel, self.fn, self.args, self.kwargs))
        self.state = "running"
        self.process.start()
        ProcessJob._live.add(self)
        self._timer.start()
        return self

    def cancel(self) -> None:
        """Stop the job now. Nothing more is emitted but ``cancelled``."""
        if not self.running:
            return
        self.state = "cancelled"
        self._end()
        self.cancelled.emit()

    def wait(self, ms: int = 60_000) -> bool:
        """Block (processing the job's messages) until it ends; for tests and shutdown."""
        from PySide6.QtCore import QCoreApplication, QDeadlineTimer, QEventLoop

        deadline = QDeadlineTimer(ms)
        while self.running and not deadline.hasExpired():
            self._poll()
            QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
            if self.process is not None:
                self.process.join(0.05)
        return not self.running

    def _poll(self) -> None:
        if not self.running:
            return
        while True:
            try:
                message = self.channel.get_nowait()
            except queue_module.Empty:
                break
            except (EOFError, OSError):
                message = ("error", "the worker's channel closed", "")
            kind = message[0]
            if kind == "progress":
                self.progress.emit(message[1])
                continue
            if kind == "done":
                self.state = "finished"
                self._end(join=True)
                self.finished.emit(message[1])
            else:
                self.state = "failed"
                self.details = message[2] if len(message) > 2 else ""
                self._end(join=True)
                self.failed.emit(message[1])
            return
        if self.process is not None and not self.process.is_alive():
            # One last read: the result may have landed after the check above.
            try:
                message = self.channel.get(timeout=0.5)
            except (queue_module.Empty, EOFError, OSError):
                code = self.process.exitcode
                self.state = "failed"
                self._end()
                self.failed.emit(f"the worker process stopped unexpectedly (exit code {code})")
                return
            self.channel.put(message)  # handled on the next tick, in order

    def _end(self, join: bool = False) -> None:
        self._timer.stop()
        process = self.process
        if process is not None:
            if join:
                process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)
                if process.is_alive():
                    process.kill()
                    process.join(5)
        if self.channel is not None:
            self.channel.close()
            self.channel.cancel_join_thread()
        ProcessJob._live.discard(self)

    @classmethod
    def cancel_all(cls) -> None:
        """Stop every running job (the app is closing)."""
        for job in list(cls._live):
            job.cancel()

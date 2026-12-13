"""Run long work (downloads, validation, export, upload) off the UI thread."""

from __future__ import annotations

import traceback
from collections.abc import Callable

from PySide6.QtCore import QObject, QThread, Signal


class _Worker(QObject):
    progress = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable) -> None:
        super().__init__()
        self.fn = fn

    def run(self) -> None:
        try:
            self.finished.emit(self.fn(self.progress.emit))
        except Exception as error:  # noqa: BLE001 - reported to the page, never fatal
            traceback.print_exc()
            self.failed.emit(f"{type(error).__name__}: {error}")


class Job(QObject):
    """One background job: ``fn(progress)`` runs on a worker thread.

    ``progress(message)`` may be called from ``fn``; every signal arrives on
    the UI thread::

        job = Job(lambda progress: work(progress))
        job.finished.connect(...)
        job.start()
    """

    progress = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.thread = QThread()
        self.worker = _Worker(fn)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.progress)
        self.worker.finished.connect(self._finish_ok)
        self.worker.failed.connect(self._finish_fail)
        self.running = False

    def start(self) -> None:
        self.running = True
        self.thread.start()

    def wait(self, ms: int = 60_000) -> bool:
        return self.thread.wait(ms)

    def _stop(self) -> None:
        self.thread.quit()
        self.thread.wait()
        self.running = False

    def _finish_ok(self, result: object) -> None:
        self._stop()
        self.finished.emit(result)

    def _finish_fail(self, message: str) -> None:
        self._stop()
        self.failed.emit(message)

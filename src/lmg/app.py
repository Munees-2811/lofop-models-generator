"""Entry point: ``lofop-studio`` / ``python -m lmg`` / the installed Windows app."""

from __future__ import annotations

import logging
import multiprocessing
import os
import sys
from pathlib import Path


def _ensure_streams(log_dir: Path) -> Path | None:
    """Give windowed builds (no console) somewhere to write.

    A windowed Python (``pythonw``, a frozen ``.exe``) starts with
    ``sys.stdout``/``sys.stderr`` set to ``None``, and libraries that write
    progress there would crash. Both go to ``studio.log`` instead.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "studio.log"
    stream = open(path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 - app lifetime
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream
    return path


def self_test(report: Path) -> int:
    """Start everything once without showing a window; write a JSON report.

    ``LOFOP-Models-Generator.exe --self-test report.json`` checks an installed or frozen
    build: the GUI builds, the GPU probe runs, and a background worker process
    starts, imports PyTorch and LOFOP, and answers. Exit code 0 means it all
    worked (training itself still needs a CUDA GPU).
    """
    import json
    import time
    import traceback

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    result: dict = {"ok": False}
    try:
        # PyTorch first: a frozen build that cannot import it fails here with the
        # real error, not later with "torch can only be initialized once".
        import torch

        result["torch"] = torch.__version__
        from PySide6.QtWidgets import QApplication

        import lmg
        from lmg import gpu, tasks
        from lmg.state import AppState
        from lmg.ui import theme
        from lmg.ui.window import MainWindow
        from lmg.workers.process import ProcessJob

        app = QApplication.instance() or QApplication([])
        theme.apply(app, "light")
        window = MainWindow(AppState(poll_ms=0))
        result["app"] = lmg.__version__
        result["pages"] = list(window.pages)
        status = gpu.probe()
        result["gpu"] = {"cuda": status.cuda, "badge": status.badge, "reason": status.reason}
        answers: list = []
        job = ProcessJob(tasks.environment)
        job.finished.connect(answers.append)
        job.start()
        deadline = time.monotonic() + 180
        while job.state == "running" and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.05)
        if job.state != "finished":
            job.cancel()
            raise RuntimeError(f"worker process {job.state}: {job.details or 'timed out'}")
        result["worker"] = answers[0] if answers else None
        window.close()
        result["ok"] = True
    except Exception as error:  # noqa: BLE001 - the report says what failed
        result["error"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = sys.argv[1:] if argv is None else list(argv)
    from lmg.state import studio_home

    _ensure_streams(studio_home() / "logs")
    if "--self-test" in args:
        index = args.index("--self-test")
        target = args[index + 1] if index + 1 < len(args) else "lofop-studio-self-test.json"
        return self_test(Path(target).resolve())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from lmg import gpu
    from lmg.state import AppState
    from lmg.ui import theme
    from lmg.ui.window import MainWindow

    app = QApplication.instance() or QApplication([sys.argv[0], *args])
    app.setApplicationName("LOFOP Models Generator")
    app.setOrganizationName("LOFOP")
    icon = theme.ASSETS / "lofop-studio.png"
    if icon.is_file():
        app.setWindowIcon(QIcon(str(icon)))
    theme.apply(app, "light")
    # Native CUDA kernels when nvcc is present; training itself needs CUDA either way.
    gpu.activate_native_cuda()
    window = MainWindow(AppState())
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

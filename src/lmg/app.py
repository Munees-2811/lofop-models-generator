"""Entry point: ``lofop-studio`` / ``python -m lmg``."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    from lmg import gpu
    from lmg.state import AppState
    from lmg.ui import theme
    from lmg.ui.window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    app.setApplicationName("LOFOP Models Generator")
    app.setOrganizationName("LOFOP")
    theme.apply(app, "light")
    # Native CUDA kernels when nvcc is present; training itself needs CUDA either way.
    gpu.activate_native_cuda()
    window = MainWindow(AppState())
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

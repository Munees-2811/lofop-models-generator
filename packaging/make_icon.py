"""Render the app icon (``assets/lofop-studio.png`` and ``packaging/lofop-studio.ico``).

The icon is the logo the window draws in its title bar, rendered large. Run
it again after changing ``logo_pixmap``::

    python packaging/make_icon.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from PIL import Image
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from lmg.ui import theme
    from lmg.ui.window import logo_pixmap

    png = theme.ASSETS / "lofop-studio.png"
    logo_pixmap(128).toImage().save(str(png))  # 256 x 256 (device pixel ratio 2)
    ico = ROOT / "packaging" / "lofop-studio.ico"
    Image.open(png).save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                     (128, 128), (256, 256)])
    print(f"wrote {png} and {ico}")
    del app


if __name__ == "__main__":
    main()

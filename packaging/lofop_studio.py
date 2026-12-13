"""PyInstaller entry point for the LOFOP Models Generator desktop app.

``freeze_support`` must run first: the app's background jobs (downloads,
validation, export) run in spawned worker processes, and a frozen ``.exe``
starts those workers by re-running itself.
"""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from lmg.app import main

    raise SystemExit(main())

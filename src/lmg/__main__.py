"""``python -m lmg`` starts the application."""

import multiprocessing
import sys

if __name__ == "__main__":
    # Worker processes (downloads, evaluation, export) re-import this module;
    # only the real launch may start the window.
    multiprocessing.freeze_support()
    from lmg.app import main

    sys.exit(main())

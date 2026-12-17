import logging
import os
import sys

from .app import main

code = main()
# The window is closed and its experiment with it. Work still running on a background thread (a spectrum read, a
# map's contours, a pool task) must not keep the program alive with no window: on a Mac its Dock icon stayed and did
# nothing when clicked. It gets two seconds, then the program ends.
from PySide6.QtCore import QThreadPool  # noqa: E402

QThreadPool.globalInstance().waitForDone(2000)
from .adapters import archives  # noqa: E402

archives._discard_all()   # an archive unpacked and never read: ``os._exit`` runs no exit handler
logging.shutdown()
sys.stdout.flush()
sys.stderr.flush()
os._exit(code if isinstance(code, int) else 1)

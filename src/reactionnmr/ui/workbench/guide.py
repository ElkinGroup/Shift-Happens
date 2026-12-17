"""The user guide shipped with the app (``reactionnmr/user_guide``, package data, so every way of installing carries it),
opened offline in the computer's own browser: from the start screen's "User guide" link and the Options menu."""
from __future__ import annotations

from importlib import resources
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices


def guide_path(page: str = "index.html") -> Path:
    """The guide's page on this computer: ``index.html`` (the whole guide) or ``quick-start.html``."""
    return Path(str(resources.files("reactionnmr").joinpath("user_guide", page)))


def open_guide(page: str = "index.html") -> bool:
    """Open the guide in the default browser; False when the page is missing or no browser takes it."""
    path = guide_path(page)
    return path.is_file() and QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

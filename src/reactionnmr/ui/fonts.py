"""Two typefaces: the system's interface font for the window, Arial for what is printed or drawn as a figure.

System font on screen, Arial in print. The design system sets Arial for slides, paper figures
and reports; a window on screen is not one of its media, and at 14 px the system's own font reads better. So the
application's font is Segoe UI Variable on Windows 11 (Segoe UI before it) and the system font elsewhere, and the
printed report, the scheme drawing and the axis labels of spectra ask for ``figure_font``.
"""
import os
from pathlib import Path
import sys

from PySide6.QtGui import QFont, QFontDatabase

BODY_PX = 14
INTERFACE = ("Segoe UI Variable Text", "Segoe UI")      # Windows; elsewhere the system's own interface font
SEMIBOLD_FAMILIES = ("Segoe UI Variable Text Semibold", "Segoe UI Semibold")     # the same two at weight 600
FIGURE = ("Arial", "Helvetica Neue", "Helvetica", "Liberation Sans")


def _families():
    """The installed families. Windows' offscreen Qt platform starts with none, so the two typefaces are loaded."""
    families = QFontDatabase.families()
    if not families and sys.platform == "win32":
        folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for name in ("segoeui.ttf", "seguisb.ttf", "segoeuib.ttf", "arial.ttf", "arialbd.ttf", "ariali.ttf"):
            if (folder / name).is_file():
                QFontDatabase.addApplicationFont(str(folder / name))
        families = QFontDatabase.families()
    return families


def interface_family():
    """The family of the window's text."""
    families = _families()
    return next((family for family in INTERFACE if family in families),
                QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).family())


def configure_fonts(app):
    if app is None:
        return
    font = QFont(interface_family())
    font.setPixelSize(BODY_PX)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(font)


def figure_font(pixels=12, bold=False):
    """Arial (or the nearest thing installed) for print and figures: the report, the scheme, axis labels."""
    families = _families()
    font = QFont(next((family for family in FIGURE if family in families), FIGURE[0]))
    font.setPixelSize(pixels)
    font.setBold(bold)
    return font

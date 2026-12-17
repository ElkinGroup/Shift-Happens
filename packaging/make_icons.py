"""Make the program's icon files from the logo (src/reactionnmr/ui/assets/logo): a Windows .ico and a macOS .icns.

Each size is drawn by ``theme.logo_pixmap``, the same drawing as the windows' icon (the bolder peak at the smallest
sizes), and stored as PNG; both formats are written here, so the Mac icon is made the same way on any computer.

Usage: python packaging/make_icons.py [OUTPUT FOLDER]   (default build/icons; needs PySide6 and src on the path)
"""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys

ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
# The .icns element types that hold PNG data, by side in pixels; the @2x types share a side with a plain one.
ICNS_TYPES = ((b"icp4", 16), (b"icp5", 32), (b"icp6", 64), (b"ic07", 128), (b"ic08", 256), (b"ic09", 512),
              (b"ic10", 1024), (b"ic11", 32), (b"ic12", 64), (b"ic13", 256), (b"ic14", 512))


def png(side: int) -> bytes:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from reactionnmr.ui import theme
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not theme.logo_pixmap(side).toImage().save(buffer, "PNG"):
        raise RuntimeError(f"The {side} px icon could not be drawn.")
    return bytes(data)


def ico(images: dict[int, bytes]) -> bytes:
    """A Windows icon of PNG images (accepted since Windows Vista): header, one directory entry per size, the images."""
    sides = sorted(images)
    header = struct.pack("<HHH", 0, 1, len(sides))
    offset, entries, blobs = 6 + 16 * len(sides), b"", b""
    for side in sides:
        blob = images[side]
        entries += struct.pack("<BBBBHHII", side % 256, side % 256, 0, 0, 1, 32, len(blob), offset)
        offset += len(blob)
        blobs += blob
    return header + entries + blobs


def icns(images: dict[int, bytes]) -> bytes:
    body = b"".join(kind + struct.pack(">I", 8 + len(images[side])) + images[side] for kind, side in ICNS_TYPES)
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def main(folder: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    application = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])   # noqa: F841 (drawing needs one)
    images = {side: png(side) for side in sorted({*ICO_SIZES, *(side for _, side in ICNS_TYPES)})}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ShiftHappens.ico").write_bytes(ico({side: images[side] for side in ICO_SIZES}))
    (folder / "ShiftHappens.icns").write_bytes(icns(images))
    print(f"{folder / 'ShiftHappens.ico'} and .icns written")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/icons"))

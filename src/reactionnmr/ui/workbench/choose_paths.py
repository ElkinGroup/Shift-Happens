"""One dialog for files, folders or both at once, wherever data is added (the start screen, a timepoint's menu, the
batch window), so that one button adds files and folders alike.
The system's own dialog picks files or one folder, never both, so this is Qt's own dialog:
files are chosen as usual, and a folder selected with them (or alone) is taken as chosen on Open rather than opened."""
from pathlib import Path

from PySide6.QtWidgets import QFileDialog

from . import experiments_menu

WORDS = "Add files or folders…"     # the one button or menu item, everywhere it is


class PathsDialog(QFileDialog):
    """Qt's file dialog choosing existing files and folders, several at once (its views select several in this mode).
    Double-clicking a folder, or Enter on it, still opens it; Open takes it."""

    def __init__(self, parent, title: str, folder: str, filters: tuple[str, ...] = ()):
        super().__init__(parent, title, folder)
        self.setOption(QFileDialog.Option.DontUseNativeDialog)
        self.setFileMode(QFileDialog.FileMode.ExistingFiles)
        if filters:
            self.setNameFilters(filters)

    def chosen(self) -> list[Path]:
        return [Path(path) for path in self.selectedFiles() if Path(path).exists()]

    def accept(self):
        """Take the selection, folders included (Qt's own Open goes into a selected folder instead)."""
        if self.chosen():
            self.done(QFileDialog.DialogCode.Accepted)


def ask(parent, title: str, filters: tuple[str, ...] = ()) -> list[Path]:
    """Ask for files and folders, starting where the chemist last chose from; ``[]`` when cancelled."""
    store = experiments_menu.settings()
    dialog = PathsDialog(parent, title, str(store.value("last_folder", "") or Path.home()), filters)
    try:
        if dialog.exec() != QFileDialog.DialogCode.Accepted:
            return []
        paths = dialog.chosen()
        store.setValue("last_folder", dialog.directory().absolutePath())
        return paths
    finally:
        dialog.deleteLater()

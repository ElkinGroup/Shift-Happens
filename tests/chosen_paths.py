"""The one dialog for files and folders (``choose_paths.PathsDialog``) answered as a chemist would: shown, the given
files and folders of one folder selected in its list, then Open clicked. Only its modal loop is replaced, so the
dialog's own selection and its Open decide what comes back."""
import time

from PySide6.QtCore import QItemSelectionModel
from PySide6.QtWidgets import QAbstractItemView, QApplication, QDialogButtonBox, QFileSystemModel

from reactionnmr.ui.workbench import choose_paths


def answer_with(monkeypatch, paths, asked=None):
    """Every dialog asked for from now on selects ``paths`` (all in one folder) and clicks Open; ``[]`` cancels.
    The dialogs' titles and starting folders go to ``asked``."""
    def run(dialog):
        if asked is not None:
            asked.append((dialog.windowTitle(), dialog.directory().absolutePath()))
        if not paths:
            return dialog.DialogCode.Rejected
        dialog.setDirectory(str(paths[0].parent))
        dialog.show()
        model = dialog.findChild(QFileSystemModel)
        view = dialog.findChild(QAbstractItemView, "listView")
        deadline = time.monotonic() + 5
        while model.rowCount(view.rootIndex()) < len(paths) and time.monotonic() < deadline:
            QApplication.processEvents()   # the folder is read on a thread of the model's own
        for path in paths:
            view.selectionModel().select(model.index(str(path)), QItemSelectionModel.SelectionFlag.Select
                                         | QItemSelectionModel.SelectionFlag.Rows)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Open).click()
        dialog.hide()
        return dialog.result()

    monkeypatch.setattr(choose_paths.PathsDialog, "exec", run)

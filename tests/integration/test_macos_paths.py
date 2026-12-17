"""The macOS code paths, exercised on any computer by making the code believe it runs on a Mac.

Nobody here has a Mac (GitHub's Mac runners are unavailable), so these stand in for a run there: the font the window
asks for, the lockup's width with a wider font than Segoe UI, the Keychain's name in the consultation's words, where
new experiments go and how sync folders are recognised, and how a prediction worker is started without Windows'
process flags.
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import importlib
from pathlib import Path
import subprocess
import sys

import pytest
from PySide6.QtGui import QFontMetricsF
from PySide6.QtWidgets import QApplication


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_the_window_asks_for_the_systems_own_font_on_a_mac(app, monkeypatch):
    from reactionnmr.ui import fonts
    monkeypatch.setattr(fonts.sys, "platform", "darwin")
    monkeypatch.setattr(fonts.QFontDatabase, "families", staticmethod(lambda *args: ["Helvetica", "Helvetica Neue"]))
    family = fonts.interface_family()
    assert family not in fonts.INTERFACE                              # no Segoe UI on a Mac: the system's font
    assert family == fonts.QFontDatabase.systemFont(fonts.QFontDatabase.SystemFont.GeneralFont).family()


@pytest.mark.parametrize("stretch", [100, 125, 150])
def test_the_lockup_is_as_wide_as_its_words_in_a_wider_font(app, stretch):
    """San Francisco runs wider than Segoe UI: the lockup takes its width from the font, so no word is cut."""
    from reactionnmr.ui import theme
    lockup = theme.Lockup(40.)
    lockup.font_.setStretch(stretch)
    metrics = QFontMetricsF(lockup.font_)
    words = metrics.horizontalAdvance(lockup.first + " ") + metrics.horizontalAdvance(lockup.second)
    assert lockup.sizeHint().width() >= round(lockup.tile * 1.3 + words)


def test_the_consultation_names_the_macos_keychain_on_a_mac(monkeypatch):
    from reactionnmr.ui.workbench import consult_widgets
    try:
        monkeypatch.setattr(sys, "platform", "darwin")
        assert importlib.reload(consult_widgets).KEYCHAIN == "the macOS Keychain"
        monkeypatch.setattr(sys, "platform", "win32")
        assert importlib.reload(consult_widgets).KEYCHAIN == "Windows Credential Manager"
    finally:
        monkeypatch.undo()
        importlib.reload(consult_widgets)


def test_new_experiments_go_to_the_users_own_folder_and_cloud_folders_are_recognised(isolated_settings, monkeypatch, tmp_path):
    from reactionnmr.ui.workbench import experiments_menu
    home = tmp_path / "Users" / "chemist"
    (home / "Documents").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setattr(experiments_menu, "_documents_folder", lambda: home / "Documents" / "Shift Happens")
    experiments_menu.settings().remove("analyses_folder")
    folder = experiments_menu.experiments_folder()
    assert folder == home / "Shift Happens" and experiments_menu.synced_by(folder) == ""   # not Documents, not iCloud
    library = home / "Library"
    for path, client in ((library / "Mobile Documents" / "com~apple~CloudDocs" / "Shift Happens", "iCloud"),
                         (library / "CloudStorage" / "OneDrive-MIT" / "Shift Happens", "OneDrive"),
                         (library / "CloudStorage" / "GoogleDrive-chemist@example.edu" / "My Drive" / "x", "Google Drive"),
                         (library / "CloudStorage" / "Dropbox" / "Shift Happens", "Dropbox"),
                         (home / "Dropbox (MIT)" / "Shift Happens", "Dropbox")):
        assert experiments_menu.synced_by(path) == client, path


def test_a_prediction_worker_starts_without_windows_process_flags_on_a_mac(monkeypatch, tmp_path):
    from reactionnmr import workers
    started = []

    class Process:
        def poll(self):
            return None

    def popen(arguments, **options):
        started.append(options)
        return Process()

    class PosixOs:          # os as the worker module sees it on a Mac; pathlib keeps the real one
        name = "posix"

        def __getattr__(self, attribute):
            return getattr(os, attribute)

    monkeypatch.setattr(workers, "os", PosixOs())
    monkeypatch.setattr(workers.subprocess, "Popen", popen)
    monkeypatch.setattr(workers, "_LIVE", {})
    workers._live("csp5", tmp_path)
    assert started and "creationflags" not in started[0] and started[0]["shell"] is False
    assert started[0]["stdin"] is subprocess.DEVNULL
    workers._LIVE.clear()

# Desktop bundles

Windows: `python packaging/windows/make_kit.py` writes `dist/ShiftHappens-<version>-windows-kit.zip`. The chemist
opens it and double-clicks `Install Shift Happens.exe` (the window, `windows/kit/Setup.cs`), which runs
`kit/install.ps1` with no console: a pinned uv, Python 3.13.1, the hashed packages of
`windows/requirements-windows-x64.txt` (made by `windows/lock_requirements.py`), the app's wheel and the three
predictors into `%LOCALAPPDATA%\Shift Happens\program`, Start-menu and desktop shortcuts and a Settings > Apps entry
that removes it (`-Uninstall`; `-Stage`/`-Switch` for the app's kit updates).
See [install guide](../docs/install.md).

macOS, main route: `python packaging/macos/make_kit.py` writes `dist/ShiftHappens-<version>-macos-kit.zip`. The
chemist unzips it and opens `Install Shift Happens.app`, a bundle with no compiled code whose window
(`macos/window.js`, under osascript) runs `macos/install.sh` hidden; on Apple silicon the script installs a pinned uv, Python 3.13.1 and the hashed packages of `macos/requirements-macos-arm64.txt`, on an Intel
Mac a pinned micromamba with Python and the compiled packages from conda-forge (`macos/environment-macos-x86_64.txt`)
and the rest from `macos/requirements-macos-x86_64.txt` (all made by `macos/lock_requirements.py`), then the app's
wheel and the three predictors into `~/Library/Application Support/Shift Happens/program`, and makes the launcher
`~/Applications/Shift Happens.app` with `Uninstall Shift Happens.app` beside it (`--uninstall`, `--stage`,
`--switch`, `--help`). The kit has installed and run on lab members' Macs, Apple silicon and Intel; the test mode
described at the script's top runs both routes on Linux.

Both kit builders delete a kit in which any file, inside its wheels too, holds a private path or name
(`windows/make_delivery.refuse_private`).

`python packaging/release/make_update.py --notes "..." [--dry-run]` builds the app's wheel and `latest.json`, the file
the app's update check and Update button read.

Third-party licensing details are recorded in [licenses/INVENTORY.md](licenses/INVENTORY.md).

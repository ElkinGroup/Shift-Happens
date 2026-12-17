# Installing, Updating, and Removing Shift Happens

## Standard `.zip` Install

Download the kit for your system from [GitHub Releases](https://github.com/ElkinGroup/Shift-Happens/releases/latest) (~54 MB). Installation requires ~6 GB of temporary free disk space (~2.6 GB kept in your user folder) and no administrator privileges.

### Windows 10 / 11 (64-bit)
1. Double-click `ShiftHappens-windows-kit.zip`, then double-click **Install Shift Happens**.
2. Because the installer is not code-signed, Windows SmartScreen displays *Windows protected your PC*: click **More info** → **Run anyway**.
   *(If Windows 11 Smart App Control blocks unsigned executables without a **Run anyway** button, use the PowerShell one-liner below.)*
3. Wait for the installer window to finish fetching Python, packages, and local shift-prediction models (interrupted downloads resume automatically).
4. Launch Shift Happens from the desktop icon or Start menu.

### macOS (Apple silicon 14+ or Intel 13.3+)
1. Unzip `ShiftHappens-macos-kit.zip` in Downloads and open the folder.
2. Open **Install Shift Happens**. Because it is unsigned:
   - **macOS 15+:** double-click → click **Done** (do **not** click *Move to Trash*) → open **System Settings → Privacy & Security → Security** → click **Open Anyway**.
   - **macOS 13–14:** Control-click → **Open** → **Open**.
3. Launch Shift Happens via Spotlight (`Cmd+Space` → `Shift Happens`).

## Optional Terminal One-Liners

These scripts verify the release SHA-256 checksum, unpack the kit, and skip OS quarantine prompts:

```powershell
# Windows (PowerShell)
irm https://github.com/ElkinGroup/Shift-Happens/releases/latest/download/install-windows.ps1 | iex
```

```bash
# macOS (Terminal)
curl -fsSL https://github.com/ElkinGroup/Shift-Happens/releases/latest/download/install-macos.sh | bash
```

## Updating & Uninstalling

- **Updating:** Shift Happens checks GitHub Releases automatically once per day and displays an **Update now** banner when a new release is available. Experiments, compound libraries, and settings are preserved.
- **Uninstalling (Windows):** **Settings → Apps → Installed apps → Shift Happens → Uninstall**.
- **Uninstalling (macOS):** Open **Uninstall Shift Happens** in `~/Applications`.

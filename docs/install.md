# Installing, Updating, and Removing Shift Happens

Installation requires ~6 GB of temporary free disk space (~2.6 GB kept in your user folder) and no administrator privileges. The installer fetches Python, packages, and local shift-prediction models (~1.3 GB); interrupted downloads resume automatically.

## macOS (Apple silicon 14+ or Intel 13.3+)

**Install from Terminal.** This is the way to install on a Mac.

1. Open Terminal: press `Cmd+Space`, type `Terminal`, press Return.
2. Paste this line and press Return:

   ```bash
   curl -fsSL https://github.com/ElkinGroup/Shift-Happens/releases/latest/download/install-macos.sh | bash
   ```

3. Leave the Terminal window open until it says Shift Happens is installed. The app then opens by itself.
4. Later, launch Shift Happens via Spotlight (`Cmd+Space` → `Shift Happens`); it is in `~/Applications`.

The line downloads the Mac kit from the latest release, verifies its SHA-256 checksum, and runs the installer.

<details>
<summary>Alternative: the <code>.zip</code> kit on a Mac</summary>

1. Download `ShiftHappens-macos-kit.zip` from [GitHub Releases](https://github.com/ElkinGroup/Shift-Happens/releases/latest) and unzip it in Downloads.
2. Open **Install Shift Happens**. Because it is unsigned:
   - **macOS 15+:** double-click → click **Done** (do **not** click *Move to Trash*) → open **System Settings → Privacy & Security → Security** → click **Open Anyway**.
   - **macOS 13–14:** Control-click → **Open** → **Open**.

</details>

## Windows 10 / 11 (64-bit)

1. Download `ShiftHappens-windows-kit.zip` (~54 MB) from [GitHub Releases](https://github.com/ElkinGroup/Shift-Happens/releases/latest).
2. Double-click the zip, then double-click **Install Shift Happens**.
3. Because the installer is not code-signed, Windows SmartScreen displays *Windows protected your PC*: click **More info** → **Run anyway**.
   *(If Windows 11 Smart App Control blocks unsigned executables without a **Run anyway** button, use the PowerShell line below.)*
4. Wait for the installer window to finish.
5. Launch Shift Happens from the desktop icon or Start menu.

Or from PowerShell, which verifies the release SHA-256 checksum and shows no SmartScreen prompt:

```powershell
irm https://github.com/ElkinGroup/Shift-Happens/releases/latest/download/install-windows.ps1 | iex
```

## Updating & Uninstalling

- **Updating:** Shift Happens checks GitHub Releases automatically once per day and displays an **Update now** banner when a new release is available. Experiments, compound libraries, and settings are preserved.
- **Uninstalling (Windows):** **Settings → Apps → Installed apps → Shift Happens → Uninstall**.
- **Uninstalling (macOS):** Open **Uninstall Shift Happens** in `~/Applications`.

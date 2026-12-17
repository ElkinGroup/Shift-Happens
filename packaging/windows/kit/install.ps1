# Install Shift Happens on 64-bit Windows 10 or 11, for this user only and without administrator rights.
#
# People never run this file themselves: "Install Shift Happens.exe" beside the kit folder runs it with no console and
# shows its progress in a window (Setup.cs), and the app runs it for a kit update.
# From PowerShell:
#   powershell -NoProfile -ExecutionPolicy Bypass -File install.ps1                install; again repairs or updates
#   powershell -NoProfile -ExecutionPolicy Bypass -File install.ps1 -Uninstall     remove the program and its shortcuts
#   ... -Stage / -Switch -WaitPid <pid> [-Relaunch]                                the app's two-call kit update
#   ... -Progress <file>      append progress lines (JSON) to <file>; <file>.cancel asks it to stop
#   ... -NoDesktopShortcut, -NoLaunch
#
# Everything goes into %LOCALAPPDATA%\Shift Happens\program: uv, Python, the environment with the app and its pinned
# packages, the prediction models, a copy of the installer (setup\) for Settings > Apps to remove it, and
# installed.json (this kit's kit.json, written last, only when every step succeeded). uv's download cache alone goes
# into %LOCALAPPDATA%\SHc, a short path (see $Cache). The app keeps its own records one level up, in %LOCALAPPDATA%\Shift
# Happens. The Start-menu and desktop shortcuts start the environment's pythonw.exe on launch.pyw in the program
# folder. Every step is logged to install.log there. Exit codes: 0 done, 1 failed, 2 refused before starting, 3
# cancelled, 4 another install is running, 5 a switch failed and the old version was put back.
#
# Download rules: every file checked against its SHA-256, partial files
# resumed by byte range, retries with waits growing to 30 s, the next source when one fails, a whole step tried
# three times before it fails.
#
# Test hook: SHIFT_HAPPENS_INSTALL_TEST=1 lets SHIFT_HAPPENS_UV_URL with SHIFT_HAPPENS_UV_SHA256 (a uv zip and its
# SHA-256; file:// addresses allowed), SHIFT_HAPPENS_REQUIREMENTS (a hashed requirements file), SHIFT_HAPPENS_PYTHON (a
# Python version), SHIFT_HAPPENS_DESKTOP (the desktop folder), SHIFT_HAPPENS_NEEDED_GB, SHIFT_HAPPENS_UNINSTALL_KEY (the
# name of the Settings > Apps entry) and SHIFT_HAPPENS_RETRY_SECONDS (the first wait between tries) replace the real
# values. Nothing else differs between test and real runs.
#
# Written for Windows PowerShell 5.1, which every Windows 10 and 11 has; ASCII only, because 5.1 reads a file without
# a byte-order mark in the system's code page.
param(
    [switch]$Uninstall,
    [switch]$Stage,
    [switch]$Switch,
    [int]$WaitPid = 0,
    [switch]$Relaunch,
    [string]$Progress = '',
    [switch]$NoDesktopShortcut,
    [switch]$NoLaunch,
    [switch]$Help
)
Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# uv rather than a bare Python download: one pinned, checksummed program fetches a Python it checks against the
# checksums built into that uv release, and installs the hashed package pins, with no other tool needed. Its sources,
# in order: the GitHub release, then the same uv.exe inside its wheel on PyPI.
$UvVersion = '0.13.7'
$UvSources = @(
    @{ Url = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
       Sha256 = '0cdc5b38fe5a8168ed6a25814f5ba43c21d313dd3187314fccb37b7cec46e021'; Member = 'uv.exe' },
    @{ Url = 'https://files.pythonhosted.org/packages/8e/4f/041b59d2a38807a3e31ef41064cf3e45d2752fe0409d89040d52778049ae/uv-0.13.7-py3-none-win_amd64.whl'
       Sha256 = '2835e2ab397d0db86323b9975dce75ecd76aa9cfa0d6a2aea84734aae7f8c9b3'; Member = 'uv-0.13.7.data/scripts/uv.exe' })
$PythonVersion = '3.13.1'
$NeededGB = 6
$UninstallName = 'ShiftHappens'
$RetrySeconds = 10
# What each step downloads on a fresh install, in bytes, measured 2026-11-30: the bar's scale.
$Sizes = @{ uv = 17e6; python = 30e6; packages = 519e6; csp5 = 289e6; nmrnet = 381e6; nmrnetZenodo = 920e6; shiftdb = 90e6 }

$Kit = $PSScriptRoot
$Requirements = Join-Path $Kit 'requirements-windows-x64.txt'
$Desktop = [Environment]::GetFolderPath('DesktopDirectory')
$Test = $env:SHIFT_HAPPENS_INSTALL_TEST -eq '1'
if ($Test) {
    if ($env:SHIFT_HAPPENS_UV_URL) { $UvSources = @(@{ Url = $env:SHIFT_HAPPENS_UV_URL; Sha256 = $env:SHIFT_HAPPENS_UV_SHA256; Member = 'uv.exe' }) }
    if ($env:SHIFT_HAPPENS_REQUIREMENTS) { $Requirements = $env:SHIFT_HAPPENS_REQUIREMENTS }
    if ($env:SHIFT_HAPPENS_PYTHON) { $PythonVersion = $env:SHIFT_HAPPENS_PYTHON }
    if ($env:SHIFT_HAPPENS_DESKTOP) { $Desktop = $env:SHIFT_HAPPENS_DESKTOP }
    if ($env:SHIFT_HAPPENS_NEEDED_GB) { $NeededGB = [int]$env:SHIFT_HAPPENS_NEEDED_GB }
    if ($env:SHIFT_HAPPENS_UNINSTALL_KEY) { $UninstallName = $env:SHIFT_HAPPENS_UNINSTALL_KEY }
    if ($env:SHIFT_HAPPENS_RETRY_SECONDS) { $RetrySeconds = [double]$env:SHIFT_HAPPENS_RETRY_SECONDS }
}

$Data = Join-Path $env:LOCALAPPDATA 'Shift Happens'
$Live = Join-Path $Data 'program'
$Next = Join-Path $Data 'program.next'
$Old = Join-Path $Data 'program.old'
# The program folder this run builds: the live one, or beside it while the app stays open (-Stage).
$Root = if ($Stage) { $Next } else { $Live }
# uv's download cache, kept so that a repair or update reuses it. It sits at a short path of its own because uv
# unpacks every wheel there one level deeper than in the environment, and the longest file (in PySide6) would come
# within 4 characters of Windows' 260 for a 20-character user name. Here it is 28 characters below. Uninstall removes it.
$Cache = Join-Path $env:LOCALAPPDATA 'SHc'
$Log = if ($Uninstall) { Join-Path ([IO.Path]::GetTempPath()) 'ShiftHappens-uninstall.log' } else { Join-Path $(if ($Switch) { $Live } else { $Root }) 'install.log' }
$StartMenu = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\Shift Happens.lnk'
$DesktopLink = Join-Path $Desktop 'Shift Happens.lnk'
$UninstallKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\$UninstallName"
$Exe = 'Install Shift Happens.exe'
$Utf8 = New-Object System.Text.UTF8Encoding $false
$Logging = $false
$Clock = [Diagnostics.Stopwatch]::StartNew()
$Running = New-Object System.Collections.ArrayList
$LockHandle = $null
$Fresh = $false
$CacheWasThere = Test-Path -LiteralPath $Cache
$StepTotal = 0
$StepReceived = 0
$LastSent = 0

function Write-Log([string]$Text) {
    if ($Logging) { try { [IO.File]::AppendAllText($Log, ((Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + "  $Text`r`n"), $Utf8) } catch { } }
}
function Say([string]$Text) { Write-Host $Text; Write-Log $Text }
# One progress line for the window or the app; a file another program reads, so a busy moment is tried again.
function Send([hashtable]$Item) {
    if (-not $Progress) { return }
    $line = (ConvertTo-Json -InputObject $Item -Compress -Depth 4) + "`n"
    for ($try = 0; $try -lt 5; $try++) {
        try { [IO.File]::AppendAllText($Progress, $line, $Utf8); return } catch { Start-Sleep -Milliseconds 100 }
    }
}
function Set-Status([string]$Text) { Send @{ event = 'status'; text = $Text } }

# Every child program this run started; stopped when it ends, however it ends.
function Stop-Children {
    foreach ($process in @($Running)) {
        try { if (-not $process.HasExited) { & "$env:SystemRoot\System32\taskkill.exe" /PID $process.Id /T /F 2>&1 | Out-Null } } catch { }
    }
    $Running.Clear()
}
function Exit-Install([int]$Code) {
    Stop-Children
    if ($LockHandle) { $LockHandle.Dispose() }
    exit $Code
}
# Before anything is changed: the sentence alone, exit 2.
function Get-Sentence([string]$Why) { return $Why.Substring(0, 1).ToUpper() + $Why.Substring(1) }
function Refuse([string]$Why) {
    Send @{ event = 'error'; message = (Get-Sentence $Why); log = '' }
    [Console]::Error.WriteLine("Shift Happens was not installed: $Why")
    Exit-Install 2
}
function Fail([string]$Why, [int]$Code = 1) {
    Write-Log "FAILED: $Why"
    Send @{ event = 'error'; message = (Get-Sentence $Why); log = $Log }
    [Console]::Error.WriteLine("Shift Happens could not be installed: $Why The details are in $Log")
    Exit-Install $Code
}

# Cancel: the window or the app makes <progress file>.cancel. Checked at least twice a second while anything runs.
function Test-Cancel {
    if (-not $Progress -or -not (Test-Path -LiteralPath "$Progress.cancel")) { return }
    Say 'Cancelled.'
    Stop-Children
    if ($Fresh -and -not $Stage -and -not $Switch -and -not $Uninstall) {
        # A first install that was stopped leaves nothing behind.
        Set-Location -LiteralPath $env:USERPROFILE
        Remove-Shortcuts
        Remove-Item -LiteralPath $UninstallKey -Recurse -Force -ErrorAction SilentlyContinue
        Remove-Folder $Live | Out-Null
        if (-not $CacheWasThere) { Remove-Folder $Cache | Out-Null }
    }
    Send @{ event = 'cancelled' }
    if ($LockHandle) { $LockHandle.Dispose() }
    exit 3
}
function Wait-Seconds([double]$Seconds) {
    $until = $Clock.Elapsed.TotalSeconds + $Seconds
    while ($Clock.Elapsed.TotalSeconds -lt $until) { Test-Cancel; Start-Sleep -Milliseconds 250 }
}

# All bytes this computer has received, over its connected adapters but loopback and Hyper-V's virtual ones (which
# would count the same traffic twice): what every download of a step adds up to, whichever program makes it.
function Get-Received {
    $total = [long]0
    try {
        foreach ($adapter in [Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
            if ($adapter.OperationalStatus -ne 'Up' -or $adapter.NetworkInterfaceType -eq 'Loopback' -or $adapter.Description -like '*Hyper-V*') { continue }
            $total += $adapter.GetIPStatistics().BytesReceived
        }
    } catch { }
    return $total
}
function Start-Step([int]$Index, [string]$Title, [double]$Total) {
    $script:StepTotal = $Total
    $script:StepReceived = Get-Received
    Send @{ event = 'step'; index = $Index; count = 4; title = $Title; total = [long]$Total }
    Say "$Title..."
}
function Send-Progress {
    if ($Clock.Elapsed.TotalSeconds - $script:LastSent -lt 0.5) { return }
    $script:LastSent = $Clock.Elapsed.TotalSeconds
    if ($StepTotal -gt 0) {
        $done = [math]::Max(0, [math]::Min((Get-Received) - $StepReceived, 0.98 * $StepTotal))
        Send @{ event = 'progress'; done = [long]$done }
    }
}

# Antivirus programs hold new files open for a moment, so removing and renaming are tried again before giving up.
function Remove-Folder([string]$Folder) {
    for ($try = 0; $try -lt 6; $try++) {
        if (-not (Test-Path -LiteralPath $Folder)) { return $true }
        try { Remove-Item -LiteralPath $Folder -Recurse -Force -ErrorAction Stop } catch { Start-Sleep -Milliseconds (250 * [math]::Pow(2, $try)) }
    }
    return -not (Test-Path -LiteralPath $Folder)
}
function Rename-Folder([string]$From, [string]$To) {
    for ($try = 0; $try -lt 6; $try++) {
        try { [IO.Directory]::Move($From, $To); return $true } catch { Start-Sleep -Milliseconds (250 * [math]::Pow(2, $try)) }
    }
    return $false
}
# uv's minor-version links in python\ are junctions with absolute targets: after $Folder was renamed from $Was, each
# one that pointed inside $Was is made again to point to the same place inside $Folder.
function Repair-Links([string]$Folder, [string]$Was) {
    foreach ($link in @(Get-ChildItem -LiteralPath (Join-Path $Folder 'python') -Force -ErrorAction SilentlyContinue | Where-Object { $_.LinkType -eq 'Junction' })) {
        $target = [string]@($link.Target)[0]
        if (-not $target.StartsWith($Was.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { continue }
        try {
            [IO.Directory]::Delete($link.FullName)      # the junction alone, never what it points to
            New-Item -ItemType Junction -Path $link.FullName -Target ($Folder.TrimEnd('\') + $target.Substring($Was.TrimEnd('\').Length)) | Out-Null
        } catch { Write-Log "The link $($link.FullName) could not be made again: $($_.Exception.Message)" }
    }
}

# Start-Process joins its arguments with spaces, so each one with a space or quote is quoted.
function Join-Arguments([string[]]$Arguments) {
    return ($Arguments | ForEach-Object { if ("$_" -match '[\s"]' -or "$_" -eq '') { '"' + ("$_" -replace '"', '\"') + '"' } else { "$_" } }) -join ' '
}
# A program in the background, its output to <name>.out/.err in the program folder; it joins $Running.
function Start-Program([string]$Name, [string]$Program, [string[]]$Arguments) {
    $out, $err = (Join-Path $Root "$Name.out"), (Join-Path $Root "$Name.err")
    $process = Start-Process -FilePath $Program -ArgumentList (Join-Arguments $Arguments) -NoNewWindow -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    $null = $process.Handle   # kept, so that the exit code can still be read once it has ended
    [void]$Running.Add($process)
    return $process
}
# Its output into the log; whether it succeeded.
function Complete-Program([string]$Name, $Process) {
    $Process.WaitForExit()
    $Running.Remove($Process)
    foreach ($stream in @('out', 'err')) {
        $file = Join-Path $Root "$Name.$stream"
        if (Test-Path -LiteralPath $file) {
            $text = [IO.File]::ReadAllText($file)
            if ($text.Trim()) { [IO.File]::AppendAllText($Log, "--- $Name ($stream)`r`n$text`r`n", $Utf8) }
            Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue
        }
    }
    return ($Process.ExitCode -eq 0)
}
# The last line a program wrote, for the window's line on what is happening.
function Get-LastLine([string]$File) {
    try {
        $stream = New-Object IO.FileStream($File, 'Open', 'Read', 'ReadWrite, Delete')
        try {
            $stream.Seek([math]::Max(0, $stream.Length - 600), 'Begin') | Out-Null
            $buffer = New-Object byte[] 600
            $count = $stream.Read($buffer, 0, 600)
        } finally { $stream.Dispose() }
        $lines = @($Utf8.GetString($buffer, 0, $count) -split "`r?`n" | Where-Object { $_.Trim() })
        if ($lines.Count) { return $lines[-1].Trim() }
    } catch { }
    return ''
}
# Wait for programs while sending progress, checking for Cancel and naming what the busiest one says.
function Wait-Programs($Processes, [hashtable]$Watched = @{}) {
    $named = 0
    while (@($Processes | Where-Object { -not $_.HasExited }).Count) {
        Test-Cancel
        Send-Progress
        if ($Watched.Count -and $Clock.Elapsed.TotalSeconds - $named -ge 2) {
            $named = $Clock.Elapsed.TotalSeconds
            $latest = $Watched.Keys | Where-Object { Test-Path -LiteralPath $Watched[$_] } |
                Sort-Object { (Get-Item -LiteralPath $Watched[$_]).LastWriteTimeUtc } | Select-Object -Last 1
            if ($latest) { $line = Get-LastLine $Watched[$latest]; if ($line) { Set-Status "${latest}: $line" } }
        }
        Start-Sleep -Milliseconds 250
    }
}
# A quick program's standard output as lines. What it writes to stderr (a warning) is left out: Windows PowerShell
# turns each such line into an error record, which would stop the script.
function Get-Output([string]$Program) {
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { return @(& $Program @args 2>$null | ForEach-Object { "$_" }) }
    catch { $global:LASTEXITCODE = -1; return @() }
    finally { $ErrorActionPreference = $saved }
}
# One program, watched: whether it succeeded.
function Invoke-Program([string]$Name, [string]$Program, [string[]]$Arguments) {
    try { $process = Start-Program $Name $Program $Arguments } catch { Write-Log "$Program could not be started: $_"; return $false }
    Wait-Programs @($process)
    return (Complete-Program $Name $process)
}
# A step that downloads is tried three times: at once, then after $RetrySeconds and three times that, resuming each
# time. $Attempt names the try to the script block (the packages leave out compiling from the second).
function Invoke-Retried([string]$What, [scriptblock]$Action) {
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        if (& $Action $attempt) { return $true }
        if ($attempt -lt 3) {
            $wait = $RetrySeconds * [math]::Pow(3, $attempt - 1)
            Say "  $What did not finish; trying again in $wait s."
            Set-Status ("$What did not finish; trying again in {0:0} s." -f $wait)
            Wait-Seconds $wait
        }
    }
    return $false
}

# One file from the first of its sources that gives it with the right SHA-256: resumed by byte range from what an
# earlier try left (<target>.part), five tries per source with waits of 2, 5, 15 and 30 s, then the next source.
function Get-Download([object[]]$Sources, [string]$Target) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $part = "$Target.part"
    foreach ($source in $Sources) {
        $url = $source.Url
        foreach ($wait in @(0, 2, 5, 15, 30)) {
            Wait-Seconds $wait
            try {
                if ($url -like 'file:*') {
                    Copy-Item -LiteralPath ([Uri]$url).LocalPath -Destination $part -Force
                } else {
                    $start = if (Test-Path -LiteralPath $part) { (Get-Item -LiteralPath $part).Length } else { 0 }
                    $request = [Net.HttpWebRequest]::Create($url)
                    $request.UserAgent = 'ShiftHappens-installer'
                    $request.Timeout = 30000
                    $request.ReadWriteTimeout = 60000
                    $request.Proxy = [Net.WebRequest]::GetSystemWebProxy()
                    $request.Proxy.Credentials = [Net.CredentialCache]::DefaultCredentials
                    if ($start -gt 0) { $request.AddRange([long]$start) }
                    $response = $request.GetResponse()
                    try {
                        $mode = if ($start -gt 0 -and [int]$response.StatusCode -eq 206) { 'Append' } else { 'Create' }
                        $reader = $response.GetResponseStream()
                        $output = New-Object IO.FileStream($part, $mode, 'Write', 'Read')
                        try {
                            $buffer = New-Object byte[] 1048576
                            while (($count = $reader.Read($buffer, 0, $buffer.Length)) -gt 0) {
                                $output.Write($buffer, 0, $count)
                                Test-Cancel
                                Send-Progress
                            }
                        } finally { $output.Dispose() }
                    } finally { $response.Close() }
                }
                if ((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -eq $source.Sha256.ToUpper()) {
                    Move-Item -LiteralPath $part -Destination $Target -Force
                    return $source
                }
                Write-Log "$url gave a file with another SHA-256; trying the next source."
                Remove-Item -LiteralPath $part -Force
                break
            } catch [System.Net.WebException] {
                $code = if ($_.Exception.Response) { [int]$_.Exception.Response.StatusCode } else { 0 }
                Write-Log "$url : $($_.Exception.Message)"
                if ($code -in @(401, 403, 404, 410)) { break }       # this source will not give it; the next one may
                if ($code -eq 416) { Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue }
            } catch {
                Write-Log "$url : $($_.Exception.Message)"
            }
        }
    }
    return $null
}

# A program that runs from the program folder holds its files open, so nothing is replaced or removed while it runs.
function Test-Running([string]$Folder = $Live) {
    $prefix = $Folder.TrimEnd('\') + '\'
    return [bool](Get-Process -ErrorAction SilentlyContinue | Where-Object {
        try { $_.Path -and $_.Path.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) } catch { $false } })
}
# The app's windows run launch.pyw (the shortcut, and the app restarting itself); every other program running from
# the program folder is something a window started (a prediction worker, its Java), left over once no window is open:
# an app that crashed or was ended leaves its workers running.
function Get-Leftovers {
    $prefix = $Live.TrimEnd('\') + '\'
    $mine = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) })
    if (@($mine | Where-Object { "$($_.CommandLine)" -like '*launch.pyw*' }).Count) { return @() }
    return $mine
}
# Asked to end first (taskkill without /F), then ended with what they started after 5 s.
function Stop-Leftovers {
    $left = @(Get-Leftovers)
    if (-not $left) { return }
    Say "Stopping $($left.Count) leftover programs of Shift Happens (prediction workers): $(($left | ForEach-Object { $_.Name }) -join ', ')"
    $kill = "$env:SystemRoot\System32\taskkill.exe"
    foreach ($process in $left) { try { & $kill /PID $process.ProcessId 2>&1 | Out-Null } catch { } }   # its refusal goes to stderr
    $until = $Clock.Elapsed.TotalSeconds + 5
    while ($Clock.Elapsed.TotalSeconds -lt $until -and @($left | Where-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }).Count) { Start-Sleep -Milliseconds 250 }
    foreach ($process in $left) { if (Get-Process -Id $process.ProcessId -ErrorAction SilentlyContinue) { try { & $kill /PID $process.ProcessId /T /F 2>&1 | Out-Null } catch { } } }
}
# The app open: wait for it to close (up to 10 minutes), saying so, instead of stopping. What it leaves running once
# its windows are closed is stopped.
function Wait-Closed([int]$Waited = 0) {
    $until = $Clock.Elapsed.TotalSeconds + 600
    $said = $false
    while (($Waited -and (Get-Process -Id $Waited -ErrorAction SilentlyContinue)) -or (Test-Running)) {
        if (-not ($Waited -and (Get-Process -Id $Waited -ErrorAction SilentlyContinue))) {
            Stop-Leftovers
            if (-not (Test-Running)) { break }
        }
        if (-not $said) { Say 'Waiting for Shift Happens to close...'; Set-Status 'Close Shift Happens to carry on; this goes on by itself once it is closed.'; $said = $true }
        if ($Clock.Elapsed.TotalSeconds -gt $until) { Fail 'Shift Happens is still open. Close it, then try again.' }
        Wait-Seconds 1
    }
}
# One run at a time: a second one (another window, or the app's update) stops with exit code 4.
function Lock-Install {
    New-Item -ItemType Directory -Force -Path $Data | Out-Null
    try { $script:LockHandle = [IO.File]::Open((Join-Path $Data 'install.lock'), 'OpenOrCreate', 'ReadWrite', 'None') }
    catch {
        Send @{ event = 'error'; message = 'Shift Happens is already being installed or removed in another window. Wait for it to finish.'; log = '' }
        [Console]::Error.WriteLine('Shift Happens is already being installed or removed; wait for that to finish.')
        exit 4
    }
}

function Test-OurShortcut([string]$Link) {
    if (-not (Test-Path -LiteralPath $Link)) { return $false }
    try { return (New-Object -ComObject WScript.Shell).CreateShortcut($Link).TargetPath.StartsWith($Live, [StringComparison]::OrdinalIgnoreCase) }
    catch { return $false }
}
function Remove-Shortcuts {
    foreach ($link in @($StartMenu, $DesktopLink)) { if (Test-OurShortcut $link) { Remove-Item -LiteralPath $link -Force -ErrorAction SilentlyContinue } }
}

# The app tells Windows it is "ElkinLab.ShiftHappens" as it starts (APP_USER_MODEL_ID in reactionnmr/app.py). A
# shortcut that carries the same identity makes a pinned taskbar icon and the open window one button; without it the
# window opens as a second button beside the pin. WScript.Shell cannot write that property, so it is set through the
# shortcut's property store. A computer that does not allow this still gets its shortcuts: the log says so.
$AppId = 'ElkinLab.ShiftHappens'
function Set-ShortcutIdentity([string]$Link) {
    try {
        if (-not ('ShiftHappensLink.Identity' -as [type])) {
            Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

namespace ShiftHappensLink {
    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    public struct PropertyKey { public Guid fmtid; public uint pid; }

    [StructLayout(LayoutKind.Explicit, Size = 24)]     // the size of a PROPVARIANT on 64-bit Windows
    public struct PropVariant {
        [FieldOffset(0)] public ushort vt;
        [FieldOffset(8)] public IntPtr pointer;
    }

    [ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IPropertyStore {
        void GetCount(out uint count);
        void GetAt(uint index, out PropertyKey key);
        void GetValue(ref PropertyKey key, out PropVariant value);
        void SetValue(ref PropertyKey key, ref PropVariant value);
        void Commit();
    }

    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    public class ShellLink { }

    public static class Identity {
        public static void Set(string link, string id) {
            object shortcut = new ShellLink();
            ((IPersistFile)shortcut).Load(link, 2);      // STGM_READWRITE
            PropertyKey key = new PropertyKey { fmtid = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), pid = 5 };   // System.AppUserModel.ID
            PropVariant value = new PropVariant { vt = 31, pointer = Marshal.StringToCoTaskMemUni(id) };               // VT_LPWSTR
            try {
                IPropertyStore store = (IPropertyStore)shortcut;
                store.SetValue(ref key, ref value);
                store.Commit();
                ((IPersistFile)shortcut).Save(link, true);
            } finally {
                Marshal.FreeCoTaskMem(value.pointer);
            }
        }
    }
}
'@
        }
        [ShiftHappensLink.Identity]::Set($Link, $AppId)
    } catch {
        Write-Log "The shortcut $Link was made without the app's taskbar identity ($($_.Exception.Message)): pinned to the taskbar, it shows beside the open window instead of as it."
    }
}
function New-Shortcuts([bool]$WithDesktop, [string]$Version) {
    $shell = New-Object -ComObject WScript.Shell
    $links = @($StartMenu)
    if ($WithDesktop) { $links += $DesktopLink }
    foreach ($link in $links) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $link) | Out-Null
        $shortcut = $shell.CreateShortcut($link)
        $shortcut.TargetPath = Join-Path $Live 'env\Scripts\pythonw.exe'
        $shortcut.Arguments = '-I "' + (Join-Path $Live 'launch.pyw') + '"'
        $shortcut.WorkingDirectory = $Live
        $shortcut.IconLocation = (Join-Path $Live 'ShiftHappens.ico') + ',0'
        $shortcut.Description = "Shift Happens $Version"
        $shortcut.Save()
        Set-ShortcutIdentity $link
    }
    if (-not $WithDesktop -and (Test-OurShortcut $DesktopLink)) { Remove-Item -LiteralPath $DesktopLink -Force }
}
# The entry in Settings > Apps (and Control Panel's Programs and Features), for this user only: no administrator rights.
function Register-Uninstall([string]$Version) {
    $sizeKB = [math]::Round(((Get-ChildItem -LiteralPath $Live -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum) / 1KB)
    New-Item -Path $UninstallKey -Force | Out-Null
    $values = [ordered]@{ DisplayName = 'Shift Happens'; DisplayVersion = $Version; Publisher = 'Elkin Lab, MIT'
        DisplayIcon = (Join-Path $Live 'ShiftHappens.ico'); InstallLocation = $Live; InstallDate = (Get-Date -Format 'yyyyMMdd')
        UninstallString = ('"' + (Join-Path $Live "setup\$Exe") + '" /uninstall') }
    foreach ($name in $values.Keys) { Set-ItemProperty -LiteralPath $UninstallKey -Name $name -Value $values[$name] }
    foreach ($name in @('NoModify', 'NoRepair')) { Set-ItemProperty -LiteralPath $UninstallKey -Name $name -Value 1 -Type DWord }
    Set-ItemProperty -LiteralPath $UninstallKey -Name 'EstimatedSize' -Value ([int]$sizeKB) -Type DWord
    return $sizeKB
}
function Start-App {
    Start-Process -FilePath (Join-Path $Live 'env\Scripts\pythonw.exe') -ArgumentList ('-I "' + (Join-Path $Live 'launch.pyw') + '"') -WorkingDirectory $Live
    Send @{ event = 'launched' }
}
# A model is complete when its manifest is there and every file it lists too (a repair finds one removed by hand or
# by an antivirus program).
function Test-Model([string]$Folder, [string]$Model) {
    $assets = Get-Field (Read-Json (Join-Path $Folder "$Model.json")) 'asset_sha256'
    if (-not $assets) { return $false }
    foreach ($name in $assets.PSObject.Properties.Name) { if (-not (Test-Path -LiteralPath (Join-Path $Folder $name) -PathType Leaf)) { return $false } }
    return $true
}
function Read-Json([string]$File) {
    try { return [IO.File]::ReadAllText($File) | ConvertFrom-Json } catch { return $null }
}
# A value of installed.json or kit.json, or $null when it is not there (Set-StrictMode stops at a missing property).
function Get-Field($Record, [string[]]$Path) {
    foreach ($name in $Path) {
        if ($null -eq $Record -or -not ($Record.PSObject.Properties.Name -contains $name)) { return $null }
        $Record = $Record.$name
    }
    return $Record
}

if ($Help) {
    Write-Host @"
Installs Shift Happens for you on this computer (64-bit Windows 10 or 11). No administrator rights are needed.
Double-click "Install Shift Happens.exe" beside the kit folder instead of running this script.

  install.ps1                          install; running it again repairs or updates an installation
  install.ps1 -Uninstall               remove the program and its shortcuts; your experiments, your compound library
                                       and any API key in Windows Credential Manager are kept
  install.ps1 -Stage / -Switch -WaitPid <pid> [-Relaunch]   the app's kit update (docs/install.md)
  -Progress <file>                     progress lines for a window; <file>.cancel stops it
  -NoDesktopShortcut, -NoLaunch        no desktop shortcut; do not open the app at the end

The program goes into %LOCALAPPDATA%\Shift Happens\program, its shortcuts into the Start menu and onto the desktop.
"@
    exit 0
}
if (@($Uninstall, $Stage, $Switch | Where-Object { $_ }).Count -gt 1) { Refuse 'choose one of -Uninstall, -Stage and -Switch.' }
if (-not $env:LOCALAPPDATA -or -not $env:APPDATA) { Refuse 'your user folders could not be found (LOCALAPPDATA is not set).' }
try { [Console]::OutputEncoding = $Utf8 } catch { }

if ($Uninstall) {
    if (-not (@($Live, $Next, $Old, $Cache) | Where-Object { Test-Path -LiteralPath $_ }) -and -not (Test-OurShortcut $StartMenu) -and -not (Test-Path -LiteralPath $UninstallKey)) {
        Send @{ event = 'step'; index = 1; count = 1; title = 'Removing Shift Happens'; total = 0 }
        Write-Host 'Shift Happens is not installed for this user; nothing was removed.'
        Send @{ event = 'done' }
        exit 0
    }
    Lock-Install
    $Logging = $true
    Send @{ event = 'plan'; steps = @(@{ title = 'Removing Shift Happens'; total = 0 }) }
    Send @{ event = 'step'; index = 1; count = 1; title = 'Removing Shift Happens'; total = 0 }
    Say "Removing Shift Happens from $Live"
    Wait-Closed
    Set-Location -LiteralPath $env:USERPROFILE
    Set-Status 'Removing the shortcuts...'
    Remove-Shortcuts
    Remove-Item -LiteralPath $UninstallKey -Recurse -Force -ErrorAction SilentlyContinue
    $left = @()
    foreach ($folder in @($Live, $Next, $Old, (Join-Path $Data 'updates'), $Cache)) {
        Set-Status "Removing $folder..."
        Test-Cancel
        if (-not (Remove-Folder $folder)) { $left += $folder }
    }
    if ($left) { Fail "some files could not be removed ($($left -join ', ')). Restart the computer, then remove Shift Happens again in Settings > Apps." }
    $LockHandle.Dispose(); $LockHandle = $null
    Remove-Item -LiteralPath (Join-Path $Data 'install.lock') -Force -ErrorAction SilentlyContinue
    if (-not (Get-ChildItem -LiteralPath $Data -Force -ErrorAction SilentlyContinue)) { Remove-Item -LiteralPath $Data -ErrorAction SilentlyContinue }
    Say "Shift Happens was removed: the program in $Live, its download cache in $Cache, its shortcuts and its entry in Settings > Apps."
    Say "Kept: your experiments (in the Shift Happens folder of your user folder, or the folder you chose), the app's compound library"
    Say "and records in $Data, and any API key you saved, which stays in Windows Credential Manager until you delete it there."
    Send @{ event = 'done' }
    exit 0
}

if ($Switch) {
    # A switch that fails leaves the installed version as it was; with -Relaunch that version opens again, since
    # the person clicked Restart now and would otherwise be left with no window. The error line comes first, so that
    # the reopened app finds it and says what happened.
    function Stop-Switch([string]$Why) {
        Write-Log "FAILED: $Why"
        Send @{ event = 'error'; message = (Get-Sentence $Why); log = $Log }
        if ($Relaunch -and (Test-Path -LiteralPath (Join-Path $Live 'env\Scripts\pythonw.exe'))) { try { Start-App } catch { Write-Log "The app could not be reopened: $_" } }
        [Console]::Error.WriteLine("Shift Happens could not be installed: $Why The details are in $Log")
        Exit-Install 5
    }
    Lock-Install
    if (-not (Test-Path -LiteralPath (Join-Path $Next 'installed.json'))) { Fail 'there is no finished update to switch to. Download the update again.' }
    $Logging = (Test-Path -LiteralPath $Live)
    Send @{ event = 'step'; index = 1; count = 1; title = 'Switching to the new version'; total = 0 }
    Say "Switching $Live to $Next"
    Wait-Closed $WaitPid
    Remove-Folder $Old | Out-Null
    if ((Test-Path -LiteralPath $Live) -and -not (Rename-Folder $Live $Old)) { Stop-Switch 'the installed program is in use, so it was not replaced. Close Shift Happens and try again.' }
    if (-not (Rename-Folder $Next $Live)) {
        Rename-Folder $Old $Live | Out-Null
        Stop-Switch 'the new version could not be moved into place; the installed version was kept.'
    }
    # uv's environment names its Python by the absolute path, which was program.next until now: in pyvenv.cfg, in
    # the python.exe and pythonw.exe it made (launchers with the path built in), and through uv's minor-version link
    # (a junction in python\ whose target is absolute too). The link is made again, then uv remakes the environment's
    # own files in place, keeping its packages (--allow-existing).
    Repair-Links $Live $Next
    $Logging = $true
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $Live 'python'
    $env:UV_CACHE_DIR = $Cache
    $env:UV_NO_CONFIG = '1'
    $env:UV_MANAGED_PYTHON = '1'
    $uvHere = Join-Path $Live 'uv\uv.exe'
    $base = Get-Output $uvHere python find --no-project $PythonVersion | Select-Object -First 1
    if ($base) { Invoke-Program 'venv' $uvHere @('venv', '--allow-existing', '--no-project', '--python', $base, (Join-Path $Live 'env')) | Out-Null }
    $python = Join-Path $Live 'env\Scripts\python.exe'
    $works = $false
    Get-Output $python -I -c 'import reactionnmr' | Out-Null
    $works = $LASTEXITCODE -eq 0
    if (-not $works) {
        Rename-Folder $Live $Next | Out-Null
        Repair-Links $Next $Live
        if (Test-Path -LiteralPath $Old) { Rename-Folder $Old $Live | Out-Null }
        Stop-Switch 'the new version did not start, so the installed version was put back.'
    }
    # The packages' own programs in env\Scripts (f2py.exe, pyside6-*.exe, the app's) are uv launchers with the
    # environment's python.exe in program.next built in: the packages that have them are installed again, from uv's
    # cache (--offline, else from PyPI), which writes them for this place. Nothing the app needs runs them, so a
    # failure here is logged and the switch goes on.
    $scripts = @(Get-Output $python -I -c 'import importlib.metadata as m, sys; print(chr(10).join(sorted({d.name for d in m.distributions() if any(e.group in sys.argv[1:] for e in d.entry_points)})))' console_scripts gui_scripts |
        Where-Object { $_.Trim() -and ($_ -replace '[-_.]+', '-') -ne 'reactionnmr-bridge' })
    if ($scripts) {
        $again = @('pip', 'install', '--python', $python, '--no-deps', '--require-hashes', '--only-binary', ':all:', '-r', $Requirements) + @($scripts | ForEach-Object { '--reinstall-package', $_.Trim() })
        if (-not (Invoke-Program 'scripts' $uvHere (@('--offline') + $again)) -and -not (Invoke-Program 'scripts' $uvHere $again)) {
            Write-Log "The programs in env\Scripts of $($scripts -join ', ') still name program.next."
        }
    }
    $appWheel = Get-ChildItem -LiteralPath $Kit -Filter 'reactionnmr_bridge-*-py3-none-any.whl' -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($appWheel -and -not (Invoke-Program 'scripts' $uvHere @('pip', 'install', '--python', $python, '--no-deps', '--no-index', '--reinstall-package', 'reactionnmr-bridge', $appWheel.FullName))) {
        Write-Log "The app's programs in env\Scripts still name program.next."
    }
    if (-not (Remove-Folder $Old)) { Write-Log "$Old could not be removed yet; the next install or update removes it." }
    $version = Get-Field (Read-Json (Join-Path $Live 'installed.json')) 'version'
    if (Test-OurShortcut $StartMenu) { New-Shortcuts (Test-OurShortcut $DesktopLink) $version }
    Register-Uninstall $version | Out-Null
    Say "Shift Happens $version is installed."
    if ($Relaunch) { Start-App }
    Send @{ event = 'done' }
    Exit-Install 0
}

# The checks, each with its own sentence, before anything is changed.
if (-not [Environment]::Is64BitOperatingSystem) { Refuse 'Shift Happens needs 64-bit Windows, and this computer runs 32-bit Windows.' }
$windows = [Environment]::OSVersion.Version
if ($windows.Major -lt 10) { Refuse "Shift Happens needs Windows 10 or 11, and this computer runs Windows $windows." }
# Windows on ARM runs Shift Happens's x64 programs through its emulation, which Windows 10 on ARM does not have.
$arm = ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') -or ($env:PROCESSOR_ARCHITEW6432 -eq 'ARM64')
if ($arm -and $windows.Build -lt 22000) { Refuse 'on a computer with an ARM processor, Shift Happens needs Windows 11; this one runs Windows 10.' }
if ($env:LOCALAPPDATA -match 'Dropbox|OneDrive') {
    Refuse "your AppData folder ($env:LOCALAPPDATA) is inside Dropbox or OneDrive, which would copy and lock the program's files while it runs. Ask whoever set up this computer to move it out."
}
$wheel = Get-ChildItem -LiteralPath $Kit -Filter 'reactionnmr_bridge-*-py3-none-any.whl' -ErrorAction SilentlyContinue | Select-Object -Last 1
$needed = @($Requirements, (Join-Path (Split-Path -Parent $Kit) $Exe)) + (@('kit.json', 'setup_csp5.py', 'setup_nmrnet.py', 'setup_shiftdb.py',
    'ShiftdbBridge.java', 'ShiftHappens.ico', 'licenses\GPL-3.0.txt') | ForEach-Object { Join-Path $Kit $_ })
$missing = -not $wheel
foreach ($file in $needed) { if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { $missing = $true } }
if ($missing) { Refuse "the folder $Kit is missing some of its files. Download the kit again and double-click Install Shift Happens in it." }
$KitRecord = Read-Json (Join-Path $Kit 'kit.json')
$Version = Get-Field $KitRecord 'version'
$drive = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($env:LOCALAPPDATA))
$freeGB = [math]::Floor($drive.AvailableFreeSpace / 1GB)
if ($freeGB -lt $NeededGB) {
    Refuse "Shift Happens needs about $NeededGB GB of free disk space on drive $($drive.Name), and it has $freeGB GB free. Free some space, then try again."
}

Lock-Install
$Installed = Read-Json (Join-Path $Live 'installed.json')
$Fresh = (-not $Installed) -and -not $Stage
$hadProgram = Test-Path -LiteralPath (Join-Path $Live 'env')
if (-not $Stage) { Wait-Closed }
if ($Stage) { Remove-Folder $Old | Out-Null }
try { New-Item -ItemType Directory -Force -Path $Root | Out-Null } catch { Refuse "the folder $Root could not be made." }
Set-Location -LiteralPath $Root
$Logging = $true
Say "Installing Shift Happens $Version ($(if ($Stage) { 'staged update' } elseif ($Installed) { 'over ' + $Installed.version } elseif ($hadProgram) { 'repair' } else { 'install' })) from $Kit into $Root"
Write-Log ("Windows {0}, PowerShell {1}, {2}{3}" -f $windows, $PSVersionTable.PSVersion, $env:PROCESSOR_ARCHITECTURE, $(if ($arm) { ' (ARM64, x64 emulation)' } else { '' }))
if ($Test) { Write-Log "TEST MODE: $($UvSources[0].Url), $Requirements, Python $PythonVersion" }
# Until every step has succeeded again, this folder is not a finished installation.
Remove-Item -LiteralPath (Join-Path $Root 'installed.json') -Force -ErrorAction SilentlyContinue

# A Python or conda set up on this computer must not leak into the new one, nor uv's own settings.
foreach ($name in @('PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'VIRTUAL_ENV') + @(Get-ChildItem Env: | Where-Object { $_.Name -like 'CONDA_*' -or $_.Name -like 'UV_*' } | ForEach-Object { $_.Name })) {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root 'python'
$env:UV_CACHE_DIR = $Cache
$env:UV_NO_CONFIG = '1'
$env:UV_MANAGED_PYTHON = '1'
$env:UV_SYSTEM_CERTS = '1'          # Windows' own certificates, as a network that inspects TLS needs
$env:UV_HTTP_TIMEOUT = '120'
$env:UV_HTTP_RETRIES = '5'
# A proxy set in Windows (by hand or by a configuration script) is passed on to uv and Python by name.
try {
    $through = [Net.WebRequest]::GetSystemWebProxy().GetProxy([Uri]'https://pypi.org/simple/')
    if ($through.Host -ne 'pypi.org' -and -not $env:HTTPS_PROXY) { $env:HTTPS_PROXY = $through.AbsoluteUri; $env:HTTP_PROXY = $through.AbsoluteUri; Write-Log "Proxy: $($through.AbsoluteUri)" }
} catch { }
# Files from a downloaded zip carry the internet's mark, which makes Windows ask before each one is used.
Get-ChildItem -LiteralPath (Split-Path -Parent $Kit) -Recurse -File | Unblock-File -ErrorAction SilentlyContinue

# What each step will download, for the bar: nothing for what is already here and unchanged.
$Uv = Join-Path $Root 'uv\uv.exe'
$token = Join-Path $Kit 'update-token'
$tokenHere = (Test-Path -LiteralPath $token) -or (Test-Path -LiteralPath (Join-Path $Live 'update-token'))
$previous = if ($Installed) { $Installed } else { $null }
$Models = [ordered]@{ csp5 = 'CSP5'; nmrnet = 'NMRNet'; shiftdb = 'nmrshiftdb2' }
$prediction = Join-Path $Root 'prediction'
$keep = @{}
foreach ($model in @($Models.Keys)) {
    $same = $previous -and ((Get-Field $previous 'models', $model) -eq (Get-Field $KitRecord 'models', $model))
    $keep[$model] = $same -and (Test-Model (Join-Path $Live 'prediction') $model)
}
$packagesSame = $previous -and ((Get-Field $previous 'packages', 'windows-x64') -eq (Get-Field $KitRecord 'packages', 'windows-x64')) -and
    ((Get-Field $previous 'python') -eq (Get-Field $KitRecord 'python'))
$totals = @(
    ($(if (Test-Path -LiteralPath $Uv) { 0 } else { $Sizes.uv }) + $(if (Test-Path -LiteralPath (Join-Path $Root 'python')) { 0 } else { $Sizes.python })),
    $(if ($packagesSame -and $CacheWasThere) { 0 } else { $Sizes.packages }),
    (($Models.Keys | Where-Object { -not $keep[$_] } | ForEach-Object { $Sizes[$_] }) | Measure-Object -Sum).Sum,
    0)
$titles = @('Getting Python', 'Installing packages', 'Getting shift prediction models', 'Finishing')
Send @{ event = 'plan'; steps = @(0..3 | ForEach-Object { @{ title = $titles[$_]; total = [long]$totals[$_] } }) }

try {
    # 1. uv and Python. A staged update starts from copies of the installed ones, which are then checked.
    Start-Step 1 $titles[0] $totals[0]
    if ($Stage) {
        $from, $to = (Join-Path $Live 'uv'), (Join-Path $Root 'uv')
        if ((Test-Path -LiteralPath $from) -and -not (Test-Path -LiteralPath $to)) { Copy-Item -LiteralPath $from -Destination $to -Recurse }
        # Python afresh each time, without uv's minor-version link (a junction, python\cpython-3.13-...): Copy-Item
        # turns a junction into a folder, which uv cannot replace ("failed to remove directory"), and every staged
        # update stopped at Getting Python. uv makes the link again.
        $from, $to = (Join-Path $Live 'python'), (Join-Path $Root 'python')
        if (Test-Path -LiteralPath $from) {
            Remove-Folder $to | Out-Null
            New-Item -ItemType Directory -Force -Path $to | Out-Null
            Get-ChildItem -LiteralPath $from -Force | Where-Object { -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) } |
                ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $to -Recurse }
        }
    }
    $haveUv = $false
    if (Test-Path -LiteralPath $Uv) { $haveUv = [bool]((Get-Output $Uv --version) -match "^uv $([regex]::Escape($UvVersion)) ") }
    if ($haveUv) {
        Say "uv $UvVersion is already here."
    } else {
        Set-Status "Downloading uv $UvVersion, the tool that installs Python and the packages"
        $folder = Join-Path $Root 'uv'
        New-Item -ItemType Directory -Force -Path $folder | Out-Null
        $archive = Join-Path $Root 'uv-download.zip'
        $source = Get-Download $UvSources $archive
        if (-not $source) { Fail 'uv, the tool that installs Python, could not be downloaded from GitHub or PyPI. Check the internet connection, then try again.' }
        try {
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            $zip = [IO.Compression.ZipFile]::OpenRead($archive)
            try {
                $entry = $zip.GetEntry($source.Member)
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $Uv, $true)
            } finally { $zip.Dispose() }
        } catch { Fail "uv could not be unpacked ($($_.Exception.Message)). If an antivirus program reported it, allow it, then try again." }
        Remove-Item -LiteralPath $archive -Force
        Write-Log "uv from $($source.Url)"
    }
    # --no-registry: the new Python is not listed in the registry (PEP 514), so that it stays inside the program folder.
    Set-Status "Downloading Python $PythonVersion"
    if (-not (Invoke-Retried 'Getting Python' { Invoke-Program 'python' $Uv @('python', 'install', '--no-bin', '--no-registry', $PythonVersion) })) {
        Fail 'Python could not be downloaded. Check the internet connection, then try again.'
    }
    $base = Get-Output $Uv python find --no-project $PythonVersion | Select-Object -First 1
    if (-not $base -or -not (Test-Path -LiteralPath $base)) { Fail 'the new Python was not found after it was installed. Try again.' }
    if (-not (Invoke-Program 'python-check' $base @('-I', '-c', 'import sys'))) {
        Fail 'the new Python did not start. If an antivirus program reported it, allow it, then try again.'
    }
    # The predictors are fetched by this Python, which checks certificates against Windows' own store.
    if (-not (Invoke-Retried 'The connection check' { Invoke-Program 'connection-check' $base @('-I', '-c', "import urllib.request; urllib.request.urlopen('https://pypi.org/simple/', timeout=60)") })) {
        Fail 'the new Python could not reach pypi.org over a secure connection. Check the internet connection; if this computer goes through a proxy or a security program, ask whoever looks after it to allow pypi.org, github.com and zenodo.org.'
    }

    # 2. The environment, the pinned packages and the app.
    Start-Step 2 $titles[1] $totals[1]
    $count = @(Select-String -LiteralPath $Requirements -Pattern '^[A-Za-z]').Count
    Set-Status "Downloading and unpacking $count packages from PyPI (the largest, PyTorch, is 200 MB)"
    $Python = Join-Path $Root 'env\Scripts\python.exe'
    if (-not (Invoke-Retried 'Making the environment' { Invoke-Program 'venv' $Uv @('venv', '--clear', '--no-project', '--python', $base, (Join-Path $Root 'env')) })) {
        Fail 'the Python environment could not be made. Try again; if it fails again, click Copy details and report it on GitHub Issues.'
    }
    # uv compiles the packages once they are installed, which makes the first launch quicker and changes nothing else.
    # On one computer that step alone failed, with every package in place: Windows error 1224 ("a file with a
    # user-mapped section open") on the script uv writes into its cache, which is what a program that opens each new
    # file does to it. So every try after the first leaves the compile step out.
    $install = {
        param($attempt, [string[]]$what)
        $compile = if ($attempt -eq 1) { @('--compile-bytecode') } else { @() }
        Invoke-Program 'packages' $Uv (@('pip', 'install', '--python', $Python) + $compile + $what)
    }
    if (-not (Invoke-Retried 'Installing the packages' { param($attempt) & $install $attempt @('--require-hashes', '--only-binary', ':all:', '-r', $Requirements) })) {
        Fail "the app's packages could not be installed. Check the internet connection, then try again."
    }
    if (-not (Invoke-Retried 'Installing the app' { param($attempt) & $install $attempt @('--no-deps', $wheel.FullName) })) {
        Fail 'the app itself could not be installed. Try again; if it fails again, click Copy details and report it on GitHub Issues.'
    }
    # The read-only token for a private repository of updates, when the kit carries one (make_kit.py
    # --update-token-file), beside the environment where the app's Update button reads it. A public kit carries no
    # update-token and removes any stale private token from an older 0.3.x install so public updates work cleanly.
    $tokenFile = Join-Path $Root 'update-token'
    if (Test-Path -LiteralPath $token) { Copy-Item -LiteralPath $token -Destination $tokenFile -Force }
    else { Remove-Item -LiteralPath $tokenFile -Force -ErrorAction SilentlyContinue }

    # 3. The models, the three at once (they write separate files, so the step takes about as long as the largest).
    # Each script reuses every file already there with its pinned hash and resumes a broken download, so a model is
    # tried again from where it stopped; one that still fails is named, and the others are kept.
    Start-Step 3 $titles[2] $totals[2]
    if ($Stage -and -not (Test-Path -LiteralPath $prediction) -and (Test-Path -LiteralPath (Join-Path $Live 'prediction'))) {
        Set-Status 'Copying the installed prediction models'
        Copy-Item -LiteralPath (Join-Path $Live 'prediction') -Destination $prediction -Recurse
    }
    $wanted = @($Models.Keys | Where-Object { -not ($keep[$_] -and (Test-Model $prediction $_)) })
    if (-not $wanted) { Say 'The prediction models are unchanged and were kept.' }
    $failed = @()
    for ($attempt = 1; $wanted -and $attempt -le 3; $attempt++) {
        Set-Status "Downloading $(($wanted | ForEach-Object { $Models[$_] }) -join ', ')"
        $jobs = [ordered]@{}
        $watched = @{}
        foreach ($model in $wanted) {
            $arguments = @('-I', (Join-Path $Kit "setup_$model.py"), '--root', $prediction)
            # With the read-only token, NMRNet's trimmed models come from the release (381 MB, not 920 MB).
            if ($model -eq 'nmrnet' -and (Test-Path -LiteralPath $tokenFile)) { $arguments += @('--token-file', $tokenFile) }
            $jobs[$model] = Start-Program "setup_$model" $Python $arguments
            $watched[$Models[$model]] = Join-Path $Root "setup_$model.out"
        }
        Wait-Programs @($jobs.Values) $watched
        $failed = @()
        foreach ($model in @($jobs.Keys)) {
            if (Complete-Program "setup_$model" $jobs[$model]) { Say "  $($Models[$model]) is ready." } else { $failed += $model }
        }
        $wanted = $failed
        if ($failed -and $attempt -lt 3) {
            $wait = $RetrySeconds * [math]::Pow(3, $attempt - 1)
            Say "  $(($failed | ForEach-Object { $Models[$_] }) -join ', ') did not finish; trying again in $wait s."
            Set-Status ("$(($failed | ForEach-Object { $Models[$_] }) -join ', ') did not finish; trying again in {0:0} s, from where it stopped." -f $wait)
            Wait-Seconds $wait
        }
    }
    if ($failed) {
        $names = ($failed | ForEach-Object { $Models[$_] }) -join ', '
        $done = @($Models.Keys | Where-Object { $failed -notcontains $_ } | ForEach-Object { $Models[$_] })
        $also = if ($done) { " ($($done -join ', ') did finish, and are kept)" } else { '' }
        Fail "the $names prediction models could not be downloaded$also. Check the internet connection, then try again; it carries on from where it stopped."
    }
    Remove-Folder (Join-Path $Root 'prediction-downloads') | Out-Null

    # 4. The launcher, the licence texts, a copy of the installer for Settings > Apps, the shortcuts and that entry.
    Start-Step 4 $titles[3] 0
    if (-not (Invoke-Program 'app-check' $Python @('-I', '-c', 'import reactionnmr'))) {
        Fail 'the app was installed but does not start. Try again; if it fails again, click Copy details and report it on GitHub Issues.'
    }
    # The licence texts beside the environment, where the app's About looks for them (the folder above sys.prefix).
    $licenses = Join-Path $Root 'licenses'
    Remove-Folder $licenses | Out-Null
    Copy-Item -LiteralPath (Join-Path $Kit 'licenses') -Destination $licenses -Recurse
    # launch.pyw: the shortcut starts the environment's pythonw.exe (no console window) on it; it says where the
    # models are, keeps a Python set up elsewhere out, and sends what the app prints to launch.log.
    $launcher = @'
"""Starts Shift Happens from the program folder that install.ps1 made, passing on any options (--diagnose-stalls)."""
import os
import runpy
import sys

root = os.path.dirname(os.path.abspath(__file__))
os.environ["SHIFT_HAPPENS_PREDICTION"] = os.path.join(root, "prediction")
for name in ("PYTHONHOME", "PYTHONPATH"):
    os.environ.pop(name, None)
sys.stdout = sys.stderr = open(os.path.join(root, "launch.log"), "w", encoding="utf-8", buffering=1)
sys.argv = ["reactionnmr", *sys.argv[1:]]
runpy.run_module("reactionnmr", run_name="__main__", alter_sys=True)
'@
    [IO.File]::WriteAllText((Join-Path $Root 'launch.pyw'), ($launcher -replace "`r`n", "`n"), $Utf8)
    Copy-Item -LiteralPath (Join-Path $Kit 'ShiftHappens.ico') -Destination (Join-Path $Root 'ShiftHappens.ico') -Force
    $setup = Join-Path $Root 'setup'
    New-Item -ItemType Directory -Force -Path (Join-Path $setup 'kit') | Out-Null
    Copy-Item -LiteralPath (Join-Path (Split-Path -Parent $Kit) $Exe) -Destination (Join-Path $setup $Exe) -Force
    foreach ($name in @('install.ps1', 'kit.json')) { Copy-Item -LiteralPath (Join-Path $Kit $name) -Destination (Join-Path $setup "kit\$name") -Force }
    if (-not $Stage) {
        # A first install puts a shortcut on the desktop too; a repair or update keeps whatever the person left there.
        $withDesktop = (Test-OurShortcut $DesktopLink) -or (-not $hadProgram -and -not $NoDesktopShortcut)
        if ($NoDesktopShortcut) { $withDesktop = $false }
        New-Shortcuts $withDesktop $Version
        $sizeKB = Register-Uninstall $Version
    }
    # Last: the record that every step succeeded, which the app compares with each release's needs.
    Copy-Item -LiteralPath (Join-Path $Kit 'kit.json') -Destination (Join-Path $Root 'installed.json') -Force
} catch {
    Fail "an unexpected error stopped the installation ($($_.Exception.Message)). Try again; it carries on from where it stopped."
}

if ($Stage) {
    Say ('Shift Happens {0} is ready in {1} ({2:0} s); the app switches to it as it restarts.' -f $Version, $Root, $Clock.Elapsed.TotalSeconds)
    Send @{ event = 'done' }
    Exit-Install 0
}
Say ('Shift Happens {0} is installed ({1:N0} MB, in {2:0} s).' -f $Version, ($sizeKB / 1KB), $Clock.Elapsed.TotalSeconds)
Say "Next time, open it from the Start menu or the desktop: press the Windows key and type Shift Happens."
Say 'To keep it on the taskbar: right-click it in the Start menu and choose Pin to taskbar.'
if (-not $NoLaunch) { Say 'Opening Shift Happens now...'; Start-App }
Send @{ event = 'done' }
Exit-Install 0

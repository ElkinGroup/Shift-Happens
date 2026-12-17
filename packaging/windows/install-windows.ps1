# One-line Windows installer for Shift Happens (PowerShell 5.1+ / Windows 10 & 11 64-bit).
# Usage:
#   irm https://github.com/{{REPOSITORY}}/releases/latest/download/install-windows.ps1 | iex
#
# Downloads ShiftHappens-windows-kit.zip and SHA256SUMS.txt directly (no browser Mark-of-the-Web),
# verifies the SHA-256 checksum, unpacks, and starts the graphical installer window. If Windows 11
# Smart App Control blocks unsigned executables, falls back seamlessly to running install.ps1 here.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Repo = '{{REPOSITORY}}'
$Base = if ($env:SHIFT_HAPPENS_RELEASE_BASE) { $env:SHIFT_HAPPENS_RELEASE_BASE.TrimEnd('/') } else { "https://github.com/$Repo/releases/latest/download" }
$KitName = 'ShiftHappens-windows-kit.zip'
$Data = Join-Path $env:LOCALAPPDATA 'Shift Happens'
$Work = Join-Path $Data 'kits\bootstrap'
$ZipPath = Join-Path $Work $KitName
$SumsPath = Join-Path $Work 'SHA256SUMS.txt'
$Extract = Join-Path $Data 'kits\latest'

function Get-File([string]$Url, [string]$Out) {
    if ($Url -like 'file:*') {
        Copy-Item -LiteralPath ([Uri]$Url).LocalPath -Destination $Out -Force
        return
    }
    Invoke-WebRequest -Uri $Url -OutFile $Out -UseBasicParsing -Headers @{ 'User-Agent' = 'ShiftHappens-bootstrap' }
}

Write-Host 'Shift Happens: downloading installer kit...'
New-Item -ItemType Directory -Force -Path $Work | Out-Null
Get-File "$Base/SHA256SUMS.txt" $SumsPath
Get-File "$Base/$KitName" $ZipPath

$expected = $null
foreach ($line in (Get-Content -LiteralPath $SumsPath)) {
    if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
        if ($Matches[2] -eq $KitName) { $expected = $Matches[1].ToLower(); break }
    }
}
if (-not $expected) { throw "SHA256SUMS.txt did not list $KitName." }
$actual = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $expected) {
    Remove-Item -LiteralPath $ZipPath -Force -ErrorAction SilentlyContinue
    throw "Checksum mismatch for $KitName (expected $expected, got $actual). Download aborted."
}
Write-Host 'Checksum verified. Unpacking...'
if (Test-Path -LiteralPath $Extract) { Remove-Item -LiteralPath $Extract -Recurse -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::ExtractToDirectory($ZipPath, $Extract)
Get-ChildItem -LiteralPath $Extract -Recurse -File | Unblock-File -ErrorAction SilentlyContinue

$exe = Join-Path $Extract 'Install Shift Happens.exe'
$ps1 = Join-Path $Extract 'kit\install.ps1'
if ($env:SHIFT_HAPPENS_BOOTSTRAP_NO_RUN -eq '1') {
    Write-Host "Prepared installer in $Extract"
    return
}
try {
    Write-Host 'Opening the Shift Happens installer window...'
    Start-Process -FilePath $exe -WorkingDirectory $Extract
} catch {
    Write-Host 'Graphical installer was blocked by system policy; running PowerShell installer directly...'
    # In a Windows PowerShell of its own, as the installer window starts it: the default execution policy refuses a
    # script file called from this session.
    & (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe') -NoProfile -ExecutionPolicy Bypass -File $ps1
}

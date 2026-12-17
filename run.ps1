param([string]$Project = '', [switch]$Demo)
$ErrorActionPreference = 'Stop'
$repoRoot = $PSScriptRoot
# A Dropbox path can exceed Windows' 260-character installation limit for Qt.
$nmrEnv = Join-Path $env:TEMP 'rnmr-env'
$nmrPython = Join-Path $nmrEnv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $nmrPython)) {
    python -m venv $nmrEnv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 to 3.13 is required to run from source.' }
}
Push-Location -LiteralPath $repoRoot
try {
    # torch is looked for, not imported: the window never loads it, the prediction workers do.
    & $nmrPython -c 'import importlib.util, sys, reactionnmr, PySide6, numpy, pyqtgraph; sys.exit(importlib.util.find_spec(''torch'') is None)'
    if ($LASTEXITCODE -ne 0) {
        & $nmrPython -m pip install -e '.[dev,predict]'
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    }
    if ($Demo) {
        $Project = Join-Path $repoRoot '.local\demonstration.rnmr'
        if (-not (Test-Path -LiteralPath (Join-Path $Project 'analysis.sqlite'))) {
            & $nmrPython -m reactionnmr --example $Project
            if ($LASTEXITCODE -ne 0) { throw 'The example analysis could not be unpacked.' }
        }
    }
    if ($Project) { & $nmrPython -m reactionnmr $Project }
    else { & $nmrPython -m reactionnmr }
} finally { Pop-Location }

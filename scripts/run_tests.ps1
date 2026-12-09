<#
.SYNOPSIS
    Run Ruff lint checks and pytest suite on Windows.

.EXAMPLE
    .\scripts\run_tests.ps1
    .\scripts\run_tests.ps1 -Filter "test_api_and_e2e"
#>
[CmdletBinding()]
param(
    [string]$Filter = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$RuffExe = Join-Path $RepoRoot ".venv\Scripts\ruff.exe"
$PytestExe = Join-Path $RepoRoot ".venv\Scripts\pytest.exe"
if (-not (Test-Path $PytestExe)) {
    throw "pytest not found at $PytestExe. Run .\scripts\install_windows.ps1 first."
}

Write-Host "Running ruff check..." -ForegroundColor Cyan
& $RuffExe check src tests scripts
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running pytest..." -ForegroundColor Cyan
if ($Filter -ne "") {
    & $PytestExe -v --tb=short -k $Filter
    exit $LASTEXITCODE
}

& $PytestExe tests/e2e -v --tb=short
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PytestExe tests --ignore=tests/e2e -v --tb=short
exit $LASTEXITCODE

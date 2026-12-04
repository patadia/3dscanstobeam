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
$PytestArgs = @("-v", "--tb=short")
if ($Filter -ne "") { $PytestArgs += @("-k", $Filter) }
& $PytestExe @PytestArgs
exit $LASTEXITCODE

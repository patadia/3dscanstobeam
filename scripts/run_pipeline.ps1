<#
.SYNOPSIS
    Run the Scan-to-BIM CLI pipeline on Windows using the local .venv.

.EXAMPLE
    .\scripts\run_pipeline.ps1 -InputE57 sample\sample_es.e57 -OutDir outputs\sample_run -ProjectId SAMPLE-001
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$InputE57,

    [string]$OutDir = "",
    [string]$ProjectId = "SCAN2BIM-001",
    [string]$ConfigPath = "",
    [ValidateSet("local_shifted", "world_restored")]
    [string]$CoordinateMode = "local_shifted"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run .\scripts\install_windows.ps1 first."
}

$ArgsList = @(
    "scripts\run_pipeline.py",
    $InputE57,
    "--project-id", $ProjectId,
    "--coordinate-mode", $CoordinateMode
)
if ($OutDir -ne "") { $ArgsList += @("--out-dir", $OutDir) }
if ($ConfigPath -ne "") { $ArgsList += @("--config", $ConfigPath) }

& $VenvPython @ArgsList
exit $LASTEXITCODE

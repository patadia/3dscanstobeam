<#
.SYNOPSIS
    Run the Scan-to-BIM CLI pipeline on Windows using the local .venv.

.EXAMPLE
    .\scripts\run_pipeline.ps1 -InputE57 sample\sample_es.e57 -OutDir outputs\sample_run -ProjectId SAMPLE-001
    .\scripts\run_pipeline.ps1 -InputE57 sample\sample_es.e57 -CompareModels "sonata_scannet20,ptv1_s3dis,ransac_eigen_geom" -ProjectId BENCH-01
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$InputE57,

    [string]$OutDir = "",
    [string]$ProjectId = "SCAN2BIM-001",
    [string]$ConfigPath = "",
    [string]$ModelId = "",
    [string]$CompareModels = "",
    [switch]$AllModels,
    [string]$Device = "",
    [string]$MaxVramGb = "",
    [switch]$NoAutoGpu,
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
if ($ModelId -ne "") { $ArgsList += @("--model", $ModelId) }
if ($CompareModels -ne "") { $ArgsList += @("--compare-models", $CompareModels) }
if ($AllModels) { $ArgsList += @("--all-models") }
if ($Device -ne "") { $ArgsList += @("--device", $Device) }
if ($MaxVramGb -ne "") { $ArgsList += @("--max-vram-gb", $MaxVramGb) }
if ($NoAutoGpu) { $ArgsList += @("--no-auto-gpu") }

& $VenvPython @ArgsList
exit $LASTEXITCODE

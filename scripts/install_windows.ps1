<#
.SYNOPSIS
    Automated Windows setup for the Scan-to-BIM (scan2bim-walls-doors) library.

.DESCRIPTION
    1. Ensures `uv` is installed (auto-installs if missing).
    2. Creates a Python 3.10 virtual environment in `.venv`.
    3. Installs PyTorch (CUDA cu126 when an NVIDIA GPU is detected, or CPU fallback).
    4. Installs `scan2bim-walls-doors` in editable mode with dev dependencies (`-e .[dev]`).
    5. Verifies core imports and runs `ruff check`.

.EXAMPLE
    .\scripts\install_windows.ps1
    .\scripts\install_windows.ps1 -CpuOnly
    .\scripts\install_windows.ps1 -CudaIndex cu124 -VerifyTests
#>
[CmdletBinding()]
param(
    [switch]$CpuOnly,
    [string]$CudaIndex = "cu126",
    [switch]$SkipPTv3,
    [switch]$VerifyTests
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Scan-to-BIM Windows Setup ($RepoRoot)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Locate or install uv
$UvExe = $null
$UvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($UvCmd) {
    $UvExe = $UvCmd.Source
} else {
    $Candidates = @(
        (Join-Path $env:USERPROFILE ".local\bin\uv.exe"),
        (Join-Path $env:USERPROFILE ".cargo\bin\uv.exe"),
        (Join-Path $env:LOCALAPPDATA "uv\uv.exe")
    )
    foreach ($c in $Candidates) {
        if (Test-Path $c) { $UvExe = $c; break }
    }
}

if (-not $UvExe) {
    Write-Host "[1/5] Installing uv package manager..." -ForegroundColor Yellow
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $FallbackUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $FallbackUv) {
        $UvExe = $FallbackUv
    } else {
        $UvCmd = Get-Command uv -ErrorAction Stop
        $UvExe = $UvCmd.Source
    }
}
Write-Host "[1/5] Using uv: $UvExe ($(& $UvExe --version))" -ForegroundColor Green

# 2. Create Python 3.10 virtual environment
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[2/5] Creating Python 3.10 virtual environment in .venv..." -ForegroundColor Yellow
    & $UvExe venv --python 3.10 .venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv with Python 3.10." }
} else {
    Write-Host "[2/5] Existing .venv detected: $VenvPython" -ForegroundColor Green
}

# 3. Install PyTorch (CUDA auto-detection or CPU)
$UseCuda = -not $CpuOnly
if ($UseCuda) {
    $NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $NvidiaSmi) {
        Write-Warning "nvidia-smi not found on PATH; falling back to CPU PyTorch wheel. Pass -CpuOnly to silence this warning."
        $UseCuda = $false
    }
}

if ($UseCuda) {
    $TorchUrl = "https://download.pytorch.org/whl/$CudaIndex"
    Write-Host "[3/5] Installing PyTorch with CUDA ($CudaIndex) from $TorchUrl..." -ForegroundColor Yellow
} else {
    $TorchUrl = "https://download.pytorch.org/whl/cpu"
    Write-Host "[3/5] Installing PyTorch (CPU-only) from $TorchUrl..." -ForegroundColor Yellow
}
& $UvExe pip install --python $VenvPython torch --index-url $TorchUrl
if ($LASTEXITCODE -ne 0) { throw "Failed to install PyTorch from $TorchUrl." }

# 4. Install editable package + dev (+ ptv3 optional) dependencies
$Extras = if ($SkipPTv3) { "dev" } else { "dev,ptv3" }
Write-Host "[4/5] Installing scan2bim-walls-doors[$Extras] in editable mode..." -ForegroundColor Yellow
& $UvExe pip install --python $VenvPython -e ".[$Extras]"
if ($LASTEXITCODE -ne 0) { throw "Failed to install editable package dependencies." }

# 5. Verify installation
Write-Host "[5/5] Verifying imports and lint..." -ForegroundColor Yellow
& $VenvPython -c "import torch, open3d, pye57, ifcopenshell, ezdxf, fastapi, scan2bim; print('OK | torch=' + torch.__version__ + ' | cuda_available=' + str(torch.cuda.is_available()))"
if ($LASTEXITCODE -ne 0) { throw "Import verification failed." }

$RuffExe = Join-Path $RepoRoot ".venv\Scripts\ruff.exe"
if (Test-Path $RuffExe) {
    & $RuffExe check src tests scripts
    if ($LASTEXITCODE -ne 0) { throw "ruff check failed." }
}

if ($VerifyTests) {
    $PytestExe = Join-Path $RepoRoot ".venv\Scripts\pytest.exe"
    Write-Host "Running pytest suite..." -ForegroundColor Yellow
    & $PytestExe -v
    if ($LASTEXITCODE -ne 0) { throw "pytest failed." }
}

Write-Host ""
Write-Host "Setup complete! Next steps:" -ForegroundColor Green
Write-Host "  List models      : .\.venv\Scripts\python.exe scripts\run_pipeline.py --list-models"
Write-Host "  Run CLI pipeline : .\scripts\run_pipeline.bat -InputE57 sample\sample_es.e57 -ModelId sonata_scannet20"
Write-Host "  Run Web Studio   : .\scripts\run_api.bat   (open http://127.0.0.1:8000/)"
Write-Host "  Run tests & lint : .\scripts\run_tests.bat"

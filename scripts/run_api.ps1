<#
.SYNOPSIS
    Launch the FastAPI Scan-to-BIM HTTP service on Windows.

.EXAMPLE
    .\scripts\run_api.ps1
    .\scripts\run_api.ps1 -BindHost 0.0.0.0 -Port 8080 -Reload
#>
[CmdletBinding()]
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$UvicornExe = Join-Path $RepoRoot ".venv\Scripts\uvicorn.exe"
if (-not (Test-Path $UvicornExe)) {
    throw "uvicorn not found at $UvicornExe. Run .\scripts\install_windows.ps1 first."
}

Write-Host "Starting Scan-to-BIM FastAPI server at http://${BindHost}:${Port}" -ForegroundColor Cyan
Write-Host "Web Studio UI available at          http://${BindHost}:${Port}/" -ForegroundColor Green
Write-Host "Swagger API docs available at       http://${BindHost}:${Port}/docs" -ForegroundColor Green

$ArgsList = @("scan2bim.api.main:app", "--host", $BindHost, "--port", "$Port")
if ($Reload) { $ArgsList += "--reload" }

& $UvicornExe @ArgsList
exit $LASTEXITCODE

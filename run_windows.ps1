$ErrorActionPreference = "Stop"

$ProjectDir = Join-Path $PSScriptRoot "grida_floorplan_engine_share"
$VenvPython = Join-Path $ProjectDir ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    throw "The virtual environment is missing. Run .\setup_windows.ps1 first."
}

Set-Location -LiteralPath $ProjectDir
Write-Host "GRIDA is starting at http://127.0.0.1:5001"
& $VenvPython "web_app.py"

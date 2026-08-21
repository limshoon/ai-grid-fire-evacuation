$ErrorActionPreference = "Stop"

$ProjectDir = Join-Path $PSScriptRoot "grida_floorplan_engine_share"
$VenvDir = Join-Path $ProjectDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$WindowsX64Python311 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"

if (Test-Path -LiteralPath $WindowsX64Python311) {
    # Windows ARM64 currently has no opencv-python wheel. The x64 build runs
    # through Windows emulation and can use the official NumPy/OpenCV wheels.
    $PythonCommand = $WindowsX64Python311
    $PythonArgs = @()
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $PythonCommand = "py"
    $PythonArgs = @("-3.11")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonCommand = "python"
    $PythonArgs = @()
} else {
    throw "Python 3 was not found. Install it from https://www.python.org/downloads/windows/ and enable 'Add python.exe to PATH'."
}

& $PythonCommand @PythonArgs -c "import platform, sys; assert sys.version_info >= (3, 10), 'Python 3.10 or newer is required.'; print(f'Using Python {platform.python_version()} ({platform.machine()})')"
& $PythonCommand @PythonArgs -m venv $VenvDir
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $ProjectDir "requirements.txt")

Write-Host ""
Write-Host "Setup complete. Start the app with:"
Write-Host "  .\run_windows.ps1"

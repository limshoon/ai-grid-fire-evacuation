$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "가상환경 Python을 찾을 수 없습니다: $pythonExe"
}

& $pythonExe -m pip install --disable-pip-version-check "pyinstaller>=6.10,<7"
& $pythonExe -m PyInstaller --noconfirm --clean (Join-Path $projectRoot "grida_offline.spec")

$distDir = Join-Path $projectRoot "dist"
Copy-Item -LiteralPath (Join-Path $projectRoot "OFFLINE_README.txt") -Destination $distDir -Force

$exePath = Join-Path $distDir "GRIDA_Offline.exe"
$hash = Get-FileHash -LiteralPath $exePath -Algorithm SHA256
$hash.Hash | Set-Content -LiteralPath (Join-Path $distDir "GRIDA_Offline.sha256") -Encoding ascii

$releaseRoot = Join-Path $projectRoot "release"
$releaseDir = Join-Path $releaseRoot "GRIDA_Offline_Windows"
$releaseZip = Join-Path $releaseRoot "GRIDA_Offline_Windows.zip"
New-Item -ItemType Directory -Path $releaseDir -Force | Out-Null
Copy-Item -LiteralPath $exePath -Destination $releaseDir -Force
Copy-Item -LiteralPath (Join-Path $distDir "GRIDA_Offline.sha256") -Destination $releaseDir -Force
Copy-Item -LiteralPath (Join-Path $projectRoot "OFFLINE_README.txt") -Destination $releaseDir -Force
Compress-Archive -Path (Join-Path $releaseDir "*") -DestinationPath $releaseZip -CompressionLevel Optimal -Force

Write-Host "완료: $exePath"
Write-Host "SHA256: $($hash.Hash)"
Write-Host "배포 ZIP: $releaseZip"

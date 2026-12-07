$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    $pythonPath = Join-Path $projectRoot '.build-env\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Сначала подготовьте .build-env по README.md.' }
    & npm run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    & $pythonPath scripts/build_icon.py
    if ($LASTEXITCODE -ne 0) { throw 'Icon build failed.' }
    & $pythonPath -m PyInstaller --noconfirm Trustberry.spec
    if ($LASTEXITCODE -ne 0) { throw 'Executable build failed.' }
    Copy-Item -LiteralPath (Join-Path $projectRoot 'assets\icon.ico') -Destination (Join-Path $projectRoot 'dist\Trustberry\Trustberry.ico')
    $shellObject = New-Object -ComObject WScript.Shell
    $shortcut = $shellObject.CreateShortcut((Join-Path $projectRoot 'Trustberry.lnk'))
    $shortcut.TargetPath = Join-Path $projectRoot 'dist\Trustberry\Trustberry.exe'
    $shortcut.WorkingDirectory = $projectRoot
    $shortcut.IconLocation = (Join-Path $projectRoot 'assets\icon.ico') + ',0'
    $shortcut.Description = 'Trustberry — локальная мастерская отзывов'
    $shortcut.Save()
} finally {
    Pop-Location
}

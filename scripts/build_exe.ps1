$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$distPath = Join-Path $repoRoot "dist"
$workPath = Join-Path $repoRoot "build\pyinstaller"
$executable = Join-Path $distPath "ULTRON-Orchestrator.exe"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python environment not found at $python. Create .venv and install requirements-dev.lock first."
}

New-Item -ItemType Directory -Path $distPath -Force | Out-Null
New-Item -ItemType Directory -Path $workPath -Force | Out-Null
$arguments = @(
    "--onefile",
    "--windowed",
    "--clean",
    "--noconfirm",
    "--name", "ULTRON-Orchestrator",
    "--distpath", $distPath,
    "--workpath", $workPath,
    "--specpath", $workPath,
    "--add-data", "$(Join-Path $repoRoot 'app\ui\index.html');app\ui",
    "--add-data", "$(Join-Path $repoRoot 'config\models.yaml');config",
    "--add-data", "$(Join-Path $repoRoot 'config\skills.yaml');config",
    "--hidden-import", "rag.retriever",
    "--hidden-import", "tools.windows_actions",
    "--hidden-import", "tools.windows_automation",
    "--hidden-import", "webview.platforms.edgechromium",
    "--hidden-import", "webview.platforms.winforms",
    "--collect-all", "chromadb",
    "--collect-all", "keyring",
    "--collect-all", "lancedb",
    "--collect-all", "litellm",
    "--collect-all", "pyarrow",
    "--collect-all", "uvicorn",
    "--collect-all", "webview",
    "--collect-all", "pythonnet",
    "--exclude-module", "onnxruntime",
    (Join-Path $repoRoot "launcher_desktop.py")
)

Push-Location $repoRoot
try {
    & $python -m PyInstaller @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE."
    }
    if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
        throw "The one-file executable was not generated at $executable."
    }

    $unexpectedEntries = @(
        Get-ChildItem -LiteralPath $distPath -Force |
            Where-Object { $_.FullName -ne $executable }
    )
    if ($unexpectedEntries.Count -gt 0) {
        $names = ($unexpectedEntries | ForEach-Object { $_.Name }) -join ", "
        throw "The dist directory contains unexpected entries: $names"
    }
    Write-Output "Desktop executable created: $executable"
}
finally {
    Pop-Location
}

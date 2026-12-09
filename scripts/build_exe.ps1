$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$distPath = Join-Path $repoRoot "dist"
$workPath = Join-Path $repoRoot "build\pyinstaller"
$executable = Join-Path $distPath "ULTRON-Orchestrator.exe"
$installerScript = Join-Path $repoRoot "installer\ultron_setup.iss"
$installerExecutable = Join-Path $distPath "Setup-ULTRON-Orchestrator.exe"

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

    $expectedEntries = @($executable, $installerExecutable)
    $unexpectedEntries = @(
        Get-ChildItem -LiteralPath $distPath -Force |
            Where-Object { $expectedEntries -notcontains $_.FullName }
    )
    if ($unexpectedEntries.Count -gt 0) {
        $names = ($unexpectedEntries | ForEach-Object { $_.Name }) -join ", "
        throw "The dist directory contains unexpected entries: $names"
    }
    Write-Output "Desktop executable created: $executable"

    $isccCommand = Get-Command -Name "ISCC.exe" -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    $isccPath = if ($isccCommand) { $isccCommand.Source } else { $null }
    if (-not $isccPath) {
        $isccCandidates = @()
        $programFilesX86 = [Environment]::GetEnvironmentVariable("ProgramFiles(x86)")
        if ($programFilesX86) {
            $isccCandidates += Join-Path -Path $programFilesX86 -ChildPath "Inno Setup 6\ISCC.exe"
        }
        if ($env:ProgramFiles) {
            $isccCandidates += Join-Path -Path $env:ProgramFiles -ChildPath "Inno Setup 6\ISCC.exe"
        }
        if ($env:LOCALAPPDATA) {
            $isccCandidates += Join-Path -Path $env:LOCALAPPDATA -ChildPath "Programs\Inno Setup 6\ISCC.exe"
        }
        $isccPath = $isccCandidates |
            Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
            Select-Object -First 1
    }

    if ($isccPath) {
        if (-not (Test-Path -LiteralPath $installerScript -PathType Leaf)) {
            throw "Inno Setup script not found at $installerScript."
        }
        if (Test-Path -LiteralPath $installerExecutable -PathType Leaf) {
            Remove-Item -LiteralPath $installerExecutable -Force
        }
        Write-Output "Compiling Windows installer with $isccPath"
        & $isccPath $installerScript
        if ($LASTEXITCODE -ne 0) {
            throw "Inno Setup compilation failed with exit code $LASTEXITCODE."
        }
        if (-not (Test-Path -LiteralPath $installerExecutable -PathType Leaf)) {
            throw "The Windows installer was not generated at $installerExecutable."
        }
        Write-Output "Windows installer created: $installerExecutable"
    }
    else {
        if (Test-Path -LiteralPath $installerExecutable -PathType Leaf) {
            Remove-Item -LiteralPath $installerExecutable -Force
        }
        Write-Warning "Inno Setup 6 (ISCC.exe) was not found. The portable executable is ready; install Inno Setup 6 or add ISCC.exe to PATH to generate the installer."
    }

    $unexpectedEntries = @(
        Get-ChildItem -LiteralPath $distPath -Force |
            Where-Object { $expectedEntries -notcontains $_.FullName }
    )
    if ($unexpectedEntries.Count -gt 0) {
        $names = ($unexpectedEntries | ForEach-Object { $_.Name }) -join ", "
        throw "The dist directory contains unexpected entries: $names"
    }
}
finally {
    Pop-Location
}

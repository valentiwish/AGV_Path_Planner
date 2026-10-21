# Prepare an isolated environment; never install into the system Python.
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Lock = Join-Path $Root 'requirements.lock.txt'
$Stamp = Join-Path $Root '.venv\.planner-requirements.sha256'

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): $Executable $($Arguments -join ' ')" }
}

try {
    if (-not (Test-Path -LiteralPath $Lock)) { throw "Dependency lock file is missing: $Lock" }
    if (-not (Test-Path -LiteralPath $Python)) {
        if (Test-Path -LiteralPath (Join-Path $Root '.venv')) {
            throw 'The existing .venv is incomplete. Move it aside, then retry; it was not overwritten.'
        }
        Write-Host '[SETUP] First launch: preparing Python 3.13 and project dependencies. Internet access may be required.'
        $Launcher = Get-Command py -CommandType Application -ErrorAction SilentlyContinue
        $HasPython = $false
        if ($Launcher) {
            try {
                & $Launcher.Source -3.13 -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))' 2>$null
                $HasPython = $LASTEXITCODE -eq 0
            } catch { $HasPython = $false }
        }
        if ($HasPython) {
            Invoke-Checked $Launcher.Source @('-3.13', '-m', 'venv', (Join-Path $Root '.venv'))
        } else {
            $Uv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
            if (-not $Uv) { throw 'Install Python 3.13 (with the py launcher) or uv, then double-click start_path_planner.bat again. See ENVIRONMENT.md.' }
            # Scope the managed interpreter and cache to this project and child processes.
            $PreviousPythonDir = $env:UV_PYTHON_INSTALL_DIR
            $PreviousCacheDir = $env:UV_CACHE_DIR
            try {
                $env:UV_PYTHON_INSTALL_DIR = Join-Path $Root '.runtime\python'
                $env:UV_CACHE_DIR = Join-Path $Root '.runtime\cache'
                Invoke-Checked $Uv.Source @('venv', '--python', '3.13.7', '--managed-python', '--seed', (Join-Path $Root '.venv'))
            } finally {
                $env:UV_PYTHON_INSTALL_DIR = $PreviousPythonDir
                $env:UV_CACHE_DIR = $PreviousCacheDir
            }
        }
    }
    & $Python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))'
    if ($LASTEXITCODE -ne 0) { throw 'Project environment requires a working Python 3.13. Move .venv aside and retry.' }
    $Expected = (Get-FileHash -LiteralPath $Lock -Algorithm SHA256).Hash
    $Installed = if (Test-Path -LiteralPath $Stamp) { (Get-Content -LiteralPath $Stamp -Raw).Trim() } else { '' }
    if ($Installed -ne $Expected) {
        Write-Host '[SETUP] Installing locked dependencies; failed installations can be retried by launching again.'
        Invoke-Checked $Python @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', $Lock)
        Invoke-Checked $Python @('-m', 'pip', 'check')
        Set-Content -LiteralPath $Stamp -Value $Expected -Encoding ASCII
    }
    Write-Host '[OK] Project environment is ready.'
    exit 0
} catch {
    Write-Host "[ERROR] Environment setup failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host 'Check the download/network error above, then retry. See ENVIRONMENT.md.'
    exit 1
}

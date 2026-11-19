# Prepare the project's virtual environment for the combined source service.
$ErrorActionPreference = 'Stop'
$Venv = Join-Path $PSScriptRoot '.venv'
$Python = Join-Path $Venv 'Scripts\python.exe'
$Stamp = Join-Path $Venv '.planner-requirements.sha256'
$Requirements = @(
    (Join-Path $PSScriptRoot 'wireless\requirements.txt')
    (Join-Path $PSScriptRoot 'optical\requirements.txt')
)
$CheckVersion = 'import sys; sys.exit(sys.version_info[:2] not in ((3, 12), (3, 13)) or sys.maxsize <= 2**32)'

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $Executable $($Arguments -join ' ')"
    }
}

function Test-Python([string]$Executable, [string[]]$Arguments) {
    try {
        & $Executable @Arguments -c $CheckVersion 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

function New-PlannerEnvironment {
    Write-Host '[SETUP] Creating the project virtual environment ...'
    $launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($launcher) {
        foreach ($version in @('-3.13', '-3.12')) {
            if (Test-Python $launcher.Source @($version)) {
                Invoke-Checked $launcher.Source @($version, '-m', 'venv', $Venv)
                return
            }
        }
    }

    foreach ($pathPython in (Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue)) {
        if ($pathPython.Source -notlike '*\Microsoft\WindowsApps\python.exe' -and (Test-Python $pathPython.Source)) {
            Invoke-Checked $pathPython.Source @('-m', 'venv', $Venv)
            return
        }
    }

    $uv = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $uv) { throw 'Install 64-bit Python 3.12 or 3.13, or install uv, then run the launcher again.' }
    $previousPythonDir = $env:UV_PYTHON_INSTALL_DIR
    try {
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot '.runtime\python'
        $cache = Join-Path $PSScriptRoot '.runtime\cache'
        Invoke-Checked $uv.Source @('venv', '--python', '3.13.7', '--managed-python', '--seed', '--cache-dir', $cache, $Venv)
    } finally {
        $env:UV_PYTHON_INSTALL_DIR = $previousPythonDir
    }
}

$sha256 = [System.Security.Cryptography.SHA256]::Create()
$mutex = $null
$locked = $false
try {
    $projectBytes = [System.Text.Encoding]::UTF8.GetBytes($PSScriptRoot.ToUpperInvariant())
    $projectHash = [BitConverter]::ToString($sha256.ComputeHash($projectBytes)).Replace('-', '')
    $mutex = [System.Threading.Mutex]::new($false, "Local\AGV_Path_Planner_SourceSetup_$projectHash")
    try { $locked = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $locked = $true }
    if (-not $locked) { throw 'Another Path Planner environment setup is already running.' }

    foreach ($requirement in $Requirements) {
        if (-not (Test-Path -LiteralPath $requirement -PathType Leaf)) {
            throw "Missing dependency manifest: $requirement"
        }
    }
    if (-not (Test-Path -LiteralPath $Venv)) { New-PlannerEnvironment }
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $Venv 'pyvenv.cfg') -PathType Leaf) -or
        -not (Test-Python $Python)) {
        throw "The existing .venv is incomplete or uses an unsupported Python. Move it aside and retry: $Venv"
    }

    $expected = ($Requirements | ForEach-Object {
        [BitConverter]::ToString($sha256.ComputeHash([System.IO.File]::ReadAllBytes($_))).Replace('-', '')
    }) -join '|'
    $installed = if (Test-Path -LiteralPath $Stamp -PathType Leaf) {
        [System.IO.File]::ReadAllText($Stamp).Trim()
    }
    if ($installed -ne $expected) {
        Write-Host '[SETUP] Installing source dependencies ...'
        Set-Content -LiteralPath $Stamp -Value 'incomplete' -Encoding ASCII
        Invoke-Checked $Python @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', $Requirements[0], '-r', $Requirements[1])
        Invoke-Checked $Python @('-m', 'pip', 'check')
        Set-Content -LiteralPath $Stamp -Value $expected -Encoding ASCII
    }
    Write-Host '[OK] Project environment is ready.'
    exit 0
} catch {
    Write-Host "[ERROR] Environment setup failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    if ($locked) { $mutex.ReleaseMutex() }
    if ($null -ne $mutex) { $mutex.Dispose() }
    $sha256.Dispose()
}

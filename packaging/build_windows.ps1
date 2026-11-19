param(
    [string]$DeployRoot = 'D:\Deploy',
    [string]$BuilderDir = (Join-Path $env:LOCALAPPDATA 'AGV_Path_Planner\build-venv'),
    [string]$PythonExe
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$DeployRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DeployRoot)
$BuilderDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuilderDir)
$Name = 'AGV_Path_Planner'
$ZipName = 'AGV_Path_Planner_Windows.zip'
$Entry = Join-Path $PSScriptRoot 'entrypoint.py'
$BuilderPython = Join-Path $BuilderDir 'Scripts\python.exe'
$StampPath = Join-Path $BuilderDir '.agv-build-stamp'
$PyInstallerRequirement = 'PyInstaller>=6.16,<7'
$Requirements = @('wireless\requirements.txt', 'optical\requirements.txt')
$Configs = @('wireless\configs\runtime_config.json', 'optical\configs\runtime_config.json')
$BuildId = [Guid]::NewGuid().ToString('N')
$Stage = Join-Path $DeployRoot ('.agv-path-planner-stage-' + $BuildId)

function Assert-ChildPath([string]$Path, [string]$Parent) {
    $absolute = [System.IO.Path]::GetFullPath($Path)
    $prefix = [System.IO.Path]::GetFullPath($Parent).TrimEnd('\', '/') + '\'
    if (-not $absolute.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing file operation outside ${Parent}: $absolute"
    }
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $Executable $($Arguments -join ' ')"
    }
}

function Initialize-Builder {
    $check = 'import sys; sys.exit(sys.version_info[:2] not in ((3, 12), (3, 13)) or sys.maxsize <= 2**32)'
    if (-not (Test-Path -LiteralPath $BuilderPython -PathType Leaf)) {
        if (Test-Path -LiteralPath $BuilderDir) {
            throw "Builder directory exists without Scripts\python.exe. Choose another -BuilderDir: $BuilderDir"
        }

        $projectPython = Join-Path $Root '.venv\Scripts\python.exe'
        $launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue
        if ($PythonExe) {
            Invoke-Checked $PythonExe @('-c', $check)
            Invoke-Checked $PythonExe @('-m', 'venv', $BuilderDir)
        } elseif (Test-Path -LiteralPath $projectPython -PathType Leaf) {
            Invoke-Checked $projectPython @('-c', $check)
            Invoke-Checked $projectPython @('-m', 'venv', $BuilderDir)
        } elseif ($launcher) {
            $version = foreach ($candidate in @('-3.12', '-3.13')) {
                try {
                    & $launcher.Source $candidate -c $check 2>$null
                    if ($LASTEXITCODE -eq 0) { $candidate; break }
                } catch { }
            }
            if (-not $version) { throw 'Install 64-bit Python 3.12 or 3.13, or pass -PythonExe.' }
            Invoke-Checked $launcher.Source @($version, '-m', 'venv', $BuilderDir)
        } else {
            throw 'Install 64-bit Python 3.12 or 3.13 with the Windows py launcher, or pass -PythonExe.'
        }
    }
    Invoke-Checked $BuilderPython @('-c', $check)

    $install = @('-m', 'pip', 'install', '--disable-pip-version-check', $PyInstallerRequirement)
    $stampParts = @('combined-planner-v1', $PyInstallerRequirement)
    foreach ($relativePath in $Requirements) {
        $path = Join-Path $Root $relativePath
        $install += @('-r', $path)
        $stampParts += (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
    }
    $expected = $stampParts -join '|'
    $installed = if (Test-Path -LiteralPath $StampPath -PathType Leaf) {
        [System.IO.File]::ReadAllText($StampPath)
    }
    if ($installed -ne $expected) { Invoke-Checked $BuilderPython $install }
    Invoke-Checked $BuilderPython @('-m', 'pip', 'check')
    Invoke-Checked $BuilderPython @('-m', 'PyInstaller', '--version')
    if ($installed -ne $expected) { [System.IO.File]::WriteAllText($StampPath, $expected) }
}

function Get-FreePort {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    try { return $listener.LocalEndpoint.Port }
    finally { $listener.Stop() }
}

function Confirm-SmokeTest([string]$Package) {
    $port = Get-FreePort
    $rdsPort = Get-FreePort
    $pusherPort = Get-FreePort
    foreach ($relativePath in $Configs) {
        $config = Get-Content -LiteralPath (Join-Path $Root $relativePath) -Raw -Encoding UTF8 | ConvertFrom-Json
        $config.rdsHost = '127.0.0.1'
        $config.rdsPort = $rdsPort
        $config.pusherGoHost = '127.0.0.1'
        $config.pusherGoPort = $pusherPort
        $config.listenHost = '127.0.0.1'
        $config.listenPort = $port
        $target = Join-Path $Package $relativePath
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        [System.IO.File]::WriteAllText($target, ($config | ConvertTo-Json -Depth 30))
    }

    $stdout = Join-Path $Stage 'smoke-stdout.log'
    $stderr = Join-Path $Stage 'smoke-stderr.log'
    $process = Start-Process -FilePath (Join-Path $Package "$Name.exe") -WorkingDirectory $Stage `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    try {
        $deadline = [DateTime]::UtcNow.AddSeconds(30)
        $probeError = 'The EXE exited before the first health request.'
        while ([DateTime]::UtcNow -lt $deadline -and -not $process.HasExited) {
            try {
                $health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 2
                if ($health.status -eq 'ok' -and $health.service -eq 'path-planner' -and
                    $health.socketRealtime.url -eq "http://127.0.0.1:$pusherPort") {
                    Write-Host "[OK] EXE health check passed on 127.0.0.1:$port"
                    return
                }
                $probeError = 'The health response did not match the service and loopback configuration.'
            } catch { $probeError = $_.Exception.Message }
            Start-Sleep -Milliseconds 300
        }
        $processState = if ($process.HasExited) { "Exit code: $($process.ExitCode)." } else { 'EXE still running.' }
        $details = Get-Content -LiteralPath $stdout, $stderr -Tail 20 | Out-String
        throw "EXE health check failed. $processState $probeError`n$details"
    } finally {
        if (-not $process.HasExited) {
            try { $process.Kill() }
            catch [System.InvalidOperationException] { if (-not $process.HasExited) { throw } }
        }
        $process.WaitForExit()
        $process.Dispose()
    }
}

function Move-ReleaseItem([string]$Source, [string]$Destination) {
    Assert-ChildPath $Source $DeployRoot
    Assert-ChildPath $Destination $DeployRoot
    if (Test-Path -LiteralPath $Source -PathType Container) {
        [System.IO.Directory]::Move($Source, $Destination)
    } else {
        [System.IO.File]::Move($Source, $Destination)
    }
}

function Publish-Release([string]$Package, [string]$ZipPath) {
    $publishDir = Join-Path $DeployRoot $Name
    $publishZip = Join-Path $DeployRoot $ZipName
    $archive = Join-Path $DeployRoot 'archive'
    $suffix = (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + $BuildId.Substring(0, 12)
    $moves = @()
    if (Test-Path -LiteralPath $publishDir) {
        $moves += @{ From = $publishDir; To = (Join-Path $archive "${Name}_$suffix") }
    }
    if (Test-Path -LiteralPath $publishZip) {
        $moves += @{ From = $publishZip; To = (Join-Path $archive "${Name}_Windows_$suffix.zip") }
    }
    if ($moves.Count) { New-Item -ItemType Directory -Force -Path $archive | Out-Null }
    $moves += @{ From = $Package; To = $publishDir }, @{ From = $ZipPath; To = $publishZip }

    $completed = 0
    try {
        foreach ($move in $moves) {
            Move-ReleaseItem $move.From $move.To
            $completed++
        }
    } catch {
        $publishError = $_
        for ($index = $completed - 1; $index -ge 0; $index--) {
            $move = $moves[$index]
            try { Move-ReleaseItem $move.To $move.From }
            catch { Write-Warning "Could not restore '$($move.From)' from '$($move.To)': $_" }
        }
        throw $publishError
    }
    Write-Host "[SUCCESS] Folder: $publishDir"
    Write-Host "[SUCCESS] ZIP:    $publishZip"
}

$mutex = [System.Threading.Mutex]::new($false, 'Local\AGV_Path_Planner_WindowsBuild')
$locked = $false
$stageCreated = $false
try {
    try { $locked = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $locked = $true }
    if (-not $locked) { throw 'Another AGV Path Planner build is already running.' }

    foreach ($path in @($Entry, (Join-Path $Root 'planner_entry.py')) +
        @($Requirements + $Configs | ForEach-Object { Join-Path $Root $_ })) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing build input: $path" }
    }

    Write-Host '[1/5] Preparing isolated packaging environment ...'
    Initialize-Builder

    Write-Host '[2/5] Freezing the combined wireless and optical service ...'
    $dist = Join-Path $Stage 'dist'
    $work = Join-Path $Stage 'work'
    Assert-ChildPath $Stage $DeployRoot
    New-Item -ItemType Directory -Force -Path $Stage | Out-Null
    $stageCreated = $true
    $arguments = @(
        '-m', 'PyInstaller', '--noconfirm', '--onedir', '--console', '--contents-directory', '.',
        '--name', $Name, '--distpath', $dist, '--workpath', $work, '--specpath', $work,
        '--paths', $Root, '--collect-submodules', 'uvicorn',
        '--collect-submodules', 'socketio', '--collect-submodules', 'engineio', $Entry
    )
    Invoke-Checked $BuilderPython $arguments
    $package = Join-Path $dist $Name

    Write-Host '[3/5] Checking the EXE on loopback ...'
    Confirm-SmokeTest $package
    foreach ($relativePath in $Configs) {
        Copy-Item -LiteralPath (Join-Path $Root $relativePath) -Destination (Join-Path $package $relativePath)
    }
    foreach ($mode in @('wireless', 'optical')) {
        $logs = Join-Path $package "$mode\logs"
        Assert-ChildPath $logs $Stage
        if (Test-Path -LiteralPath $logs) { Remove-Item -LiteralPath $logs -Recurse -Force }
    }

    $readme = @'
AGV Path Planner - Windows portable build

Copy the entire AGV_Path_Planner folder to the destination computer.
Edit wireless\configs\runtime_config.json and optical\configs\runtime_config.json.
The wireless config supplies the shared listen and connection addresses. Each
branch reads its own allowedAreaTypes. Keep the service addresses consistent.

Start AGV_Path_Planner.exe once. The service selects wireless when an active
request contains taskStatusMap and optical otherwise.
Check http://127.0.0.1:8011/health using your configured listenPort.
Logs are created under wireless\logs and optical\logs. Press Ctrl+C to stop.
The target computer needs 64-bit Windows. Python is included in the bundle.
'@
    [System.IO.File]::WriteAllText((Join-Path $package 'DEPLOY_README.txt'), $readme)

    Write-Host '[4/5] Creating ZIP ...'
    $zipPath = Join-Path $Stage $ZipName
    # Python's ZIP writer uses standard slash-separated entry names on both PowerShell versions.
    Invoke-Checked $BuilderPython @('-m', 'zipfile', '-c', $zipPath, $package)

    Write-Host '[5/5] Publishing verified deliverables ...'
    Publish-Release $package $zipPath
} catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    try {
        if ($stageCreated) {
            Assert-ChildPath $Stage $DeployRoot
            Remove-Item -LiteralPath $Stage -Recurse -Force -ErrorAction SilentlyContinue
        }
    } finally {
        if ($locked) { $mutex.ReleaseMutex() }
        $mutex.Dispose()
    }
}

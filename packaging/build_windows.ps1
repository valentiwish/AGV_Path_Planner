param(
    [string]$DeployRoot = 'D:\Deploy',
    [string]$BuilderDir = (Join-Path $env:LOCALAPPDATA 'AGV_Path_Planner\build-venv')
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$DeployRoot = [System.IO.Path]::GetFullPath($DeployRoot)
$BuilderDir = [System.IO.Path]::GetFullPath($BuilderDir)
$PublishDir = Join-Path $DeployRoot 'AGV_Path_Planner'
$PublishZip = Join-Path $DeployRoot 'AGV_Path_Planner_Windows.zip'
$Lock = Join-Path $Root 'requirements.lock.txt'
$Entry = Join-Path $PSScriptRoot 'entrypoint.py'
$BuilderPython = Join-Path $BuilderDir 'Scripts\python.exe'
$StampPath = Join-Path $BuilderDir '.agv-build-stamp'
$BuildId = [Guid]::NewGuid().ToString('N').Substring(0, 12)
$Stage = Join-Path $DeployRoot ('.agv-path-planner-stage-' + $BuildId)
$Dist = Join-Path $Stage 'dist'
$Work = Join-Path $Stage 'work'
$ZipPath = Join-Path $Stage 'AGV_Path_Planner_Windows.zip'
$BackupDir = $null
$BackupZip = $null

function Assert-ChildPath([string]$Path, [string]$Parent) {
    $resolved = [System.IO.Path]::GetFullPath($Path)
    $prefix = [System.IO.Path]::GetFullPath($Parent).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
    if (-not $resolved.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing file operation outside ${Parent}: $resolved"
    }
}

foreach ($Target in @($Stage, $PublishDir, $PublishZip)) {
    Assert-ChildPath $Target $DeployRoot
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $Executable $($Arguments -join ' ')"
    }
}
function Get-FreePort {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    try { return ([System.Net.IPEndPoint]$listener.LocalEndpoint).Port }
    finally { $listener.Stop() }
}
function Confirm-SmokeTest([string]$Folder) {
    $Exe = Join-Path $Folder 'AGV_Path_Planner.exe'
    $ConfigFile = Join-Path $Folder 'configs\runtime_config.json'
    $originalBytes = [System.IO.File]::ReadAllBytes($ConfigFile)
    $Config = Get-Content -LiteralPath $ConfigFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $port = Get-FreePort
    $Config.rdsHost = '127.0.0.1'
    $Config.rdsPort = (Get-FreePort)
    $Config.pusherGoHost = '127.0.0.1'
    $Config.pusherGoPort = (Get-FreePort)
    $Config.listenHost = '127.0.0.1'
    $Config.listenPort = $port
    $P = $null
    try {
        [System.IO.File]::WriteAllText($ConfigFile, ($Config | ConvertTo-Json -Depth 30), (New-Object System.Text.UTF8Encoding($false)))
        $P = Start-Process -FilePath $Exe -WorkingDirectory $Folder -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $Stage 'smoke-stdout.log') -RedirectStandardError (Join-Path $Stage 'smoke-stderr.log')
        $health = $null
        for ($i = 0; $i -lt 45; $i++) {
            Start-Sleep -Milliseconds 600
            $P.Refresh()
            if ($P.HasExited) { break }
            try {
                $health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 2
                if ($health.status -eq 'ok' -and $health.service -eq 'path-planner') { break }
            }
            catch { }
        }
        if ($null -eq $health -or $health.status -ne 'ok' -or $health.service -ne 'path-planner') {
            $stdout = if (Test-Path (Join-Path $Stage 'smoke-stdout.log')) { Get-Content (Join-Path $Stage 'smoke-stdout.log') -Tail 30 | Out-String } else { '' }
            $stderr = if (Test-Path (Join-Path $Stage 'smoke-stderr.log')) { Get-Content (Join-Path $Stage 'smoke-stderr.log') -Tail 30 | Out-String } else { '' }
            throw "Frozen EXE smoke test failed. Stdout: $stdout; Stderr: $stderr"
        }
        Write-Host "[OK] EXE health check passed on 127.0.0.1:$port" -ForegroundColor Green
    }
    finally {
        if ($null -ne $P) {
            $P.Refresh()
            if (-not $P.HasExited) { Stop-Process -Id $P.Id -Force -ErrorAction SilentlyContinue }
            try { $P.WaitForExit(4000) | Out-Null } catch {}
        }
        [System.IO.File]::WriteAllBytes($ConfigFile, $originalBytes)
        # The test uses only loopback endpoints and leaves no test logs in the deliverable.
        $SmokeLogs = Join-Path $Folder 'logs'
        Assert-ChildPath $SmokeLogs $Stage
        Remove-Item -LiteralPath $SmokeLogs -Recurse -Force -ErrorAction SilentlyContinue
    }
}

try {
    Write-Host "=== AGV Path Planner Windows build ==="
    Write-Host "Source: $Root"
    Write-Host "Target: $PublishDir"
    if (-not (Test-Path $Lock) -or -not (Test-Path $Entry)) { throw 'Missing build entrypoint or dependency lock file.' }
    New-Item -ItemType Directory -Force -Path $DeployRoot | Out-Null

    Write-Host "[1/5] Preparing isolated packaging environment ..."
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try { $LockHash = [BitConverter]::ToString($sha.ComputeHash([System.IO.File]::ReadAllBytes($Lock))).Replace('-', '') }
    finally { $sha.Dispose() }
    $ExpectedStamp = "$LockHash|pyinstaller>=6.16,<7|python3.13"
    if (-not (Test-Path $BuilderPython)) {
        Invoke-Checked 'py' @('-3.13', '-m', 'venv', $BuilderDir)
    }
    $stamp = if (Test-Path $StampPath) { [System.IO.File]::ReadAllText($StampPath) } else { '' }
    if ($stamp -ne $ExpectedStamp) {
        Invoke-Checked $BuilderPython @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', $Lock, 'pyinstaller>=6.16,<7')
        [System.IO.File]::WriteAllText($StampPath, $ExpectedStamp)
    }
    Invoke-Checked $BuilderPython @('-m', 'PyInstaller', '--version')

    New-Item -ItemType Directory -Force -Path $Dist, $Work | Out-Null
    Write-Host "[2/5] Freezing service and all dependencies ..."
    $PyInstallerArguments = @(
        '-m', 'PyInstaller', '--noconfirm', '--clean',
        '--onedir', '--console', '--contents-directory', '.',
        '--name', 'AGV_Path_Planner',
        '--distpath', $Dist, '--workpath', $Work, '--specpath', $Work,
        '--paths', $Root,
        '--paths', (Join-Path $Root 'rds_http_interface_package'),
        '--collect-submodules', 'uvicorn',
        '--collect-submodules', 'rds_http_interface_package',
        '--collect-submodules', 'socketio',
        '--collect-submodules', 'engineio',
        '--collect-all', 'imageio_ffmpeg',
        '--hidden-import', 'interface_active_planning',
        '--hidden-import', 'interface_logging',
        '--hidden-import', 'interface_realtime_snapshot',
        '--hidden-import', 'interface_result_callback',
        '--hidden-import', 'interface_socketio_realtime',
        '--hidden-import', 'interface_start_planning_notify',
        '--hidden-import', 'planner_settings',
        $Entry
    )
    Invoke-Checked $BuilderPython $PyInstallerArguments
    $Package = Join-Path $Dist 'AGV_Path_Planner'
    $Exe = Join-Path $Package 'AGV_Path_Planner.exe'
    if (-not (Test-Path $Exe)) { throw "PyInstaller did not produce $Exe" }

    New-Item -ItemType Directory -Force -Path (Join-Path $Package 'configs') | Out-Null
    Copy-Item -LiteralPath (Join-Path $Root 'configs\runtime_config.json') -Destination (Join-Path $Package 'configs\runtime_config.json')
    $Readme = @'
AGV Path Planner - Windows portable build

1. Copy the ENTIRE AGV_Path_Planner folder to the destination computer.
2. Edit configs\runtime_config.json: rdsHost/rdsPort, pusherGoHost/pusherGoPort, listenHost/listenPort.
3. Double-click AGV_Path_Planner.exe. Keep the console open while running.
4. Check http://127.0.0.1:8011/health (use configured listenPort if changed).
5. Allow inbound TCP access to listenPort on Windows Firewall if other computers connect.
6. Logs are generated in the logs folder adjacent to the EXE.
7. Stop by pressing Ctrl+C. This is a foreground application, NOT a registered Windows Service.

Only Windows 64-bit builds are supported. Built on Python 3.13.
Source application and algorithms are NOT bundled as editable .py files.
'@
    [System.IO.File]::WriteAllText((Join-Path $Package 'DEPLOY_README.txt'), $Readme, (New-Object System.Text.UTF8Encoding($false)))

    Write-Host "[3/5] Offline (loopback-only) EXE smoke test ..."
    Confirm-SmokeTest $Package

    Write-Host "[4/5] Compressing Windows deliverable ..."
    Compress-Archive -LiteralPath $Package -DestinationPath $ZipPath -CompressionLevel Optimal -Force
    if (-not (Test-Path $ZipPath)) { throw 'ZIP not created.' }

    Write-Host "[5/5] Publishing verified deliverable ..."
    # A rebuild archives prior deployments rather than silently deleting config changes or logs.
    if ((Test-Path $PublishDir) -or (Test-Path $PublishZip)) {
        $ArchiveRoot = Join-Path $DeployRoot 'archive'
        New-Item -ItemType Directory -Force $ArchiveRoot | Out-Null
        $suffix = Get-Date -Format 'yyyyMMdd_HHmmss'
        if (Test-Path $PublishDir) {
            $BackupDir = Join-Path $ArchiveRoot ("AGV_Path_Planner_" + $suffix + '_' + $BuildId)
            Assert-ChildPath $BackupDir $DeployRoot
            Move-Item -LiteralPath $PublishDir -Destination $BackupDir
        }
        if (Test-Path $PublishZip) {
            $BackupZip = Join-Path $ArchiveRoot ("AGV_Path_Planner_Windows_" + $suffix + '_' + $BuildId + '.zip')
            Assert-ChildPath $BackupZip $DeployRoot
            Move-Item -LiteralPath $PublishZip -Destination $BackupZip
        }
    }
    try {
        Move-Item -LiteralPath $Package -Destination $PublishDir
        Move-Item -LiteralPath $ZipPath -Destination $PublishZip
    }
    catch {
        if ((-not (Test-Path $PublishDir)) -and $BackupDir -and (Test-Path $BackupDir)) { Move-Item -LiteralPath $BackupDir -Destination $PublishDir }
        if ((-not (Test-Path $PublishZip)) -and $BackupZip -and (Test-Path $BackupZip)) { Move-Item -LiteralPath $BackupZip -Destination $PublishZip }
        throw
    }
    Write-Host "[SUCCESS] Folder: $PublishDir" -ForegroundColor Green
    Write-Host "[SUCCESS] ZIP:    $PublishZip" -ForegroundColor Green
    Write-Host "[SUCCESS] Config is editable; existing source files were not modified." -ForegroundColor Green
    exit 0
}
catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
finally {
    # Only remove our uniquely named disposable staging directory.
    if (Test-Path $Stage) {
        Assert-ChildPath $Stage $DeployRoot
        Remove-Item -LiteralPath $Stage -Force -Recurse -ErrorAction SilentlyContinue
    }
}

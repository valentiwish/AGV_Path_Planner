[CmdletBinding()]
param(
    [string]$LogFile = '',
    [string]$LogLevel = 'INFO',
    [switch]$NoCallback
)

$ErrorActionPreference = 'Stop'
$setup = Join-Path $PSScriptRoot 'setup_environment.ps1'
$service = Join-Path $PSScriptRoot 'wireless\start_path_planner.ps1'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

try {
    foreach ($path in @($setup, $service) + @(
        'planner_entry.py', 'rms_topology.py', 'wireless\configs\runtime_config.json', 'optical\configs\runtime_config.json' |
            ForEach-Object { Join-Path $PSScriptRoot $_ }
    )) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing startup file: $path" }
    }
    & $setup
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host 'Starting the combined Path Planner service. Press Ctrl+C to stop.'
    $savedEnvironment = @{}
    foreach ($name in @('PYTHONUTF8', 'RDS_BASE_URL', 'PUSHERGO_URL', 'RDS_CALLBACK_DISABLED', 'RDS_LOG_FILE', 'RDS_LOG_LEVEL')) {
        $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name)
    }
    Push-Location
    try {
        $env:PYTHONUTF8 = '1'
        & $service @PSBoundParameters -PythonExe $python
        exit $LASTEXITCODE
    } finally {
        Pop-Location
        foreach ($name in $savedEnvironment.Keys) {
            if ($null -eq $savedEnvironment[$name]) {
                [Environment]::SetEnvironmentVariable($name, [NullString]::Value)
            } else {
                [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name])
            }
        }
    }
} catch {
    Write-Host "[ERROR] Startup failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

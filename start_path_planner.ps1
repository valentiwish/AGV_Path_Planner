# 启动 Path Planner HTTP 服务；地址和区域类型统一配置在 configs/runtime_config.json。

param(
    [string]$LogFile = "",
    [string]$LogLevel = "INFO",
    [switch]$NoCallback
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$ConfigPath = Join-Path $Root 'configs\runtime_config.json'
$Config = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($Key in @('rdsHost', 'pusherGoHost', 'listenHost')) {
    if ([string]::IsNullOrWhiteSpace($Config.$Key)) { throw "runtime_config.json: $Key is required" }
}
foreach ($Key in @('rdsPort', 'pusherGoPort', 'listenPort')) {
    $Value = $Config.$Key
    if ((($Value -isnot [int]) -and ($Value -isnot [long])) -or $Value -lt 1 -or $Value -gt 65535) {
        throw "runtime_config.json: $Key must be an integer between 1 and 65535"
    }
}

$env:RDS_BASE_URL = "http://$($Config.rdsHost):$($Config.rdsPort)"
$env:PUSHERGO_URL = "http://$($Config.pusherGoHost):$($Config.pusherGoPort)"
if ($NoCallback) {
    $env:RDS_CALLBACK_DISABLED = "1"
} else {
    Remove-Item Env:\RDS_CALLBACK_DISABLED -ErrorAction SilentlyContinue
}
if ($LogFile) {
    $env:RDS_LOG_FILE = $LogFile
    $env:RDS_LOG_LEVEL = $LogLevel
}

Write-Host "RDS_BASE_URL        = $env:RDS_BASE_URL"
Write-Host "PUSHERGO_URL        = $env:PUSHERGO_URL"
Write-Host "RDS_CALLBACK_DISABLED = $(if ($NoCallback) {'1'} else {'0'})"
Write-Host "listen              = $($Config.listenHost):$($Config.listenPort)"
if ($LogFile) { Write-Host "log file            = $LogFile" }

$ProjectPython = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $ProjectPython)) {
    throw 'Project environment is missing. Run setup_environment.ps1 or start_path_planner.bat first.'
}
& $ProjectPython -m uvicorn rds_http_interface_package.interface_server:app --app-dir "$Root\rds_http_interface_package" --host $Config.listenHost --port $Config.listenPort
exit $LASTEXITCODE

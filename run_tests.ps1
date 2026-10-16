# Run all checks with the project's isolated Python environment.
$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot
$ProjectPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $ProjectPython)) {
    throw 'Project .venv is missing. Create it and install requirements.txt first.'
}
Push-Location $ProjectRoot
try {
    $ReportsDirectory = Join-Path $ProjectRoot '.test_artifacts'
    New-Item -ItemType Directory -Path $ReportsDirectory -Force | Out-Null
    $TestReport = Join-Path $ReportsDirectory ('test-report-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + '.txt')
    & $ProjectPython -X utf8 -B -m pip check 2>&1 | Tee-Object -FilePath $TestReport
    if ($LASTEXITCODE -ne 0) { throw 'Installed dependency consistency check failed.' }
    & $ProjectPython -X utf8 -B -m unittest discover -s tests -p 'test_*.py' -v 2>&1 | Tee-Object -FilePath $TestReport -Append
    if ($LASTEXITCODE -ne 0) { throw 'Automated tests failed. Check .test_artifacts for service logs.' }
    Write-Host "Test report: $TestReport"
} finally {
    Pop-Location
}

param(
    [switch]$Inference
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$DataDir = Join-Path $RepoRoot "data"
$LogFile = Join-Path $DataDir "scheduled_runs.log"

if (-not (Test-Path $DataDir)) {
    New-Item -ItemType Directory -Path $DataDir -Force | Out-Null
}

$Timestamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$ArgsList = @("-m", "furats", "check-apis", "--json")
if ($Inference) {
    $ArgsList += "--inference"
}

Push-Location $RepoRoot
try {
    $Output = & $PythonExe @ArgsList 2>&1 | Out-String
    $ExitCode = $LASTEXITCODE
    Add-Content -Path $LogFile -Value "=== $Timestamp (exit=$ExitCode) ==="
    Add-Content -Path $LogFile -Value $Output.Trim()
    Write-Output $Output.Trim()
    exit $ExitCode
} finally {
    Pop-Location
}

param(
    [int]$IntervalMinutes = 30,
    [string]$TaskName = "FUrATS-API-HealthCheck",
    [switch]$Inference
)

$ErrorActionPreference = "Stop"
$ScriptPath = Join-Path $PSScriptRoot "run_api_health_check.ps1"
$ArgString = "-NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`""
if ($Inference) {
    $ArgString += " -Inference"
}

$Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $ArgString
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes) `
    -RepetitionDuration (New-TimeSpan -Days 365)
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings `
    -Description "Periodic API health check for f_ur_ats LLM provider keys and model catalogs." -Force

Write-Host "Registered Windows Scheduled Task '$TaskName' running every $IntervalMinutes minutes."

param(
    [string]$TaskHourly = "ABU-US500-Hourly-Signal",
    [string]$TaskStartup = "ABU-US500-StartupCatchup",
    [string]$CmdPath = "C:\Users\zuoho\code\abu_free\scripts\windows\run_us500_hourly_signal.cmd"
)

$quotedCmd = '"' + $CmdPath + '"'

schtasks /Create /TN $TaskHourly /TR $quotedCmd /SC DAILY /ST 00:00 /RI 60 /DU 24:00 /RU SYSTEM /RL HIGHEST /F | Out-Null
schtasks /Create /TN $TaskStartup /TR $quotedCmd /SC ONSTART /RU SYSTEM /RL HIGHEST /F | Out-Null

Write-Output "Registered tasks:"
Write-Output " - $TaskHourly"
Write-Output " - $TaskStartup"

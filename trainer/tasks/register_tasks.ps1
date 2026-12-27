# Register the Windows scheduled tasks for the trainer (run in PowerShell on the GPU host).
# Adjust the paths if the repository is not at the location below.

$RepoTrainer = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Src = Join-Path $RepoTrainer 'src'

# Daily training at 05:00 local time
$dailyAction = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$Src\run_daily_training.ps1`"" `
    -WorkingDirectory $RepoTrainer
$dailyTrigger = New-ScheduledTaskTrigger -Daily -At '05:00'
$dailySettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'WeatherML-DailyTrain' -Action $dailyAction -Trigger $dailyTrigger `
    -Settings $dailySettings -Description 'Daily weather-ML training: NEXRAD gridding, Stage 1 LightGBM, Stage 2 U-Net, LM Studio VRAM handoff.'

# Hourly live inference + scoring at :15 past each hour
$inferAction = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$Src\run_hourly_inference.ps1`"" `
    -WorkingDirectory $RepoTrainer
$inferTrigger = New-ScheduledTaskTrigger -Daily -At '00:15'
$inferTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '00:15' `
    -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 1)).Repetition
$inferSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'WeatherML-HourlyInfer' -Action $inferAction -Trigger $inferTrigger `
    -Settings $inferSettings -Description 'Hourly CPU live inference + retrospective scoring + anomaly logging for weather-ML (does not touch LM Studio).'

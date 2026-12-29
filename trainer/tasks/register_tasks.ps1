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
    -Settings $dailySettings -Force `
    -Description 'Daily weather-ML training: NEXRAD gridding, Stage 1 LightGBM, Stage 2 U-Net, LM Studio VRAM handoff.'

# 10-minute live inference + scoring at :07, :17, :27, :37, :47, :57 past each hour
# (TaskName 'WeatherML-HourlyInfer' and run_hourly_inference.ps1 are kept for in-place re-registration)
$inferAction = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$Src\run_hourly_inference.ps1`"" `
    -WorkingDirectory $RepoTrainer
$inferTrigger = New-ScheduledTaskTrigger -Daily -At '00:07'
$inferTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '00:07' `
    -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Days 1)).Repetition
$inferSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 8) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'WeatherML-HourlyInfer' -Action $inferAction -Trigger $inferTrigger `
    -Settings $inferSettings -Force `
    -Description '10-minute CPU live inference + bounded catch-up + retrospective verification for weather-ML (does not touch LM Studio).'

# Orphaned train.lock + LM Studio reload watchdog every 15 minutes
$watchdogAction = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$Src\watchdog_training_lock.ps1`"" `
    -WorkingDirectory $RepoTrainer
$watchdogTrigger = New-ScheduledTaskTrigger -Daily -At '00:05'
$watchdogTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '00:05' `
    -RepetitionInterval (New-TimeSpan -Minutes 15) -RepetitionDuration (New-TimeSpan -Days 1)).Repetition
$watchdogSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'WeatherML-LockWatchdog' -Action $watchdogAction -Trigger $watchdogTrigger `
    -Settings $watchdogSettings -Force `
    -Description '15-minute watchdog that cleans orphaned WeatherML train.lock files and reloads LM Studio if daily training was terminated externally.'

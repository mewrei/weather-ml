# Register the Windows scheduled tasks for the trainer (run in PowerShell on the GPU host).
# Adjust the paths if the repository is not at the location below.
# Tasks stay Interactive so they can read the mapped data share and the user profile
# (Git, uv, LM Studio). They start through the venv pythonw.exe and run_hidden.py so
# Task Scheduler does not flash a console window on the desktop.

$RepoTrainer = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Src = Join-Path $RepoTrainer 'src'
$Launcher = Join-Path $PSScriptRoot 'run_hidden.py'
if (-not (Test-Path -LiteralPath $Launcher)) {
    throw "Windowless launcher not found: $Launcher"
}
$Launcher = (Resolve-Path -LiteralPath $Launcher).Path

. (Join-Path $Src 'load_env.ps1')
Import-WeatherMlEnv | Out-Null

function Resolve-WeatherMlPythonw {
    $candidates = New-Object System.Collections.Generic.List[string]
    $python = Get-WeatherMlPython
    if ($python) {
        $pythonDir = Split-Path -Parent $python
        if ($pythonDir) { [void]$candidates.Add((Join-Path $pythonDir 'pythonw.exe')) }
    }
    [void]$candidates.Add((Join-Path $RepoTrainer '.venv\Scripts\pythonw.exe'))
    $repoRoot = Split-Path -Parent $RepoTrainer
    if ($repoRoot) { [void]$candidates.Add((Join-Path $repoRoot '.venv\Scripts\pythonw.exe')) }
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    throw 'pythonw.exe not found. Create the trainer virtualenv (.venv) before registering scheduled tasks.'
}

$Pythonw = Resolve-WeatherMlPythonw

# Daily training at 05:00 local time
$dailyAction = New-ScheduledTaskAction -Execute $Pythonw `
    -Argument "`"$Launcher`" `"$Src\run_daily_training.ps1`"" `
    -WorkingDirectory $RepoTrainer
$dailyTrigger = New-ScheduledTaskTrigger -Daily -At '05:00'
$dailySettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'WeatherML-DailyTrain' -Action $dailyAction -Trigger $dailyTrigger `
    -Settings $dailySettings -Force `
    -Description 'Daily weather-ML training: NEXRAD gridding, Stage 1 LightGBM, Stage 2 U-Net, LM Studio VRAM handoff.'

# 10-minute live inference + scoring at :07, :17, :27, :37, :47, :57 past each hour
# (TaskName 'WeatherML-HourlyInfer' and run_hourly_inference.ps1 are kept for in-place re-registration)
$inferAction = New-ScheduledTaskAction -Execute $Pythonw `
    -Argument "`"$Launcher`" `"$Src\run_hourly_inference.ps1`"" `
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
$watchdogAction = New-ScheduledTaskAction -Execute $Pythonw `
    -Argument "`"$Launcher`" `"$Src\watchdog_training_lock.ps1`"" `
    -WorkingDirectory $RepoTrainer
$watchdogTrigger = New-ScheduledTaskTrigger -Daily -At '00:05'
$watchdogTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '00:05' `
    -RepetitionInterval (New-TimeSpan -Minutes 15) -RepetitionDuration (New-TimeSpan -Days 1)).Repetition
$watchdogSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'WeatherML-LockWatchdog' -Action $watchdogAction -Trigger $watchdogTrigger `
    -Settings $watchdogSettings -Force `
    -Description '15-minute watchdog that cleans orphaned WeatherML train.lock files and reloads LM Studio if daily training was terminated externally.'

# Overnight LM Studio load at 22:00 local time (no-op unless WEATHER_ML_LMSTUDIO_SCHEDULE=1)
$nightAction = New-ScheduledTaskAction -Execute $Pythonw `
    -Argument "`"$Launcher`" `"$Src\run_lmstudio_night.ps1`"" `
    -WorkingDirectory $RepoTrainer
$nightTrigger = New-ScheduledTaskTrigger -Daily -At '22:00'
$nightSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'WeatherML-LMStudioNight' -Action $nightAction -Trigger $nightTrigger `
    -Settings $nightSettings -Force `
    -Description 'Overnight LM Studio load: start the existing server if needed and load the configured model with no TTL.'

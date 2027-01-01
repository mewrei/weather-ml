<#
  Periodic lock & LM Studio watchdog for the GPU host (runs every 15 minutes via Task Scheduler).
  If run_daily_training.ps1 is killed externally (e.g. ExecutionTimeLimit, OOM, reboot) while holding
  cache\train.lock after unloading LM Studio, this watchdog detects that the lock's owner PID is gone
  (or heartbeat >= 4 h stale), reloads LM Studio from cache\lmstudio_restore.json, deletes the orphaned
  lock, and emits a recovery notification. When WEATHER_ML_LMSTUDIO_SCHEDULE=1, the model is restored
  only inside the overnight window; daytime recovery just clears the lock and manifest.
#>
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'load_env.ps1')
Import-WeatherMlEnv | Out-Null
$Root        = Get-WeatherMlRoot
$LogDir      = Get-WeatherMlLogDir -Root $Root
$LogFile     = Join-Path $LogDir 'lock_watchdog.log'
$LockFile    = Join-Path $Root 'cache\train.lock'
$RestoreFile = Join-Path $Root 'cache\lmstudio_restore.json'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Log([string]$m) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

if ((Test-Path -LiteralPath $LogFile) -and ((Get-Item -LiteralPath $LogFile).Length -gt 2MB)) {
    $keep = Get-Content -LiteralPath $LogFile -Tail 5000
    Set-Content -LiteralPath $LogFile -Value $keep -Encoding utf8
}

$state = Get-WeatherMlLockState -LockFile $LockFile -MaxHours 4.0
if ($state.Active) {
    Invoke-WeatherMlNotify -Root $Root -Component 'lock_watchdog' -Status 'training_active' -ExitCode 0
    exit 0
}

if ($state.Exists -or (Test-Path -LiteralPath $RestoreFile)) {
    $res = Repair-WeatherMlOrphanedLock -Root $Root -LogFn ${function:Log} -MaxHours 4.0
    if ($res.Repaired) {
        Log ("Watchdog recovery complete (reason={0}, reloadedModels={1})." -f $res.State.Reason, $res.ReloadedModels)
    }
    exit 0
}

Invoke-WeatherMlNotify -Root $Root -Component 'lock_watchdog' -Status 'ok' -ExitCode 0
exit 0

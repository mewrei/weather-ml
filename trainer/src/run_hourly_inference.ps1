<#
  10-minute live weather-ML inference wrapper for the GPU host (script name retained for in-place task re-registration).
  Runs infer_live.py on CPU (LM Studio / GPU untouched), logs unbuffered output to logs\hourly_infer.log.
  If train.lock is orphaned (owner PID dead or heartbeat >= 4 h old), recovers LM Studio and removes the
  orphaned lock immediately instead of skipping inference for up to 4 hours.
  Paths and the data share come from .env (see .env.example).
#>
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'load_env.ps1')
Import-WeatherMlEnv | Out-Null
$Root        = Get-WeatherMlRoot
$Python      = Get-WeatherMlPython -Root $Root
$Script      = Join-Path $PSScriptRoot 'infer_live.py'
$LogDir      = Get-WeatherMlLogDir -Root $Root
$LogFile     = Join-Path $LogDir 'hourly_infer.log'
$LockFile    = Join-Path $Root 'cache\train.lock'
$RestoreFile = Join-Path $Root 'cache\lmstudio_restore.json'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Log([string]$m) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

# trim log if > 5 MB (keep the newest ~2 MB)
if ((Test-Path -LiteralPath $LogFile) -and ((Get-Item -LiteralPath $LogFile).Length -gt 5MB)) {
    $keep = Get-Content -LiteralPath $LogFile -Tail 12000
    Set-Content -LiteralPath $LogFile -Value $keep -Encoding utf8
    Log "hourly_infer.log trimmed (> 5 MB)."
}

Log "=== hourly inference start ==="

$lockState = Get-WeatherMlLockState -LockFile $LockFile -MaxHours 4.0
if ($lockState.Active) {
    Log ("SKIP: training lock active ({0}, PID {1}, process={2}, age {3} min). Exiting 0." -f $LockFile, $lockState.OwnerPid, $lockState.ProcessName, $lockState.AgeMinutes)
    exit 0
}
if ($lockState.Exists -or (Test-Path -LiteralPath $RestoreFile)) {
    Repair-WeatherMlOrphanedLock -Root $Root -LogFn ${function:Log} -MaxHours 4.0 | Out-Null
}

if (-not (Test-Path -LiteralPath $Python)) {
    Log "ERROR: Python interpreter not found at $Python (set WEATHER_ML_PYTHON or create .venv)."
    Log "=== hourly inference end (exit 4) ==="
    exit 4
}

if (-not (Test-WeatherMlData 'live')) {
    foreach ($r in Get-WeatherMlDataRoots) {
        Log "$r not accessible; trying 'net use' with cached credentials."
        & net.exe use $r /persistent:yes 2>&1 | ForEach-Object { Log "  net use: $_" }
    }
    if (-not (Test-WeatherMlData 'live')) {
        Log ("WARNING: weather-ml data root not reachable (WEATHER_ML_DATA_ROOT / WEATHER_ML_DATA_ROOT_FALLBACK); running anyway so the failure is logged.")
    }
}

$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONUNBUFFERED = '1'
$runStartUtc = (Get-Date).ToUniversalTime()
$sw = [Diagnostics.Stopwatch]::StartNew()
& $Python -u -W ignore $Script @args 2>&1 | ForEach-Object {
    Add-Content -Path $LogFile -Value ("  " + "$_") -Encoding utf8
}
$rc = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 1 }
Log ("infer_live.py exit code {0} in {1:n1}s" -f $rc, $sw.Elapsed.TotalSeconds)
if ($rc -ne 0) {
    $hbFile = Join-Path $LogDir 'heartbeat_inference.json'
    $pythonHandledHeartbeat = (Test-Path -LiteralPath $hbFile) -and ((Get-Item -LiteralPath $hbFile).LastWriteTimeUtc -ge $runStartUtc.AddSeconds(-2))
    if (-not $pythonHandledHeartbeat) {
        Invoke-WeatherMlNotify -Root $Root -Component 'inference' -Status 'failed' -ExitCode $rc -Alert -Severity 'error' `
            -Title "WeatherML hourly inference crashed (exit $rc)" `
            -Message ("infer_live.py exited with code {0} before writing heartbeat_inference.json; check hourly_infer.log." -f $rc)
    }
}
Log "=== hourly inference end (exit $rc) ==="
exit $rc

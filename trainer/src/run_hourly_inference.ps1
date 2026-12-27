<#
  Hourly live weather-ML inference wrapper for the GPU host.
  Runs infer_live.py on CPU (LM Studio / GPU untouched), logs to logs\hourly_infer.log.
  Paths and the data share come from .env (see .env.example).
#>
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'load_env.ps1')
Import-WeatherMlEnv | Out-Null
$Root     = Get-WeatherMlRoot
if ($env:WEATHER_ML_PYTHON) { $Python = $env:WEATHER_ML_PYTHON }
else { $Python = Join-Path $Root '.venv\Scripts\python.exe' }
$Script   = Join-Path $PSScriptRoot 'infer_live.py'
$LogDir   = Join-Path $Root 'logs'
$LogFile  = Join-Path $LogDir 'hourly_infer.log'
$LockFile = Join-Path $Root 'cache\train.lock'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Log([string]$m) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

# trim log if > 5 MB (keep the newest ~2 MB)
if ((Test-Path $LogFile) -and ((Get-Item $LogFile).Length -gt 5MB)) {
    $keep = Get-Content $LogFile -Tail 12000
    Set-Content -Path $LogFile -Value $keep -Encoding utf8
    Log "hourly_infer.log trimmed (> 5 MB)."
}

Log "=== hourly inference start ==="

if (Test-Path $LockFile) {
    $age = (Get-Date) - (Get-Item $LockFile).LastWriteTime
    if ($age.TotalHours -lt 4) {
        Log ("SKIP: training lock present ({0}, age {1} min). Exiting 0." -f $LockFile, [int]$age.TotalMinutes)
        exit 0
    }
    Log ("train.lock is older than 4 h (age {0} min); treating as stale and continuing." -f [int]$age.TotalMinutes)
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
$sw = [Diagnostics.Stopwatch]::StartNew()
$out = & $Python -W ignore $Script @args 2>&1
$rc = $LASTEXITCODE
foreach ($l in $out) { Add-Content -Path $LogFile -Value ("  " + "$l") -Encoding utf8 }
Log ("infer_live.py exit code {0} in {1:n1}s" -f $rc, $sw.Elapsed.TotalSeconds)
Log "=== hourly inference end ==="
exit $rc

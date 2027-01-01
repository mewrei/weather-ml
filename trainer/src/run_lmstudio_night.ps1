<#
  Overnight LM Studio loader for the GPU host.
  When WEATHER_ML_LMSTUDIO_SCHEDULE=1, ensures the LM Studio server is running
  (existing bind/port are left unchanged) and loads the configured model with no TTL.
  Skips when the schedule flag is off, when started outside the overnight window,
  or when the training lock is held. Idempotent if the model is already loaded.
  Paths come from .env (see .env.example).
#>
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'load_env.ps1')
Import-WeatherMlEnv | Out-Null
$Root        = Get-WeatherMlRoot
$LogDir      = Get-WeatherMlLogDir -Root $Root
$LogFile     = Join-Path $LogDir 'lmstudio_night.log'
$LockFile    = Join-Path $Root 'cache\train.lock'
$RestoreFile = Join-Path $Root 'cache\lmstudio_restore.json'
$Lms         = Get-WeatherMlLmsPath
$Model       = Get-WeatherMlLmStudioModel
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Log([string]$m) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    Write-Output $line
}

if ((Test-Path -LiteralPath $LogFile) -and ((Get-Item -LiteralPath $LogFile).Length -gt 2MB)) {
    $keep = Get-Content -LiteralPath $LogFile -Tail 5000
    Set-Content -LiteralPath $LogFile -Value $keep -Encoding utf8
}

function Get-LmsText([string[]]$LmsArgs) {
    return ((& $Lms @LmsArgs 2>&1) | ForEach-Object { "$_" }) -join [Environment]::NewLine
}

function Test-LmsServerRunning {
    try {
        $raw = Get-LmsText @('server', 'status', '--json', '--quiet')
        if ($raw -and $raw.Trim()) {
            try {
                $parsed = $raw | ConvertFrom-Json
                if ($null -ne $parsed -and $null -ne $parsed.running) {
                    return [bool]$parsed.running
                }
            } catch {}
        }
    } catch {}
    $text = Get-LmsText @('server', 'status')
    if ($text -match '(?i)not running|is stopped|offline') { return $false }
    return [bool]($text -match '(?i)server is running')
}

Log "=== LM Studio night load start ==="
$exitCode = 0

if (-not (Test-WeatherMlLmStudioScheduleEnabled)) {
    Log "WEATHER_ML_LMSTUDIO_SCHEDULE is not 1; leaving LM Studio unchanged."
    Log "=== LM Studio night load end (exit 0) ==="
    exit 0
}

if (-not (Test-WeatherMlLmStudioOvernightWindow)) {
    Log "Outside overnight window; skipping delayed LM Studio night load."
    Log "=== LM Studio night load end (exit 0) ==="
    exit 0
}

$lockState = Get-WeatherMlLockState -LockFile $LockFile -MaxHours 4.0
if ($lockState.Active) {
    Log ("SKIP: training lock held ({0}, PID {1}, process={2}, age {3} min)." -f $LockFile, $lockState.OwnerPid, $lockState.ProcessName, $lockState.AgeMinutes)
    Log "=== LM Studio night load end (exit 0) ==="
    exit 0
}
if ($lockState.Exists -or (Test-Path -LiteralPath $RestoreFile)) {
    Repair-WeatherMlOrphanedLock -Root $Root -LogFn ${function:Log} -MaxHours 4.0 | Out-Null
    $lockState = Get-WeatherMlLockState -LockFile $LockFile -MaxHours 4.0
    if ($lockState.Active) {
        Log ("SKIP: training lock became active during orphan repair (PID {0})." -f $lockState.OwnerPid)
        Log "=== LM Studio night load end (exit 0) ==="
        exit 0
    }
}

if (-not (Test-Path -LiteralPath $Lms)) {
    Log "ERROR: lms CLI not found at $Lms (set WEATHER_ML_LMS_BIN)."
    Invoke-WeatherMlNotify -Root $Root -Component 'lmstudio_night' -Status 'failed' -ExitCode 4 -Alert -Severity 'error' `
        -Title 'WeatherML LM Studio night load failed' `
        -Message "lms CLI not found"
    Log "=== LM Studio night load end (exit 4) ==="
    exit 4
}

try {
    $daemonText = Get-LmsText @('daemon', 'status')
    if ($daemonText -match '(?i)not running|is down|stopped') {
        Log "Starting LM Studio daemon."
        Get-LmsText @('daemon', 'up') | ForEach-Object { if ($_) { Log "  lms daemon: $_" } }
    } elseif ($daemonText -match '(?i)running|daemon is up') {
        Log "LM Studio daemon already up."
    } else {
        Log "LM Studio daemon status unclear; ensuring it is up."
        Get-LmsText @('daemon', 'up') | ForEach-Object { if ($_) { Log "  lms daemon: $_" } }
    }
} catch {
    Log "WARNING: LM Studio daemon status/up failed: $_"
}

if (Test-LmsServerRunning) {
    Log "LM Studio server already running; leaving bind/port unchanged."
} else {
    Log "Starting LM Studio server with existing bind/port settings."
    $startOut = Get-LmsText @('server', 'start')
    if ($startOut) { $startOut -split [Environment]::NewLine | ForEach-Object { if ($_) { Log "  lms server start: $_" } } }
    if (-not (Test-LmsServerRunning)) {
        Log "ERROR: LM Studio server is not running after lms server start."
        $exitCode = 1
    }
}

if ($exitCode -eq 0) {
    $loaded = @(Get-WeatherMlLoadedLmsModels -LmsPath $Lms)
    $loadedKeys = @($loaded | ForEach-Object {
        if ($_.modelKey) { $_.modelKey } elseif ($_.identifier) { $_.identifier } else { $_.path }
    })
    if ($loadedKeys -contains $Model) {
        Log "LM Studio already has $Model loaded; not reloading."
    } else {
        Log "Loading LM Studio model with no TTL: lms load $Model --yes"
        & $Lms load $Model --yes 2>&1 | ForEach-Object { Log "  lms load: $_" }
        if ($LASTEXITCODE -ne 0) {
            Log "ERROR: lms load $Model --yes exited with $LASTEXITCODE"
            $exitCode = 1
        } else {
            $after = @(Get-WeatherMlLoadedLmsModels -LmsPath $Lms)
            $afterKeys = @($after | ForEach-Object {
                if ($_.modelKey) { $_.modelKey } elseif ($_.identifier) { $_.identifier } else { $_.path }
            })
            if ($after.Count -gt 0 -and $afterKeys -notcontains $Model) {
                Log "ERROR: $Model is not loaded after lms load."
                $exitCode = 1
            } else {
                Log "LM Studio model $Model is loaded."
            }
        }
    }
}

if ($exitCode -ne 0) {
    Invoke-WeatherMlNotify -Root $Root -Component 'lmstudio_night' -Status 'failed' -ExitCode $exitCode -Alert -Severity 'error' `
        -Title "WeatherML LM Studio night load failed (exit $exitCode)" `
        -Message "See lmstudio_night.log"
} else {
    Invoke-WeatherMlNotify -Root $Root -Component 'lmstudio_night' -Status 'ok' -ExitCode 0
}

Log "=== LM Studio night load end (exit $exitCode) ==="
exit $exitCode

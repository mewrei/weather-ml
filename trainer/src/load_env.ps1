# Load KEY=VALUE settings from the first .env file found (see .env.example).
# Variables already set in the process environment are left unchanged.
function Import-WeatherMlEnv {
    $candidates = @()
    if ($env:WEATHER_ML_ENV_FILE) { $candidates += $env:WEATHER_ML_ENV_FILE }
    $candidates += (Join-Path $PSScriptRoot '..\.env')
    $candidates += (Join-Path $PSScriptRoot '..\..\.env')
    foreach ($f in $candidates) {
        if (-not (Test-Path -LiteralPath $f)) { continue }
        foreach ($raw in Get-Content -LiteralPath $f) {
            $line = $raw.Trim()
            if (-not $line -or $line.StartsWith('#') -or -not $line.Contains('=')) { continue }
            if ($line.StartsWith('export ')) { $line = $line.Substring(7).Trim() }
            $idx = $line.IndexOf('=')
            $key = $line.Substring(0, $idx).Trim()
            $val = $line.Substring($idx + 1).Trim()
            if ($val.Length -ge 2 -and (($val[0] -eq '"' -and $val[$val.Length - 1] -eq '"') -or ($val[0] -eq "'" -and $val[$val.Length - 1] -eq "'"))) {
                $val = $val.Substring(1, $val.Length - 2)
            }
            if (-not [Environment]::GetEnvironmentVariable($key, 'Process')) {
                [Environment]::SetEnvironmentVariable($key, $val, 'Process')
            }
        }
        return $f
    }
    return $null
}

function Get-WeatherMlRoot {
    if ($env:WEATHER_ML_ROOT) { return $env:WEATHER_ML_ROOT }
    return (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
}

function Get-WeatherMlLogDir([string]$Root = '') {
    if ($env:WEATHER_ML_LOGS) { return $env:WEATHER_ML_LOGS }
    if (-not $Root) { $Root = Get-WeatherMlRoot }
    return (Join-Path $Root 'logs')
}

function Get-WeatherMlPython([string]$Root = '') {
    if ($env:WEATHER_ML_PYTHON) { return $env:WEATHER_ML_PYTHON }
    if (-not $Root) { $Root = Get-WeatherMlRoot }
    return (Join-Path $Root '.venv\Scripts\python.exe')
}

# Data roots to probe, in order: WEATHER_ML_DATA_ROOT then WEATHER_ML_DATA_ROOT_FALLBACK.
function Get-WeatherMlDataRoots {
    $roots = @()
    foreach ($v in @($env:WEATHER_ML_DATA_ROOT, $env:WEATHER_ML_DATA_ROOT_FALLBACK)) {
        if ($v) { $roots += $v }
    }
    return $roots
}

function Test-WeatherMlData([string]$Subdir) {
    foreach ($r in Get-WeatherMlDataRoots) {
        if (Test-Path -LiteralPath (Join-Path $r $Subdir)) { return $true }
    }
    return $false
}

function Invoke-WeatherMlNotify {
    param(
        [string]$Component = 'trainer',
        [string]$Status = '',
        [Nullable[int]]$ExitCode = $null,
        [switch]$Alert,
        [string]$Severity = 'error',
        [string]$Title = 'weather-ml alert',
        [string]$Message = '',
        [string]$Root = ''
    )
    try {
        $py = Get-WeatherMlPython -Root $Root
        $notifyScript = Join-Path $PSScriptRoot 'notify.py'
        if (-not (Test-Path -LiteralPath $py) -or -not (Test-Path -LiteralPath $notifyScript)) { return }
        $nArgs = @('-W', 'ignore', $notifyScript, '--component', $Component)
        if ($Status) { $nArgs += @('--status', $Status) }
        if ($null -ne $ExitCode) { $nArgs += @('--exit-code', [string]$ExitCode) }
        if ($Alert) {
            $nArgs += @('--alert', '--severity', $Severity, '--title', $Title, '--message', $Message)
        }
        & $py @nArgs 2>$null | Out-Null
    } catch {
        # notifications are strictly best-effort
    }
}

function Get-WeatherMlLmsPath {
    if ($env:WEATHER_ML_LMS_BIN) { return $env:WEATHER_ML_LMS_BIN }
    return (Join-Path $env:USERPROFILE '.lmstudio\bin\lms.exe')
}

function Test-WeatherMlLmStudioScheduleEnabled {
    return ("$($env:WEATHER_ML_LMSTUDIO_SCHEDULE)".Trim() -eq '1')
}

function ConvertTo-WeatherMlTimeOfDay([string]$Text, [TimeSpan]$Default) {
    $raw = if ($Text) { $Text.Trim() } else { '' }
    if (-not $raw) { return $Default }
    if ($raw -match '^(\d{1,2}):(\d{2})$') {
        $hours = [int]$Matches[1]
        $minutes = [int]$Matches[2]
        if ($hours -ge 0 -and $hours -le 23 -and $minutes -ge 0 -and $minutes -le 59) {
            return (New-TimeSpan -Hours $hours -Minutes $minutes)
        }
    }
    $parsed = [TimeSpan]::Zero
    if ([TimeSpan]::TryParse($raw, [ref]$parsed) -and $parsed -ge [TimeSpan]::Zero -and $parsed -lt [TimeSpan]::FromDays(1)) {
        return $parsed
    }
    return $Default
}

# Overnight window is half-open: start inclusive, end exclusive.
# Defaults 22:00-05:00 so the 05:00 DailyTrain run is already daytime.
function Test-WeatherMlLmStudioOvernightWindow {
    param([datetime]$Now = [datetime]::MinValue)
    if ($Now -eq [datetime]::MinValue) { $Now = Get-Date }
    $start = ConvertTo-WeatherMlTimeOfDay $env:WEATHER_ML_LMSTUDIO_NIGHT_START ([TimeSpan]::FromHours(22))
    $end = ConvertTo-WeatherMlTimeOfDay $env:WEATHER_ML_LMSTUDIO_NIGHT_END ([TimeSpan]::FromHours(5))
    if ($start -eq $end) {
        $start = [TimeSpan]::FromHours(22)
        $end = [TimeSpan]::FromHours(5)
    }
    $tod = $Now.TimeOfDay
    if ($start -lt $end) {
        return ($tod -ge $start -and $tod -lt $end)
    }
    return ($tod -ge $start -or $tod -lt $end)
}

function Test-WeatherMlLmStudioShouldKeepLoaded {
    if (-not (Test-WeatherMlLmStudioScheduleEnabled)) { return $true }
    return (Test-WeatherMlLmStudioOvernightWindow)
}

function Get-WeatherMlLmStudioModel {
    if ($env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL) { return $env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL }
    return 'google/gemma-4-12b-qat'
}

function Get-WeatherMlLoadedLmsModels([string]$LmsPath = '') {
    if (-not $LmsPath) { $LmsPath = Get-WeatherMlLmsPath }
    if (-not (Test-Path -LiteralPath $LmsPath)) { return @() }
    try {
        $raw = (& $LmsPath ps --json 2>$null) -join [Environment]::NewLine
        if (-not $raw -or -not $raw.Trim()) { return @() }
        $parsed = $raw | ConvertFrom-Json
        if ($null -eq $parsed) { return @() }
        return @($parsed)
    } catch {
        return @()
    }
}

function Get-WeatherMlLockState([string]$LockFile, [double]$MaxHours = 4.0) {
    if (-not (Test-Path -LiteralPath $LockFile)) {
        return [pscustomobject]@{
            Exists      = $false
            Active      = $false
            Orphaned    = $false
            OwnerPid    = $null
            OwnerAlive  = $false
            ProcessName = $null
            AgeMinutes  = 0
            AgeHours    = 0.0
            Reason      = 'absent'
        }
    }
    $item = Get-Item -LiteralPath $LockFile -ErrorAction SilentlyContinue
    $age = if ($item) { (Get-Date) - $item.LastWriteTime } else { [TimeSpan]::Zero }
    $lines = @(Get-Content -LiteralPath $LockFile -ErrorAction SilentlyContinue)
    $rawPid = if ($lines.Count -gt 0 -and $null -ne $lines[0]) { "$($lines[0])".Trim() } else { '' }
    $lockRefUtc = $null
    foreach ($ln in $lines) {
        if ("$ln".Trim() -match '^started_unix=(\d+)$') {
            try {
                $lockRefUtc = [DateTimeOffset]::FromUnixTimeSeconds([int64]$Matches[1]).UtcDateTime
            } catch {}
            break
        }
    }
    $ownerPid = $null
    $alive = $false
    $pidParsed = $false
    $procName = $null
    $reason = 'invalid_pid'
    if ($rawPid -match '^\d+$') {
        $pidParsed = $true
        $ownerPid = [int]$rawPid
        $proc = Get-Process -Id $ownerPid -ErrorAction SilentlyContinue
        if ($proc) {
            $procName = "$($proc.ProcessName)"
            if ($procName -match '^(powershell|pwsh|python)') {
                $procStartUtc = try { $proc.StartTime.ToUniversalTime() } catch { $null }
                if ($null -ne $procStartUtc -and $null -ne $lockRefUtc -and ($procStartUtc -gt $lockRefUtc.AddSeconds(60))) {
                    $alive = $false
                    $reason = "pid_reused_newer_process:$procName"
                } else {
                    $alive = $true
                }
            } else {
                $reason = "pid_reused:$procName"
            }
        } else {
            $reason = 'owner_pid_dead'
        }
    }
    # Never treat a verified live training process as orphaned even if a large retrain runs > $MaxHours.
    # Only fall back to $MaxHours age expiry when the lock file lacks a parseable PID.
    if ($alive) {
        $active = $true
        $reason = if ($age.TotalHours -ge $MaxHours) { 'active_long_running' } else { 'active' }
    } elseif (-not $pidParsed -and ($age.TotalHours -lt $MaxHours)) {
        $active = $true
        $reason = 'unverified_pid_fresh'
    } else {
        $active = $false
        if (-not $pidParsed) { $reason = 'invalid_pid_stale' }
    }
    return [pscustomobject]@{
        Exists      = $true
        Active      = $active
        Orphaned    = (-not $active)
        OwnerPid    = $ownerPid
        OwnerAlive  = $alive
        ProcessName = $procName
        AgeMinutes  = [int]$age.TotalMinutes
        AgeHours    = [double]$age.TotalHours
        Reason      = $reason
    }
}

function Repair-WeatherMlOrphanedLock {
    param(
        [string]$Root = '',
        [scriptblock]$LogFn = $null,
        [double]$MaxHours = 4.0
    )
    if (-not $Root) { $Root = Get-WeatherMlRoot }
    $lockFile = Join-Path $Root 'cache\train.lock'
    $restoreFile = Join-Path $Root 'cache\lmstudio_restore.json'
    $lms = Get-WeatherMlLmsPath
    $fallbackModel = if ($env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL) { $env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL } else { 'google/gemma-4-12b-qat' }

    $writeMsg = {
        param([string]$m)
        if ($null -ne $LogFn) { & $LogFn $m }
        else { Write-Output $m }
    }

    $state = Get-WeatherMlLockState -LockFile $lockFile -MaxHours $MaxHours
    if ($state.Active) {
        return [pscustomobject]@{ Repaired = $false; Active = $true; State = $state }
    }
    $hasRestore = Test-Path -LiteralPath $restoreFile
    if (-not $state.Exists -and -not $hasRestore) {
        return [pscustomobject]@{ Repaired = $false; Active = $false; State = $state }
    }

    & $writeMsg ("Recovering orphaned training lock / LM Studio state (lockExists={0}, reason={1}, pid={2}, ageMin={3}, restoreManifest={4})" -f $state.Exists, $state.Reason, $state.OwnerPid, $state.AgeMinutes, $hasRestore)

    $modelsToRestore = @()
    if ($hasRestore) {
        try {
            $parsed = Get-Content -LiteralPath $restoreFile -Raw -Encoding utf8 | ConvertFrom-Json
            if ($null -ne $parsed -and $parsed.models) {
                $modelsToRestore = @($parsed.models)
            } elseif ($null -ne $parsed) {
                $modelsToRestore = @($parsed)
            }
        } catch {
            & $writeMsg "WARNING: failed to parse $restoreFile ($_)"
        }
    }
    if ($modelsToRestore.Count -eq 0) {
        $modelsToRestore = @([pscustomobject]@{ key = $fallbackModel; identifier = $null; contextLength = $null })
    }

    $reloadedCount = 0
    $keepLoaded = Test-WeatherMlLmStudioShouldKeepLoaded
    if (-not $keepLoaded) {
        & $writeMsg "LM Studio schedule: outside overnight window; clearing lock/manifest without reloading models."
    } elseif (Test-Path -LiteralPath $lms) {
        $now = @(Get-WeatherMlLoadedLmsModels -LmsPath $lms)
        $nowKeys = @($now | ForEach-Object { if ($_.modelKey) { $_.modelKey } else { $_.path } })
        foreach ($m in $modelsToRestore) {
            if (-not $m.key) { continue }
            if ($nowKeys -contains $m.key) {
                & $writeMsg "LM Studio already has $($m.key) loaded."
                continue
            }
            $loadArgs = @('load', $m.key, '--yes')
            if ($m.identifier -and $m.identifier -ne $m.key) { $loadArgs += @('--identifier', [string]$m.identifier) }
            if ($m.contextLength) { $loadArgs += @('--context-length', [string]$m.contextLength) }
            & $writeMsg ("Reloading LM Studio model after orphaned lock: lms {0}" -f ($loadArgs -join ' '))
            & $lms @loadArgs 2>&1 | ForEach-Object { & $writeMsg "  lms load: $_" }
            if ($LASTEXITCODE -eq 0) {
                $reloadedCount += 1
            } elseif ($m.key -ne $fallbackModel) {
                & $writeMsg "Reload of $($m.key) failed; trying fallback $fallbackModel"
                & $lms load $fallbackModel --yes 2>&1 | ForEach-Object { & $writeMsg "  lms load: $_" }
                if ($LASTEXITCODE -eq 0) { $reloadedCount += 1 }
            }
        }
    }

    $recheck = Get-WeatherMlLockState -LockFile $lockFile -MaxHours $MaxHours
    if ($recheck.Active -or ($state.Exists -and $recheck.Exists -and ($recheck.OwnerPid -ne $state.OwnerPid))) {
        & $writeMsg ("Skipping lock removal: a live process acquired {0} during LM Studio reload (pid={1}, reason={2})." -f $lockFile, $recheck.OwnerPid, $recheck.Reason)
        return [pscustomobject]@{ Repaired = $false; Active = $recheck.Active; State = $recheck; ReloadedModels = $reloadedCount }
    }
    if (Test-Path -LiteralPath $lockFile) {
        Remove-Item -LiteralPath $lockFile -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath $restoreFile) {
        Remove-Item -LiteralPath $restoreFile -Force -ErrorAction SilentlyContinue
    }

    $summaryMsg = "Cleaned orphaned train.lock (reason=$($state.Reason), pid=$($state.OwnerPid), ageMin=$($state.AgeMinutes), reloadedModels=$reloadedCount)."
    Invoke-WeatherMlNotify -Root $Root -Component 'lock_watchdog' -Status 'recovered' -ExitCode 0 -Alert -Severity 'warning' `
        -Title 'Recovered orphaned WeatherML training lock' -Message $summaryMsg
    return [pscustomobject]@{ Repaired = $true; Active = $false; State = $state; ReloadedModels = $reloadedCount }
}

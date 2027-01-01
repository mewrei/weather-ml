<#
  Daily weather-ML training wrapper for the GPU host.
  Unloads LM Studio models (via lms CLI, GUI stays open), grids NEXRAD Level II, trains Stage 1 + Stage 2,
  then reloads whatever LM Studio had loaded (fallback: $env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL) in a finally block.
  When WEATHER_ML_LMSTUDIO_SCHEDULE=1, models are unloaded immediately after the training lock is taken
  (including skip days and early errors) and are restored in finally only inside the overnight window.
  Persists cache\lmstudio_restore.json before unload so watchdog_training_lock.ps1 / run_hourly_inference.ps1 can
  restore LM Studio even if this process is terminated externally.
  Paths and the data share come from .env (see .env.example).
  Usage: powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\trainer\src\run_daily_training.ps1 [-SmokeTest] [-ForcePromote] [-NoPromote] [-ReseedBenchmark] [-ForceRetrain] [-EvalConfirmation]
#>
param(
    [switch]$SmokeTest,
    [switch]$ForcePromote,
    [switch]$NoPromote,
    [switch]$ReseedBenchmark,
    [switch]$ForceRetrain,
    [switch]$EvalConfirmation
)

$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'load_env.ps1')
Import-WeatherMlEnv | Out-Null
$Root          = Get-WeatherMlRoot
$Python        = Get-WeatherMlPython -Root $Root
$Src           = $PSScriptRoot
$LogDir        = Get-WeatherMlLogDir -Root $Root
$CacheDir      = Join-Path $Root 'cache'
$LockFile      = Join-Path $CacheDir 'train.lock'
$RestoreFile   = Join-Path $CacheDir 'lmstudio_restore.json'
$Lms           = Get-WeatherMlLmsPath
$FallbackModel = if ($env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL) { $env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL } else { 'google/gemma-4-12b-qat' }
$Stamp         = Get-Date -Format 'yyyyMMdd_HHmmss'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
$LogFile       = Join-Path $LogDir "daily_$Stamp.log"
Start-Transcript -Path $LogFile -Append | Out-Null

function Log([string]$m) { Write-Output ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) }

function GpuMem {
    try {
        $q = (& nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader,nounits) -join ''
        $p = $q.Split(',') | ForEach-Object { $_.Trim() }
        return [pscustomobject]@{ used = [int]$p[0]; free = [int]$p[1]; total = [int]$p[2] }
    } catch { return $null }
}
function LogGpu([string]$label) {
    $g = GpuMem
    if ($g) { Log ("VRAM {0}: used {1} MiB / free {2} MiB / total {3} MiB" -f $label, $g.used, $g.free, $g.total) }
    else { Log "VRAM $($label): nvidia-smi unavailable" }
}

function Get-LoadedModels {
    return @(Get-WeatherMlLoadedLmsModels -LmsPath $Lms)
}

function Save-AndUnloadLmStudio {
    LogGpu "before LM Studio unload"
    if (Test-Path -LiteralPath $Lms) {
        $loaded = @(Get-LoadedModels)
        Log ("lms ps --json: {0} model(s) loaded" -f $loaded.Count)
        foreach ($m in $loaded) {
            $key = $m.modelKey; if (-not $key) { $key = $m.path }; if (-not $key) { $key = $m.indexedModelIdentifier }
            $script:modelsToRestore = @($script:modelsToRestore) + @([pscustomobject]@{ key = $key; identifier = $m.identifier; contextLength = $m.contextLength; type = $m.type })
            Log ("  loaded: key={0} identifier={1} contextLength={2}" -f $key, $m.identifier, $m.contextLength)
        }
        if ($script:modelsToRestore.Count -eq 0) {
            $script:modelsToRestore = @([pscustomobject]@{ key = $FallbackModel; identifier = $null; contextLength = $null; type = 'llm' })
            Log "Restore list empty; fallback model $FallbackModel will be used if a reload is needed."
        }
        $manifestObj = [pscustomobject]@{
            saved_utc      = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            owner_pid      = $PID
            fallback_model = $FallbackModel
            models         = $script:modelsToRestore
        }
        $tmpRestore = "$RestoreFile.tmp.$PID"
        Set-Content -LiteralPath $tmpRestore -Value ($manifestObj | ConvertTo-Json -Depth 5) -Encoding utf8
        Move-Item -LiteralPath $tmpRestore -Destination $RestoreFile -Force
        $script:lmsTouched = $true

        if ($loaded.Count -gt 0) {
            & $Lms unload --all 2>&1 | ForEach-Object { Log "  lms unload: $_" }
            Start-Sleep -Seconds 5
        } else {
            Log "No LM Studio model loaded right now; nothing to unload."
        }
        $still = @(Get-LoadedModels)
        Log ("After unload: {0} model(s) loaded" -f $still.Count)
    } else {
        Log "lms CLI not found at $Lms; skipping LM Studio unload/reload (LM Studio GUI left alone)."
    }
    LogGpu "after LM Studio unload (before training)"
}

$exitCode = 0
$failureReason = ''
$haveLock = $false
$lmsTouched = $false
$skipNotNeeded = $false
$modelsToRestore = @()
$canProceed = $true

# NOTE: Never use early `return` inside `try`: in PowerShell script scope, `return` inside `try` runs `finally`
# and terminates the script before reaching `exit $exitCode`, masking non-zero exit codes as 0 in Task Scheduler.
try {
    Log "=== WeatherML daily training start (SmokeTest=$SmokeTest ForcePromote=$ForcePromote NoPromote=$NoPromote ReseedBenchmark=$ReseedBenchmark ForceRetrain=$ForceRetrain EvalConfirmation=$EvalConfirmation) ==="

    # ---- lockfile (check PID liveness + process name; restore LM Studio before clearing any orphaned lock/manifest)
    $lockState = Get-WeatherMlLockState -LockFile $LockFile -MaxHours 4.0
    if ($lockState.Active) {
        Log "Another training run holds $LockFile (PID $($lockState.OwnerPid), process=$($lockState.ProcessName), age $($lockState.AgeMinutes) min). Exiting."
        $exitCode = 2
        $failureReason = "train.lock already held by PID $($lockState.OwnerPid)"
        $canProceed = $false
    } elseif ($lockState.Exists -or (Test-Path -LiteralPath $RestoreFile)) {
        Log "Recovering orphaned lockfile / LM Studio state before starting new run (PID $($lockState.OwnerPid), reason=$($lockState.Reason), age $($lockState.AgeMinutes) min)."
        Repair-WeatherMlOrphanedLock -Root $Root -LogFn ${function:Log} -MaxHours 4.0 | Out-Null
    }

    if ($canProceed -and -not (Test-Path -LiteralPath $Python)) {
        Log "ERROR: Python interpreter not found at $Python (set WEATHER_ML_PYTHON or create .venv)."
        $exitCode = 4
        $failureReason = "Python interpreter missing at $Python"
        $canProceed = $false
    }

    if ($canProceed) {
        $lockStartedUnix = [int64][DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        try {
            $lockBytes = [System.Text.Encoding]::ASCII.GetBytes("$PID`r`nstarted_unix=$lockStartedUnix`r`n")
            $fs = [System.IO.File]::Open(
                $LockFile,
                [System.IO.FileMode]::CreateNew,
                [System.IO.FileAccess]::Write,
                [System.IO.FileShare]::ReadWrite
            )
            try {
                $fs.Write($lockBytes, 0, $lockBytes.Length)
                $fs.Flush()
            } finally {
                $fs.Dispose()
            }
            $haveLock = $true
        } catch [System.IO.IOException] {
            Log "Concurrent run acquired $LockFile first ($_). Exiting cleanly."
            $exitCode = 2
            $failureReason = "train.lock concurrently acquired"
            $canProceed = $false
        }
    }
    if ($canProceed) {
        # When the overnight schedule is on, unload immediately after the lock so skip days
        # and later errors still free LM Studio RAM for the rest of the day.
        if (Test-WeatherMlLmStudioScheduleEnabled) {
            Log "LM Studio schedule enabled: unloading models immediately after taking the training lock."
            Save-AndUnloadLmStudio
        }

        # ---- dataset share (WEATHER_ML_DATA_ROOT, then WEATHER_ML_DATA_ROOT_FALLBACK)
        $dataRoots = @(Get-WeatherMlDataRoots)
        if ($dataRoots.Count -eq 0) {
            Log "ERROR: WEATHER_ML_DATA_ROOT is not set (see .env.example)."
            $exitCode = 3
            $failureReason = 'WEATHER_ML_DATA_ROOT is not set'
            $canProceed = $false
        } else {
            $dataOk = Test-WeatherMlData 'historical'
            if (-not $dataOk) {
                # a mapped drive or network share can drop between logons; reconnect with cached credentials
                foreach ($r in $dataRoots) {
                    Log "$r not accessible; trying 'net use' with cached credentials."
                    & net.exe use $r /persistent:yes 2>&1 | ForEach-Object { Log "  net use: $_" }
                }
                $dataOk = Test-WeatherMlData 'historical'
            }
            if ($dataOk) {
                Log ("Data root accessible: " + (($dataRoots | Where-Object { Test-Path -LiteralPath (Join-Path $_ 'historical') }) -join ', '))
            } else {
                Log ("ERROR: weather-ml data root unreachable; tried: " + ($dataRoots -join ', '))
                $exitCode = 3
                $failureReason = 'weather-ml data root unreachable'
                $canProceed = $false
            }
        }
    }

    # ---- Wave 2b (R6) retrain trigger check. Unscheduled runs still check BEFORE unloading LM Studio
    # (avoids daily LLM downtime on quiet days). Scheduled runs already unloaded after the lock.
    if ($canProceed -and -not ($SmokeTest -or $ForcePromote -or $ReseedBenchmark -or $ForceRetrain -or $EvalConfirmation)) {
        if (Test-WeatherMlLmStudioScheduleEnabled) {
            Log "Checking retrain triggers (train_weather.py --check-retrain-needed) after the scheduled LM Studio unload..."
        } else {
            Log "Checking retrain triggers (train_weather.py --check-retrain-needed) before touching LM Studio..."
        }
        & $Python -u -W ignore (Join-Path $Src 'train_weather.py') --check-retrain-needed 2>&1 | ForEach-Object { "$_" }
        $chkRc = $LASTEXITCODE
        if ($chkRc -eq 10) {
            if (Test-WeatherMlLmStudioScheduleEnabled) {
                Log "Retrain trigger gate returned 10 (no new storm event, < min new wet samples, and age < max days); LM Studio stays unloaded for daytime."
            } else {
                Log "Retrain trigger gate returned 10 (no new storm event, < min new wet samples, and age < max days); leaving LM Studio loaded."
            }
            $skipNotNeeded = $true
        } elseif ($chkRc -ne 0) {
            Log "WARNING: --check-retrain-needed exited with $chkRc; proceeding with training run."
        }
    }

    if ($canProceed -and -not $skipNotNeeded) {
        # ---- LM Studio: record manifest to disk BEFORE unloading so external kills can recover
        if (-not (Test-WeatherMlLmStudioScheduleEnabled)) {
            Save-AndUnloadLmStudio
        } else {
            Log "LM Studio already unloaded for the daytime schedule."
        }

        # ---- training
        Log "Running grid_nexrad.py"
        & $Python -u -W ignore (Join-Path $Src 'grid_nexrad.py') 2>&1 | ForEach-Object { "$_" }
        $gridRc = $LASTEXITCODE
        Log "grid_nexrad.py exit code $gridRc"
        if ($gridRc -ne 0) { Log "WARNING: gridding reported failure; continuing with existing cached grids." }
        if (Test-Path -LiteralPath $LockFile) { (Get-Item -LiteralPath $LockFile).LastWriteTime = Get-Date }
        LogGpu "after gridding"

        $trainArgs = @()
        if ($SmokeTest) { $trainArgs += '--smoke-test' }
        if ($ForcePromote) { $trainArgs += '--force-promote' }
        if ($NoPromote) { $trainArgs += '--no-promote' }
        if ($ReseedBenchmark) { $trainArgs += '--reseed-benchmark' }
        if ($EvalConfirmation) { $trainArgs += '--eval-confirmation' }
        Log "Running train_weather.py $trainArgs"
        & $Python -u -W ignore (Join-Path $Src 'train_weather.py') @trainArgs 2>&1 | ForEach-Object { "$_" }
        $trainRc = $LASTEXITCODE
        Log "train_weather.py exit code $trainRc"
        if ($trainRc -ne 0) {
            $exitCode = $trainRc
            $failureReason = "train_weather.py exited with code $trainRc"
        }
        LogGpu "after training"
        $summary = Join-Path $Root 'checkpoints\latest_summary.json'
        $activeSummary = Join-Path $Root 'checkpoints\active_summary.json'
        if (Test-Path -LiteralPath $summary) { Log "latest_summary.json updated $((Get-Item -LiteralPath $summary).LastWriteTime)" } else { Log "WARNING: latest_summary.json missing" }
        if (Test-Path -LiteralPath $activeSummary) { Log "active_summary.json mtime $((Get-Item -LiteralPath $activeSummary).LastWriteTime)" }
    }
}
catch {
    Log "ERROR: $_"
    if ($exitCode -eq 0) { $exitCode = 1 }
    if (-not $failureReason) { $failureReason = "$_" }
}
finally {
    # ---- reload LM Studio models no matter what happened above
    $lmsReloadWarning = ''
    try {
        $restoreLmStudio = (Test-Path -LiteralPath $Lms) -and $haveLock -and $lmsTouched
        if ($restoreLmStudio -and -not (Test-WeatherMlLmStudioShouldKeepLoaded)) {
            Log "LM Studio schedule: outside overnight window; leaving models unloaded until the night task."
            $restoreLmStudio = $false
        }
        if ($restoreLmStudio) {
            $now = @(Get-LoadedModels)
            $nowKeys = @($now | ForEach-Object { if ($_.modelKey) { $_.modelKey } else { $_.path } })
            foreach ($m in $modelsToRestore) {
                if ($nowKeys -contains $m.key) { Log "LM Studio already has $($m.key) loaded; not reloading."; continue }
                $loadArgs = @('load', $m.key, '--yes')
                if ($m.identifier -and $m.identifier -ne $m.key) { $loadArgs += @('--identifier', $m.identifier) }
                if ($m.contextLength) { $loadArgs += @('--context-length', [string]$m.contextLength) }
                Log ("Reloading LM Studio model: lms {0}" -f ($loadArgs -join ' '))
                & $Lms @loadArgs 2>&1 | ForEach-Object { Log "  lms load: $_" }
                if ($LASTEXITCODE -ne 0 -and $m.key -ne $FallbackModel) {
                    Log "Reload of $($m.key) failed; trying fallback $FallbackModel"
                    & $Lms load $FallbackModel --yes 2>&1 | ForEach-Object { Log "  lms load: $_" }
                }
            }
            Start-Sleep -Seconds 3
            $after = @(Get-LoadedModels)
            Log ("lms ps after reload: {0} model(s): {1}" -f $after.Count, (($after | ForEach-Object { if ($_.identifier) { $_.identifier } else { $_.modelKey } }) -join ', '))
            (& $Lms ps 2>&1) | ForEach-Object { "  $_" }
            if ($after.Count -eq 0) {
                $lmsReloadWarning = 'No LM Studio model loaded after reload attempt'
                Log "WARNING: $lmsReloadWarning."
            }
        }
    } catch {
        $lmsReloadWarning = "LM Studio reload exception: $_"
        Log "ERROR during LM Studio reload: $_"
    }
    LogGpu "after LM Studio reload"
    if ($haveLock) {
        if (Test-Path -LiteralPath $RestoreFile) {
            Remove-Item -LiteralPath $RestoreFile -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path -LiteralPath $LockFile) {
            Remove-Item -LiteralPath $LockFile -Force -ErrorAction SilentlyContinue
        }
        Log "Lockfile removed."
    }
    if ($exitCode -ne 0) {
        Invoke-WeatherMlNotify -Root $Root -Component 'training' -Status 'failed' -ExitCode $exitCode -Alert -Severity 'error' `
            -Title "WeatherML daily training failed (exit $exitCode)" `
            -Message ("reason={0}; log={1}" -f $failureReason, (Split-Path $LogFile -Leaf))
    } elseif ($lmsReloadWarning) {
        Invoke-WeatherMlNotify -Root $Root -Component 'training' -Status 'degraded' -ExitCode 0 -Alert -Severity 'warning' `
            -Title 'WeatherML training succeeded but LM Studio reload reported 0 models' `
            -Message $lmsReloadWarning
    }
    Get-ChildItem $LogDir -Filter 'daily_*.log' -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-14) } | Remove-Item -Force -ErrorAction SilentlyContinue
    Log "=== WeatherML daily training end (exit $exitCode) ==="
    Stop-Transcript | Out-Null
}
exit $exitCode

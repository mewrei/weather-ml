<#
  Daily weather-ML training wrapper for the GPU host.
  Unloads LM Studio models (via lms CLI, GUI stays open), grids NEXRAD Level II, trains Stage 1 + Stage 2,
  then reloads whatever LM Studio had loaded (fallback: $env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL) in a finally block.
  Paths and the data share come from .env (see .env.example).
  Usage: powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\trainer\src\run_daily_training.ps1 [-SmokeTest] [-ForcePromote] [-NoPromote] [-ReseedBenchmark]
#>
param(
    [switch]$SmokeTest,
    [switch]$ForcePromote,
    [switch]$NoPromote,
    [switch]$ReseedBenchmark
)

$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'load_env.ps1')
Import-WeatherMlEnv | Out-Null
$Root      = Get-WeatherMlRoot
if ($env:WEATHER_ML_PYTHON) { $Python = $env:WEATHER_ML_PYTHON }
else { $Python = Join-Path $Root '.venv\Scripts\python.exe' }
$Src       = $PSScriptRoot
$LogDir    = Join-Path $Root 'logs'
$LockFile  = Join-Path $Root 'cache\train.lock'
$Lms       = Join-Path $env:USERPROFILE '.lmstudio\bin\lms.exe'
$FallbackModel = if ($env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL) { $env:WEATHER_ML_LMSTUDIO_FALLBACK_MODEL } else { 'google/gemma-4-12b-qat' }
$Stamp     = Get-Date -Format 'yyyyMMdd_HHmmss'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile   = Join-Path $LogDir "daily_$Stamp.log"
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
    if (-not (Test-Path $Lms)) { return @() }
    try {
        $raw = (& $Lms ps --json 2>$null) -join [Environment]::NewLine
        if (-not $raw.Trim()) { return @() }
        $parsed = $raw | ConvertFrom-Json
        if ($null -eq $parsed) { return @() }
        return @($parsed)
    } catch { Log "lms ps --json parse failed: $_"; return @() }
}

$exitCode = 0
$haveLock = $false
$modelsToRestore = @()

try {
    Log "=== WeatherML daily training start (SmokeTest=$SmokeTest ForcePromote=$ForcePromote NoPromote=$NoPromote ReseedBenchmark=$ReseedBenchmark) ==="

    # ---- lockfile (stale if older than 4 h or owner process gone)
    if (Test-Path $LockFile) {
        $age = (Get-Date) - (Get-Item $LockFile).LastWriteTime
        $ownerPid = (Get-Content $LockFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        $alive = $false
        if ($ownerPid -match '^\d+$') { $alive = [bool](Get-Process -Id ([int]$ownerPid) -ErrorAction SilentlyContinue) }
        if ($alive -and $age.TotalHours -lt 4) {
            Log "Another training run holds $LockFile (PID $ownerPid, age $([int]$age.TotalMinutes) min). Exiting."
            $exitCode = 2
            return
        }
        Log "Removing stale lockfile (PID $ownerPid, age $([int]$age.TotalMinutes) min, alive=$alive)."
        Remove-Item $LockFile -Force -ErrorAction SilentlyContinue
    }
    Set-Content -Path $LockFile -Value $PID -Encoding ascii
    $haveLock = $true

    # ---- dataset share (WEATHER_ML_DATA_ROOT, then WEATHER_ML_DATA_ROOT_FALLBACK)
    $dataRoots = @(Get-WeatherMlDataRoots)
    if ($dataRoots.Count -eq 0) { Log "ERROR: WEATHER_ML_DATA_ROOT is not set (see .env.example)."; $exitCode = 3; return }
    $dataOk = Test-WeatherMlData 'historical'
    if (-not $dataOk) {
        # a mapped drive or network share can drop between logons; reconnect with cached credentials
        foreach ($r in $dataRoots) {
            Log "$r not accessible; trying 'net use' with cached credentials."
            & net.exe use $r /persistent:yes 2>&1 | ForEach-Object { Log "  net use: $_" }
        }
        $dataOk = Test-WeatherMlData 'historical'
    }
    if ($dataOk) { Log ("Data root accessible: " + (($dataRoots | Where-Object { Test-Path -LiteralPath (Join-Path $_ 'historical') }) -join ', ')) }
    else { Log ("ERROR: weather-ml data root unreachable; tried: " + ($dataRoots -join ', ')); $exitCode = 3; return }

    # ---- LM Studio: record + unload
    LogGpu "before LM Studio unload"
    if (Test-Path $Lms) {
        $loaded = @(Get-LoadedModels)
        Log ("lms ps --json: {0} model(s) loaded" -f $loaded.Count)
        foreach ($m in $loaded) {
            $key = $m.modelKey; if (-not $key) { $key = $m.path }; if (-not $key) { $key = $m.indexedModelIdentifier }
            $modelsToRestore += [pscustomobject]@{ key = $key; identifier = $m.identifier; contextLength = $m.contextLength; type = $m.type }
            Log ("  loaded: key={0} identifier={1} contextLength={2}" -f $key, $m.identifier, $m.contextLength)
        }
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
    if ($modelsToRestore.Count -eq 0) {
        $modelsToRestore = @([pscustomobject]@{ key = $FallbackModel; identifier = $null; contextLength = $null; type = 'llm' })
        Log "Restore list empty; will reload fallback model $FallbackModel at the end."
    }
    LogGpu "after LM Studio unload (before training)"

    # ---- training
    Log "Running grid_nexrad.py"
    & $Python -W ignore (Join-Path $Src 'grid_nexrad.py') 2>&1 | ForEach-Object { "$_" }
    $gridRc = $LASTEXITCODE
    Log "grid_nexrad.py exit code $gridRc"
    if ($gridRc -ne 0) { Log "WARNING: gridding reported failure; continuing with existing cached grids." }
    LogGpu "after gridding"

    $trainArgs = @()
    if ($SmokeTest) { $trainArgs += '--smoke-test' }
    if ($ForcePromote) { $trainArgs += '--force-promote' }
    if ($NoPromote) { $trainArgs += '--no-promote' }
    if ($ReseedBenchmark) { $trainArgs += '--reseed-benchmark' }
    Log "Running train_weather.py $trainArgs"
    & $Python -W ignore (Join-Path $Src 'train_weather.py') @trainArgs 2>&1 | ForEach-Object { "$_" }
    $trainRc = $LASTEXITCODE
    Log "train_weather.py exit code $trainRc"
    if ($trainRc -ne 0) { $exitCode = $trainRc }
    LogGpu "after training"
    $summary = Join-Path $Root 'checkpoints\latest_summary.json'
    $activeSummary = Join-Path $Root 'checkpoints\active_summary.json'
    if (Test-Path $summary) { Log "latest_summary.json updated $((Get-Item $summary).LastWriteTime)" } else { Log "WARNING: latest_summary.json missing" }
    if (Test-Path $activeSummary) { Log "active_summary.json mtime $((Get-Item $activeSummary).LastWriteTime)" }
}
catch {
    Log "ERROR: $_"
    $exitCode = 1
}
finally {
    # ---- reload LM Studio models no matter what happened above
    try {
        if ((Test-Path $Lms) -and $haveLock) {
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
            if ($after.Count -eq 0) { Log "WARNING: no LM Studio model loaded after reload attempt." }
        }
    } catch { Log "ERROR during LM Studio reload: $_" }
    LogGpu "after LM Studio reload"
    if ($haveLock) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue; Log "Lockfile removed." }
    Get-ChildItem $LogDir -Filter 'daily_*.log' -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-14) } | Remove-Item -Force -ErrorAction SilentlyContinue
    Log "=== WeatherML daily training end (exit $exitCode) ==="
    Stop-Transcript | Out-Null
}
exit $exitCode

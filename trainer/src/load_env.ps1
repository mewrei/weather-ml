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

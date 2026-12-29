
"""Shared configuration for the weather-ML trainer (paths, site, grid, radar site).

Every deployment-specific value comes from environment variables, optionally
loaded from a .env file. Search order for the .env file:

  1. the path in WEATHER_ML_ENV_FILE (if set)
  2. <trainer dir>/.env
  3. <repo root>/.env

Variables already present in the process environment win over the .env file.
See .env.example for every supported setting.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
TRAINER_DIR = SRC_DIR.parent
REPO_DIR = TRAINER_DIR.parent


def _load_env_file():
    candidates = []
    explicit = os.environ.get("WEATHER_ML_ENV_FILE")
    if explicit:
        candidates.append(Path(explicit))
    candidates += [TRAINER_DIR / ".env", REPO_DIR / ".env"]
    for p in candidates:
        try:
            if not p.is_file():
                continue
        except OSError:
            continue
        for raw in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            os.environ.setdefault(key, val)
        return p
    return None


ENV_FILE = _load_env_file()


def env(name: str, default=None):
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return v.strip()


def require_float(name: str) -> float:
    v = env(name)
    if v is None:
        raise SystemExit(f"missing required setting {name}; copy .env.example to .env and fill it in")
    try:
        return float(v)
    except ValueError:
        raise SystemExit(f"{name} must be a number, got {v!r}")


# ---------------------------------------------------------------- paths
# Working directory for cache/, checkpoints/ and logs/. Defaults to <repo>/trainer.
ROOT = Path(env("WEATHER_ML_ROOT", str(TRAINER_DIR))).expanduser()
LOGS = Path(env("WEATHER_ML_LOGS", str(ROOT / "logs"))).expanduser()

_DATA_ROOT = env("WEATHER_ML_DATA_ROOT")
_DATA_FALLBACK = env("WEATHER_ML_DATA_ROOT_FALLBACK")
DATA_CANDIDATES = [Path(p).expanduser() for p in (_DATA_ROOT, _DATA_FALLBACK) if p]


def find_data_root(subdir: str = "historical"):
    """First configured data root that contains subdir (the collector's output share)."""
    for cand in DATA_CANDIDATES:
        try:
            if (cand / subdir).is_dir():
                return cand
        except OSError:
            pass
    return None


def data_root_help() -> str:
    tried = ", ".join(str(p) for p in DATA_CANDIDATES) or "(none configured)"
    return ("weather-ml data root not reachable; tried: " + tried +
            ". Set WEATHER_ML_DATA_ROOT (and optionally WEATHER_ML_DATA_ROOT_FALLBACK).")


# ---------------------------------------------------------------- site + domain
SITE_LAT = require_float("WEATHER_ML_SITE_LAT")
SITE_LON = require_float("WEATHER_ML_SITE_LON")
BOX_KM = float(env("WEATHER_ML_SITE_BOX_KM", "50"))

LAT_MIN = require_float("WEATHER_ML_LAT_MIN")
LAT_MAX = require_float("WEATHER_ML_LAT_MAX")
LON_MIN = require_float("WEATHER_ML_LON_MIN")
LON_MAX = require_float("WEATHER_ML_LON_MAX")
if not (-90.0 <= LAT_MIN < LAT_MAX <= 90.0):
    raise SystemExit(f"invalid latitude bounds: WEATHER_ML_LAT_MIN={LAT_MIN} WEATHER_ML_LAT_MAX={LAT_MAX}")
if not (-180.0 <= LON_MIN < LON_MAX <= 180.0):
    raise SystemExit(f"invalid longitude bounds: WEATHER_ML_LON_MIN={LON_MIN} WEATHER_ML_LON_MAX={LON_MAX}")
if not (LAT_MIN <= SITE_LAT <= LAT_MAX):
    raise SystemExit(f"WEATHER_ML_SITE_LAT={SITE_LAT} lies outside [{LAT_MIN}, {LAT_MAX}]")
if not (LON_MIN <= SITE_LON <= LON_MAX):
    raise SystemExit(f"WEATHER_ML_SITE_LON={SITE_LON} lies outside [{LON_MIN}, {LON_MAX}]")

# Radar label grid: the MRMS 0.01-degree grid cropped to the domain. MRMS grid
# points sit at x.xx5 degrees, hence the 0.005 offsets. Override if your crops differ.
STEP = float(env("WEATHER_ML_GRID_STEP", "0.01"))
LAT0 = float(env("WEATHER_ML_GRID_LAT0", str(round(LAT_MAX - STEP / 2, 6))))
LON0 = float(env("WEATHER_ML_GRID_LON0", str(round(LON_MIN + STEP / 2, 6))))
NLAT = int(env("WEATHER_ML_GRID_NLAT", str(int(math.floor((LAT_MAX - LAT_MIN) / STEP + 1e-6)))))
NLON = int(env("WEATHER_ML_GRID_NLON", str(int(math.floor((LON_MAX - LON_MIN) / STEP + 1e-6)))))

# NEXRAD Level II site used for radar labels that predate the MRMS archive.
NEXRAD_SITE = (env("WEATHER_ML_NEXRAD_SITE", "KXXX") or "KXXX").upper()

# ---------------------------------------------------------------- memory & frame-cache scaling (R10)
# Maximum resized GOES frames held simultaneously in trainer RAM LRU (~1.14 MiB/frame; 512 ~= 585 MiB, 0 = pure SSD).
GOES_RAM_CACHE_FRAMES = max(0, int(env("WEATHER_ML_GOES_RAM_CACHE_FRAMES", "512")))
# Maximum resized radar frames held simultaneously in trainer RAM LRU (~0.34 MiB/frame; 1024 ~= 350 MiB, 0 = pure SSD).
RADAR_RAM_CACHE_FRAMES = max(0, int(env("WEATHER_ML_RADAR_RAM_CACHE_FRAMES", "1024")))
# Age- and disk-budget pruning for unreferenced files under <ROOT>/cache/frames/ (<= 0 disables that limit).
FRAME_CACHE_MAX_AGE_DAYS = float(env("WEATHER_ML_FRAME_CACHE_MAX_AGE_DAYS", "45"))
FRAME_CACHE_MAX_GIB = float(env("WEATHER_ML_FRAME_CACHE_MAX_GIB", "40"))
# Quiet-period training downsampling once total training samples exceed threshold (val/benchmark untouched).
QUIET_TRAIN_STRIDE = max(1, int(env("WEATHER_ML_QUIET_TRAIN_STRIDE", "3")))
QUIET_DOWNSAMPLE_AFTER_SAMPLES = max(0, int(env("WEATHER_ML_QUIET_DOWNSAMPLE_AFTER_SAMPLES", "8000")))

# ---------------------------------------------------------------- retrain cadence & confirmation split (R6)
# Scheduled daily task checks these triggers BEFORE unloading LM Studio ('triggered' vs 'always').
RETRAIN_TRIGGER_MODE = (env("WEATHER_ML_RETRAIN_TRIGGER_MODE", "triggered") or "triggered").lower()
RETRAIN_MAX_DAYS = float(env("WEATHER_ML_RETRAIN_MAX_DAYS", "7"))
RETRAIN_MIN_NEW_WET_SAMPLES = max(1, int(env("WEATHER_ML_RETRAIN_MIN_NEW_WET_SAMPLES", "24")))
RETRAIN_ON_NEW_HIST_EVENT = (env("WEATHER_ML_RETRAIN_ON_NEW_HIST_EVENT", "1") or "1").lower() not in ("0", "false", "no")



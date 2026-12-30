"""Shared constants, atomic I/O, data discovery, GOES/radar frame caches, and stratified splitting (`Wave 3` `R12`)."""
from __future__ import annotations

import collections
import collections.abc
import datetime as dt
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import wm_config as cfg  # noqa: E402
import advection as adv  # noqa: E402
import goes_align  # noqa: E402

ROOT = cfg.ROOT
CACHE = ROOT / "cache"
NEXRAD_CACHE = CACHE / "nexrad_mrms"
FRAME_CACHE = CACHE / "frames"
CKPT = ROOT / "checkpoints"
CURRENT_PTR = CKPT / "current.json"
ACTIVE_SUMMARY = CKPT / "active_summary.json"
BENCHMARK_FILE = CKPT / "benchmark_groups.json"
CONFIRMATION_FILE = CKPT / "confirmation_groups.json"
LOGS = cfg.LOGS

NLAT, NLON = cfg.NLAT, cfg.NLON
LAT0, LON0, STEP = cfg.LAT0, cfg.LON0, cfg.STEP
SITE_LAT, SITE_LON = cfg.SITE_LAT, cfg.SITE_LON
BOX_KM = cfg.BOX_KM
MULTISCALE_BOX_KM: tuple[tuple[str, float], ...] = (("5km", 5.0), ("25km", 25.0))
OUT_H, OUT_W = 232, 368          # GOES native is (231, 364); pad to multiples of 8
SLOT = dt.timedelta(minutes=10)
HIST_OFFSETS = (-30, -20, -10, 0)  # stacked input frames
LEADS = (0, 30, 60)
RADAR_HIST_OFFSETS = (-50, -40, -30, -20, -10, 0)
RADAR_FWD_OFFSETS = (10, 20, 30, 40, 50, 60)
MIN_PRECIP_WINDOW_60_SLOTS = 5
TRAIN_RADAR_LAG10_PROB = 0.35
GOES_MAX_VALID_DQF = 1
DQF_MISSING_SENTINEL = 255
UINT16_FILL_DEFAULT = 65535
BANDS = ["CMI_C02", "CMI_C07", "CMI_C08", "CMI_C09", "CMI_C13", "CMI_C14", "CMI_C15"]

OUT_CH = ["refl_p30", "refl_p60", "prate_p30"]
STAGE2_EXCEED_CH = ["logit_refl20_p30", "logit_refl35_p30", "logit_refl20_p60", "logit_refl35_p60"]
STAGE2_ALL_OUT_CH = [*OUT_CH, *STAGE2_EXCEED_CH]
STAGE2_OFFLINE_CIN = len(HIST_OFFSETS) * len(BANDS)  # 28
STAGE2_ONLINE_EXTRA_CH = [
    "r0_refl_norm",
    "r0_valid_mask",
    "r_prev_refl_norm",
    "adv_refl_p30_norm",
    "adv_refl_p60_norm",
    "adv_prate_p30_norm",
    "flow_vx_norm",
    "flow_vy_norm",
]
STAGE2_ONLINE_CIN = STAGE2_OFFLINE_CIN + len(STAGE2_ONLINE_EXTRA_CH)  # 36
REFL_SCALE = 70.0
REFL_MAX_CLIP = 85.0
PRATE_SCALE = 100.0
WET_DBZ_THRESHOLD = 20.0
RETRAIN_SKIP_EXIT_CODE = 10

STAGE1_TARGETS = ("y_refl_30", "y_refl_60", "y_prate_30", "y_prate_60")
STAGE1_MULTISCALE_TARGETS = ("y_refl_5km_30", "y_refl_5km_60", "y_refl_25km_30", "y_refl_25km_60")
STAGE1_PROB_SPECS = (
    ("prob_refl20_30", "y_refl_30", 20.0),
    ("prob_refl35_30", "y_refl_30", 35.0),
    ("prob_refl20_60", "y_refl_60", 20.0),
    ("prob_refl35_60", "y_refl_60", 35.0),
    ("prob_refl20_25km_30", "y_refl_25km_30", 20.0),
    ("prob_refl35_25km_30", "y_refl_25km_30", 35.0),
    ("prob_refl20_25km_60", "y_refl_25km_60", 20.0),
    ("prob_refl35_25km_60", "y_refl_25km_60", 35.0),
    # NOTE: despite the "precip" name this is NOT a rain-rate probability: it is
    # P(5 km site-box max reflectivity >= 20 dBZ at any time within the next 60 minutes).
    # The key is kept unchanged because saved models, scoreboards and summaries depend on it.
    ("prob_precip_site_60", "y_refl_5km_max60", 20.0),
)

PRIMARY_SUCCESS_METRIC = {
    "id": "bss_25km_35dbz_mean_30_60_vs_advection",
    "name": "Mean Brier Skill Score of P(>=35 dBZ within 25 km) at +30/+60 min vs semi-Lagrangian advection",
    "probability_keys": ["prob_refl35_25km_30", "prob_refl35_25km_60"],
    "fallback_probability_keys": ["prob_refl20_25km_30", "prob_refl20_25km_60"],
    "companion_metrics": [
        "bss_25km_35dbz_vs_persistence",
        "prob_precip_site_60_bss_vs_advection",
        "csi20_25km",
        "csi35_25km",
        "wet_only_rmse_25km",
    ],
    "stage2_status": "two_track_online_radar_residual_and_offline_satellite",
}

GOES_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})")
RADAR_RE = re.compile(r"^(\d{8})_(\d{4})\.npz$")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- atomic IO & checkpoint pointers
# Sample process umask once at import time so thread-safe mkstemp writes restore standard 0644
# (or custom WEATHER_ML_DATA_FILE_MODE) permissions instead of mkstemp's hardcoded 0600.
_INIT_UMASK = os.umask(0o022)
os.umask(_INIT_UMASK)


def _chmod_umask_readable(path: Path) -> None:
    raw = os.environ.get("WEATHER_ML_DATA_FILE_MODE", "").strip()
    mode = (0o666 & ~_INIT_UMASK)
    if raw:
        try:
            parsed = int(raw, 8)
            if 0 < parsed <= 0o777:
                mode = parsed
        except ValueError:
            pass
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _os_replace_with_retry(src: Path, dst: Path, retries: int = 5, delay_s: float = 0.05) -> None:
    """Replace dst with src atomically, retrying brief transient Windows file-lock sharing violations."""
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(delay_s * (2 ** attempt))
    try:
        src.unlink(missing_ok=True)
    except OSError:
        pass
    assert last_err is not None
    raise last_err


def atomic_write_text(path: Path, text: str, retries: int = 5, delay_s: float = 0.05) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        _chmod_umask_readable(tmp)
        _os_replace_with_retry(tmp, path, retries=retries, delay_s=delay_s)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj, **json_kw) -> None:
    kw = {"indent": 2}
    kw.update(json_kw)
    atomic_write_text(path, json.dumps(obj, **kw))


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    os.close(fd)
    tmp = Path(tmp_str)
    try:
        shutil.copy2(src, tmp)
        _chmod_umask_readable(tmp)
        _os_replace_with_retry(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _best_effort_atomic_copy(src: Path, dst: Path, retries: int = 5, delay_s: float = 0.10) -> str | None:
    """Mirror a file atomically with brief retries so transient Windows file locks do not abort promotion."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        fd, tmp_str = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
        os.close(fd)
        tmp = Path(tmp_str)
        try:
            shutil.copy2(src, tmp)
            _chmod_umask_readable(tmp)
            os.replace(tmp, dst)
            return None
        except OSError as exc:
            last_err = exc
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt + 1 < retries:
                time.sleep(delay_s)
    return f"{dst.name}: {last_err!r}"


def atomic_torch_save(obj, path: Path) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_str)
    try:
        torch.save(obj, tmp)
        _chmod_umask_readable(tmp)
        _os_replace_with_retry(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _safe_numpy_torch_globals() -> list:
    """Minimal NumPy array/scalar reconstruction globals for legacy `.pt` checkpoints (`weights_only=True`)."""
    allowed: list = [np.ndarray, np.dtype]
    for mod_name in ("numpy._core.multiarray", "numpy.core.multiarray"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            try:
                mod = __import__(mod_name, fromlist=["_reconstruct", "scalar"])
            except ImportError:
                continue
        for attr in ("_reconstruct", "scalar"):
            fn = getattr(mod, attr, None)
            if fn is not None and fn not in allowed:
                allowed.append(fn)
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None:
        for name in dir(dtypes_mod):
            if name.endswith("DType"):
                cls = getattr(dtypes_mod, name, None)
                if isinstance(cls, type) and cls not in allowed:
                    allowed.append(cls)
    return allowed


def safe_torch_load(path: Path | str, map_location="cpu"):
    """Load a Stage 2 `.pt` checkpoint strictly with `weights_only=True` (never arbitrary pickle execution).

    New checkpoints store `g_mean`/`g_std` as plain Python float lists and load on the first pass.
    Pre-existing checkpoints containing 7-element `float32` NumPy arrays fall back to `weights_only=True`
    scoped to `_safe_numpy_torch_globals()`.
    """
    import torch

    p = Path(path)
    try:
        return torch.load(p, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        msg = str(exc)
        if not isinstance(exc, pickle.UnpicklingError) and "weights_only" not in msg and "Unsupported global" not in msg:
            raise
        safe_fn = getattr(getattr(torch, "serialization", None), "safe_globals", None)
        if safe_fn is None:
            raise
        with safe_fn(_safe_numpy_torch_globals()):
            return torch.load(p, map_location=map_location, weights_only=True)


def atomic_lgb_save(booster, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_str)
    try:
        booster.save_model(str(tmp))
        _chmod_umask_readable(tmp)
        _os_replace_with_retry(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def touch_train_lock(lock_path: Path | None = None) -> None:
    """Refresh train.lock mtime as a liveness heartbeat when held by an outer training wrapper."""
    lp = lock_path or (CACHE / "train.lock")
    try:
        if lp.is_file():
            os.utime(lp, None)
    except OSError:
        pass


def _resolve_ckpt_rel(ckpt_root: Path, rel_or_abs: str | None) -> Path | None:
    """Resolve a relative checkpoint pointer strictly inside `ckpt_root` (rejecting absolute, UNC, and `..` paths)."""
    if not rel_or_abs or not isinstance(rel_or_abs, str):
        return None
    raw = rel_or_abs.strip()
    if not raw or raw.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", raw):
        return None
    p = Path(raw.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        return None
    base_res = Path(ckpt_root).resolve(strict=False)
    cand_res = (base_res / p).resolve(strict=False)
    if cand_res == base_res or not cand_res.is_relative_to(base_res):
        return None
    return Path(ckpt_root) / p


def resolve_active_checkpoints(ckpt_root: Path | None = None) -> dict:
    """Resolve active Stage 1 directory and Stage 2 checkpoint via current.json (with legacy fallback).

    Wave 2b (R6): supports decoupled per-stage pointers (`stage1_run_id`, `stage2_run_id`, and per-stage
    split provenance) while remaining 100% compatible with pre-Wave-2b single-run `current.json` pointers.
    """
    base = ckpt_root or CKPT
    ptr_file = base / "current.json"
    active_summ = base / "active_summary.json"
    latest_summ = base / "latest_summary.json"
    if ptr_file.is_file():
        try:
            ptr = json.loads(ptr_file.read_text(encoding="utf-8"))
            if not isinstance(ptr, dict):
                raise ValueError("current.json root must be a JSON object")
            s1 = _resolve_ckpt_rel(base, ptr.get("stage1_dir"))
            s2 = _resolve_ckpt_rel(base, ptr.get("stage2_best"))
            s2_on_raw = _resolve_ckpt_rel(base, ptr.get("stage2_online_best"))
            if ptr.get("stage2_online_best") and s2_on_raw is None:
                log(
                    f"WARNING: current.json stage2_online_best={ptr.get('stage2_online_best')!r} "
                    f"rejected outside {base}; ignoring online Stage 2 pointer"
                )
            s2_on = s2_on_raw if (s2_on_raw is not None and s2_on_raw.is_file()) else None
            summ = _resolve_ckpt_rel(base, ptr.get("summary"))
            if s1 is not None and s2 is not None and s1.is_dir() and s2.is_file():
                summ_path = (
                    summ if (summ and summ.is_file())
                    else (active_summ if active_summ.is_file() else latest_summ)
                )
                tr_g = list(ptr.get("train_groups") or [])
                va_g = list(ptr.get("val_groups") or [])
                bm_g = list(ptr.get("benchmark_groups") or [])
                if not (tr_g or va_g or bm_g) and summ_path.is_file():
                    try:
                        s_obj = json.loads(summ_path.read_text(encoding="utf-8"))
                        if s_obj.get("run_id") == ptr.get("run_id"):
                            sp = s_obj.get("split") or {}
                            tr_g = list(sp.get("train_groups") or [])
                            va_g = list(sp.get("val_groups") or [])
                            bm_g = list(sp.get("benchmark_groups") or [])
                    except Exception:
                        pass
                s1_tr = list(ptr.get("stage1_train_groups") or tr_g)
                s1_va = list(ptr.get("stage1_val_groups") or va_g)
                s1_bm = list(ptr.get("stage1_benchmark_groups") or bm_g)
                s2_tr = list(ptr.get("stage2_train_groups") or tr_g)
                s2_va = list(ptr.get("stage2_val_groups") or va_g)
                s2_bm = list(ptr.get("stage2_benchmark_groups") or bm_g)
                s2o_tr = list(ptr.get("stage2_online_train_groups") or (tr_g if s2_on is not None else []))
                s2o_va = list(ptr.get("stage2_online_val_groups") or (va_g if s2_on is not None else []))
                s2o_bm = list(ptr.get("stage2_online_benchmark_groups") or (bm_g if s2_on is not None else []))
                rid = ptr.get("run_id")
                s1_rid = ptr.get("stage1_run_id") or rid
                s2_rid = ptr.get("stage2_run_id") or rid
                s2o_rid = ptr.get("stage2_online_run_id") or (rid if s2_on is not None else None)
                return {
                    "source": "current.json",
                    "run_id": rid,
                    "previous_run_id": ptr.get("previous_run_id"),
                    "promoted_utc": ptr.get("promoted_utc"),
                    "stage1_run_id": s1_rid,
                    "previous_stage1_run_id": ptr.get("previous_stage1_run_id"),
                    "stage1_promoted_utc": ptr.get("stage1_promoted_utc") or ptr.get("promoted_utc"),
                    "stage2_run_id": s2_rid,
                    "previous_stage2_run_id": ptr.get("previous_stage2_run_id"),
                    "stage2_promoted_utc": ptr.get("stage2_promoted_utc") or ptr.get("promoted_utc"),
                    "stage2_online_run_id": s2o_rid,
                    "previous_stage2_online_run_id": ptr.get("previous_stage2_online_run_id"),
                    "stage2_online_promoted_utc": ptr.get("stage2_online_promoted_utc"),
                    "stage1_dir": s1,
                    "stage2_best": s2,
                    "stage2_online_best": s2_on,
                    "summary_path": summ_path,
                    "train_groups": tr_g,
                    "val_groups": va_g,
                    "benchmark_groups": bm_g,
                    "stage1_train_groups": s1_tr,
                    "stage1_val_groups": s1_va,
                    "stage1_benchmark_groups": s1_bm,
                    "stage2_train_groups": s2_tr,
                    "stage2_val_groups": s2_va,
                    "stage2_benchmark_groups": s2_bm,
                    "stage2_online_train_groups": s2o_tr,
                    "stage2_online_val_groups": s2o_va,
                    "stage2_online_benchmark_groups": s2o_bm,
                    "has_split_provenance": bool(tr_g or va_g or bm_g),
                    "stage1_has_split_provenance": bool(s1_tr or s1_va or s1_bm),
                    "stage2_has_split_provenance": bool(s2_tr or s2_va or s2_bm),
                    "stage2_online_has_split_provenance": bool(s2o_tr or s2o_va or s2o_bm),
                    "legacy_backup_dir": ptr.get("legacy_backup_dir"),
                }
            reasons: list[str] = []
            if s1 is None:
                reasons.append(f"stage1_dir={ptr.get('stage1_dir')!r} rejected")
            elif not s1.is_dir():
                reasons.append(f"stage1_dir={s1} missing")
            if s2 is None:
                reasons.append(f"stage2_best={ptr.get('stage2_best')!r} rejected")
            elif not s2.is_file():
                reasons.append(f"stage2_best={s2} missing")
            log(
                f"WARNING: {ptr_file} invalid or incomplete ({', '.join(reasons) or 'unresolved pointers'}); "
                "falling back to legacy checkpoint mirrors"
            )
        except Exception as exc:
            log(f"WARNING: failed to parse {ptr_file} ({exc!r}); falling back to legacy checkpoint mirrors")
    s1_legacy = base / "stage1_lgbm"
    s2_legacy = base / "stage2_unet" / "best.pt"
    s2_on_legacy = base / "stage2_unet" / "best_online.pt"
    return {
        "source": "legacy",
        "run_id": None,
        "previous_run_id": None,
        "promoted_utc": None,
        "stage1_run_id": None,
        "previous_stage1_run_id": None,
        "stage1_promoted_utc": None,
        "stage2_run_id": None,
        "previous_stage2_run_id": None,
        "stage2_promoted_utc": None,
        "stage2_online_run_id": None,
        "previous_stage2_online_run_id": None,
        "stage2_online_promoted_utc": None,
        "stage1_dir": s1_legacy,
        "stage2_best": s2_legacy,
        "stage2_online_best": s2_on_legacy if s2_on_legacy.is_file() else None,
        "summary_path": active_summ if active_summ.is_file() else latest_summ,
        "train_groups": [],
        "val_groups": [],
        "benchmark_groups": [],
        "stage1_train_groups": [],
        "stage1_val_groups": [],
        "stage1_benchmark_groups": [],
        "stage2_train_groups": [],
        "stage2_val_groups": [],
        "stage2_benchmark_groups": [],
        "stage2_online_train_groups": [],
        "stage2_online_val_groups": [],
        "stage2_online_benchmark_groups": [],
        "has_split_provenance": False,
        "stage1_has_split_provenance": False,
        "stage2_has_split_provenance": False,
        "stage2_online_has_split_provenance": False,
        "legacy_backup_dir": None,
    }


def data_root() -> Path:
    root = cfg.find_data_root("historical") or cfg.find_data_root("live")
    if root is None:
        raise SystemExit(cfg.data_root_help())
    return root


def live_data_root() -> Path:
    """Resolve data root for live inference: prefer live/, fall back to historical/."""
    root = cfg.find_data_root("live") or cfg.find_data_root("historical")
    if root is None:
        raise SystemExit(cfg.data_root_help())
    return root


def slot_floor(t: dt.datetime) -> dt.datetime:
    return t.replace(minute=t.minute - t.minute % 10, second=0, microsecond=0)


def goes_slot(name: str) -> dt.datetime | None:
    if name.startswith(".") or ".tmp" in name:
        return None
    m = GOES_RE.search(name)
    if m:
        y, doy, hh, mm = map(int, m.groups())
        t = dt.datetime(y, 1, 1) + dt.timedelta(days=doy - 1, hours=hh, minutes=mm)
        # scan starts ~1-3 min after the slot; round to nearest 10 min
        return slot_floor(t + dt.timedelta(minutes=5))
    mr = RADAR_RE.match(name)
    if mr:
        return slot_floor(dt.datetime.strptime(mr.group(1) + mr.group(2), "%Y%m%d%H%M"))
    return None


def radar_slot(name: str) -> dt.datetime | None:
    if name.startswith(".") or ".tmp" in name:
        return None
    m = RADAR_RE.match(name)
    return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M") if m else None


# ---------------------------------------------------------------- discovery
class Group:
    def __init__(self, name: str, kind: str, goes_dir: Path, radar_dir: Path | None, radar_src: str, surface_files: list[Path], local_files: list[Path]):
        self.name, self.kind = name, kind
        self.goes_dir, self.radar_dir, self.radar_src = goes_dir, radar_dir, radar_src
        self.surface_files, self.local_files = surface_files, local_files
        self.goes: dict[dt.datetime, Path] = {}
        self.radar: dict[dt.datetime, Path] = {}


def live_day_surface_files(day: Path) -> list[Path]:
    """Prefer deduplicated surface_asos_daily.csv over reading 144 per-10-min snapshots."""
    daily = day / "surface_asos_daily.csv"
    try:
        if daily.is_file() and daily.stat().st_size > 0:
            return [daily]
    except OSError:
        pass
    return sorted(p for p in day.glob("*asos*.csv") if not p.name.startswith("."))


def discover(root: Path) -> list[Group]:
    groups: list[Group] = []
    hist = root / "historical"
    if hist.is_dir():
        for ev in sorted(p for p in hist.iterdir() if p.is_dir()):
            goes = ev / "goes"
            if not goes.is_dir():
                continue
            radar_dir, src = None, "none"
            if (ev / "mrms").is_dir() and any(not p.name.startswith(".") for p in (ev / "mrms").glob("*.npz")):
                radar_dir, src = ev / "mrms", "mrms"
            elif (NEXRAD_CACHE / ev.name).is_dir() and any(not p.name.startswith(".") for p in (NEXRAD_CACHE / ev.name).glob("*.npz")):
                radar_dir, src = NEXRAD_CACHE / ev.name, "nexrad_gridded"
            surf = sorted(p for p in ev.glob("*asos*.csv") if not p.name.startswith("."))
            groups.append(Group(ev.name, "historical", goes, radar_dir, src, surf, []))
    live = root / "live"
    live_surf: list[Path] = []
    live_local: list[Path] = []
    if live.is_dir():
        for day in sorted(live.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9]")):
            if not day.is_dir():
                continue
            goes = day / "goes"
            radar_dir = day / "mrms" if (day / "mrms").is_dir() else None
            surf = live_day_surface_files(day)
            # local station jsonl may live in this UTC day or the neighbouring ones
            local = sorted(p for p in day.glob("local_station*.jsonl") if not p.name.startswith("."))
            live_surf.extend(surf)
            live_local.extend(local)
            name = "live_" + "-".join(day.parts[-3:])
            if not goes.is_dir() and radar_dir is None:
                # surface-only folder (e.g. a UTC day whose GOES landed elsewhere): keep its surface data for neighbours
                continue
            groups.append(Group(name, "live", goes, radar_dir, "mrms" if radar_dir else "none", surf, local))
    # live surface files: share deduplicated daily list across all live groups (loaded once in main())
    for g in groups:
        if g.kind == "live":
            g.surface_files = live_surf
            g.local_files = live_local
    for g in groups:
        if g.goes_dir.is_dir():
            for f in g.goes_dir.glob("*.npz"):
                if f.name.startswith("."):
                    continue
                s = goes_slot(f.name)
                if s is not None:
                    g.goes[s] = f
        if g.radar_dir is not None:
            for f in g.radar_dir.glob("*.npz"):
                if f.name.startswith("."):
                    continue
                s = radar_slot(f.name)
                if s is not None:
                    g.radar[s] = f
    return groups


# ---------------------------------------------------------------- frame cache
def _resize(a: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    if t.ndim == 2:
        t = t[None, None]
    else:
        t = t[None]
    out = F.interpolate(t, size=hw, mode="bilinear", align_corners=False)
    return out[0].numpy()


_GOES_CFG_HASH = hashlib.sha1(
    f"{OUT_H}x{OUT_W}|{NLAT}x{NLON}|{LAT0:.5f},{LON0:.5f},{STEP:.5f}|{cfg.LAT_MIN:.4f},{cfg.LAT_MAX:.4f},{cfg.LON_MIN:.4f},{cfg.LON_MAX:.4f}|lut_v1".encode(),
    usedforsecurity=False,
).hexdigest()[:8]
_RADAR_CFG_HASH = hashlib.sha1(
    f"{OUT_H}x{OUT_W}|{NLAT}x{NLON}|{LAT0:.5f},{LON0:.5f},{STEP:.5f}|{SITE_LAT:.4f},{SITE_LON:.4f},{BOX_KM:.3f}|5km,25km|maxpool_v1".encode(),
    usedforsecurity=False,
).hexdigest()[:8]
GOES_CACHE_PREFIX = f"v4_{_GOES_CFG_HASH}_"
RADAR_CACHE_PREFIX = f"v7_{_RADAR_CFG_HASH}_"
MIN_SITE_REFL_VALID = 0.5
MAX_NPZ_COMPRESSED_BYTES = max(
    1024 * 1024,
    int(os.environ.get("WEATHER_ML_MAX_NPZ_COMPRESSED_BYTES", str(64 * 1024 * 1024))),
)
MAX_NPZ_UNCOMPRESSED_BYTES = max(
    4 * 1024 * 1024,
    int(os.environ.get("WEATHER_ML_MAX_NPZ_UNCOMPRESSED_BYTES", str(256 * 1024 * 1024))),
)
MAX_NPZ_MEMBERS = 64


def _check_safe_npz_file(
    path: Path,
    *,
    max_compressed_bytes: int | None = None,
    max_uncompressed_bytes: int | None = None,
    max_members: int = MAX_NPZ_MEMBERS,
) -> None:
    """Reject oversized or zip-bomb `.npz` archives before `np.load(..., allow_pickle=False)`."""
    cap_comp = MAX_NPZ_COMPRESSED_BYTES if max_compressed_bytes is None else int(max_compressed_bytes)
    cap_uncomp = MAX_NPZ_UNCOMPRESSED_BYTES if max_uncompressed_bytes is None else int(max_uncompressed_bytes)
    p = Path(path)
    st = p.stat()
    if st.st_size > cap_comp:
        raise ValueError(f".npz file {p.name} exceeds compressed cap ({st.st_size} > {cap_comp} bytes)")
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p, "r") as zf:
            infos = zf.infolist()
            if len(infos) > int(max_members):
                raise ValueError(f".npz file {p.name} has too many archive members ({len(infos)} > {int(max_members)})")
            total_uncompressed = 0
            for info in infos:
                if info.filename.endswith((".pkl", ".pickle")):
                    raise ValueError(f".npz file {p.name} contains disallowed pickle member {info.filename!r}")
                total_uncompressed += int(info.file_size)
                if total_uncompressed > cap_uncomp:
                    raise ValueError(
                        f".npz file {p.name} exceeds uncompressed cap ({total_uncompressed} > {cap_uncomp} bytes)"
                    )


def is_site_radar_valid(r: dict | None) -> bool:
    """Return True iff a radar frame has valid reflectivity coverage (>= 50% of the site box)."""
    if r is None:
        return False
    if bool(r.get("refl_missing", False)):
        return False
    if "site_refl_valid" in r:
        v = float(r["site_refl_valid"])
        if not math.isfinite(v) or v < MIN_SITE_REFL_VALID:
            return False
    if "site_refl_max" in r:
        return math.isfinite(float(r["site_refl_max"]))
    if "refl" in r:
        return bool(np.isfinite(r["refl"]).any())
    return False


def normalize_goes_stack(frames: dict[int, np.ndarray], g_mean: np.ndarray, g_std: np.ndarray) -> np.ndarray:
    """Standardize 4x7 satellite bands before zero-filling NaNs so missing pixels map to the band mean (0 z-score)."""
    xs = []
    mean = g_mean[:, None, None]
    std = g_std[:, None, None]
    for o in HIST_OFFSETS:
        a = frames[o].astype(np.float32)
        z = (a - mean) / std
        xs.append(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0))
    return np.concatenate(xs, axis=0)


_CACHE_TAG_BAD = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_cache_component(text: str) -> str:
    """Replace characters that are illegal in Windows filenames."""
    cleaned = _CACHE_TAG_BAD.sub("_", str(text)).strip(" .")
    return cleaned or "x"


def cache_path_tag(path) -> str:
    """Directory tag for frame-cache filenames.

    Keeps the parent components previously joined from parts[-5:-1], but drops
    the filesystem anchor (Windows drive root, UNC share root, or POSIX /) and
    replaces characters that cannot appear in a Windows filename. Live paths
    are deep enough that the anchor is not in that slice, so their tags stay
    unchanged.
    """
    anchor = getattr(path, "anchor", "") or ""
    pieces: list[str] = []
    for part in path.parts[-5:-1]:
        if anchor and part == anchor:
            continue
        cleaned = _safe_cache_component(part)
        if cleaned:
            pieces.append(cleaned)
    return "_".join(pieces) or "frame"


def _source_stat(path: Path) -> tuple[float, int] | None:
    try:
        st = path.stat()
        return float(st.st_mtime), int(st.st_size)
    except OSError:
        return None


def _active_frame_cache() -> Path:
    tw_mod = sys.modules.get("train_weather")
    return getattr(tw_mod, "FRAME_CACHE", FRAME_CACHE) if tw_mod is not None else FRAME_CACHE


def goes_cache_key_for(path: Path, src_size: int | None = None) -> tuple[Path, str]:
    tag = cache_path_tag(path)
    stem = _safe_cache_component(path.stem)
    base_stem = f"{GOES_CACHE_PREFIX}{tag}_{stem}"
    if src_size is None:
        st = _source_stat(path)
        src_size = st[1] if st is not None else 0
    return _active_frame_cache() / "goes" / f"{base_stem}_s{int(src_size)}.npy", base_stem


def radar_cache_key_for(path: Path, src: str, src_size: int | None = None) -> tuple[Path, str]:
    tag = cache_path_tag(path)
    stem = _safe_cache_component(path.stem)
    base_stem = f"{RADAR_CACHE_PREFIX}{_safe_cache_component(src)}_{tag}_{stem}"
    if src_size is None:
        st = _source_stat(path)
        src_size = st[1] if st is not None else 0
    return _active_frame_cache() / "radar" / f"{base_stem}_s{int(src_size)}.npz", base_stem


def _unlink_superseded_cache_siblings(cache_file: Path, base_stem: str, ext: str) -> None:
    parent = cache_file.parent
    if not parent.is_dir():
        return
    for sib in parent.glob(f"{base_stem}*{ext}"):
        if sib.name == cache_file.name or ".tmp" in sib.name or not sib.name.endswith(ext):
            continue
        suffix = sib.name[len(base_stem):-len(ext)]
        if suffix == "" or (suffix.startswith("_s") and suffix[2:].isdigit()):
            try:
                sib.unlink(missing_ok=True)
            except OSError:
                pass


def resample_goes_to_target_grid(
    bands: np.ndarray,
    x_1d: np.ndarray | None = None,
    y_1d: np.ndarray | None = None,
    proj_attrs=None,
) -> np.ndarray:
    """Align 7-band GOES crop onto `(OUT_H, OUT_W)` via exact ABI `(x, y)` LUT (`#7` / `R8`), or `_resize` fallback."""
    arr = np.asarray(bands, dtype=np.float32)
    if (
        x_1d is not None
        and y_1d is not None
        and arr.ndim == 3
        and np.asarray(y_1d).size == arr.shape[1]
        and np.asarray(x_1d).size == arr.shape[2]
        and arr.shape[1] >= 2
        and arr.shape[2] >= 2
    ):
        lats_1d, lons_1d = goes_align.target_latlon_axes(OUT_H, OUT_W, NLAT, NLON, LAT0, LON0, STEP)
        lut = goes_align.build_goes_alignment_lut(x_1d, y_1d, lats_1d, lons_1d, proj_attrs)
        return lut.resample(arr)
    return _resize(arr, (OUT_H, OUT_W))


def unpack_goes_npz(z, *, max_valid_dqf: int = GOES_MAX_VALID_DQF) -> np.ndarray:
    """Unpack `schema_version >= 2` (`bands_packed` + `dqf`) or `schema_version == 1` (`bands`) to `float32 (7, H, W)`."""
    files = set(z.files) if hasattr(z, "files") else set(z.keys())
    if "bands_packed" in files and "band_scales" in files and "band_offsets" in files:
        packed = np.asarray(z["bands_packed"], dtype=np.uint16)
        scales = np.asarray(z["band_scales"], dtype=np.float32)[:, None, None]
        offsets = np.asarray(z["band_offsets"], dtype=np.float32)[:, None, None]
        if "band_fill_values" in files:
            fills = np.asarray(z["band_fill_values"], dtype=np.uint16)[:, None, None]
        else:
            fills = np.uint16(UINT16_FILL_DEFAULT)
        out = packed.astype(np.float32) * scales + offsets
        bad = packed == fills
        if "dqf" in files:
            dqf = np.asarray(z["dqf"], dtype=np.uint8)
            if dqf.shape == packed.shape:
                bad = bad | ((dqf > int(max_valid_dqf)) & (dqf != DQF_MISSING_SENTINEL))
        out[bad] = np.nan
        return out.astype(np.float32)
    if "bands" in files:
        out = np.asarray(z["bands"], dtype=np.float32)
        if "dqf" in files:
            dqf = np.asarray(z["dqf"], dtype=np.uint8)
            if dqf.shape == out.shape:
                out = out.copy()
                out[(dqf > int(max_valid_dqf)) & (dqf != DQF_MISSING_SENTINEL)] = np.nan
        return out
    raise KeyError("GOES .npz contains neither 'bands_packed' nor 'bands'")


def _build_goes_cache(path: Path, key: Path, base_stem: str) -> np.ndarray:
    _check_safe_npz_file(path)
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        bands = unpack_goes_npz(z)
        x_1d = z["x"] if "x" in files else None
        y_1d = z["y"] if "y" in files else None
        proj_attrs = z["proj_attrs"] if "proj_attrs" in files else None
    out = resample_goes_to_target_grid(bands, x_1d=x_1d, y_1d=y_1d, proj_attrs=proj_attrs).astype(np.float16)
    key.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{key.name}.tmp.", dir=str(key.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, out)
            fh.flush()
        _chmod_umask_readable(tmp)
        _os_replace_with_retry(tmp, key)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _unlink_superseded_cache_siblings(key, base_stem, ".npy")
    return out


def ensure_goes_cached(path: Path) -> Path:
    """Ensure resized fp16 GOES .npy exists on local SSD (validating source size + mtime) without holding it in RAM."""
    st = _source_stat(path)
    key, base_stem = goes_cache_key_for(path, st[1] if st is not None else None)
    if st is not None and key.is_file():
        try:
            kst = key.stat()
            if kst.st_size > 0 and kst.st_mtime >= st[0]:
                return key
        except OSError:
            pass
    _build_goes_cache(path, key, base_stem)
    return key


def cached_goes(path: Path) -> np.ndarray:
    st = _source_stat(path)
    key, base_stem = goes_cache_key_for(path, st[1] if st is not None else None)
    if st is not None and key.is_file():
        try:
            kst = key.stat()
            if kst.st_size > 0 and kst.st_mtime >= st[0]:
                return np.load(key)
        except Exception:
            try:
                key.unlink(missing_ok=True)
            except OSError:
                pass
    return _build_goes_cache(path, key, base_stem)


class LazyGoesFrameStore(collections.abc.Mapping):
    """Bounded-RAM LRU store backed by local-SSD GOES `.npy` frame caches (`R10`).

    Keeps trainer RAM O(max_ram_frames) (~585 MiB at 512 frames) instead of growing ~60 GiB/yr
    as live and backfilled storm archives expand, while serving as a drop-in Mapping[Path, np.ndarray]
    for Stage 1 featurization, Stage2Dataset, and Windows `spawn` DataLoader workers.
    """

    def __init__(
        self,
        paths: list[Path] | set[Path] | tuple[Path, ...],
        *,
        max_ram_frames: int | None = None,
        cache_map: dict[Path, Path] | None = None,
    ):
        self._paths: tuple[Path, ...] = tuple(dict.fromkeys(paths))
        self._path_set: set[Path] = set(self._paths)
        cap = cfg.GOES_RAM_CACHE_FRAMES if max_ram_frames is None else int(max_ram_frames)
        self.max_ram_frames: int = max(0, cap)
        self._cache_map: dict[Path, Path] = dict(cache_map) if cache_map is not None else {}
        self._lru: collections.OrderedDict[Path, np.ndarray] = collections.OrderedDict()
        self._lock = threading.Lock()
        self.hits: int = 0
        self.misses: int = 0
        self.peak_resident_frames: int = 0

    def warm_ssd(self, workers: int = 8) -> dict[Path, Path]:
        if not self._paths:
            return self._cache_map
        n_w = max(1, int(workers))
        if n_w == 1 or len(self._paths) <= 2:
            keys = [ensure_goes_cached(p) for p in self._paths]
        else:
            with ThreadPoolExecutor(n_w) as ex:
                keys = list(ex.map(ensure_goes_cached, self._paths))
        self._cache_map = dict(zip(self._paths, keys))
        return self._cache_map

    def active_cache_filenames(self) -> set[str]:
        return {ck.name for ck in self._cache_map.values()}

    @property
    def resident_frames(self) -> int:
        with self._lock:
            return len(self._lru)

    def clear_ram(self) -> None:
        with self._lock:
            self._lru.clear()

    def __len__(self) -> int:
        return len(self._paths)

    def __iter__(self):
        return iter(self._paths)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, Path) and (key in self._path_set or key in self._cache_map)

    def __getitem__(self, path: Path) -> np.ndarray:
        if not isinstance(path, Path):
            raise KeyError(path)
        if self.max_ram_frames > 0:
            with self._lock:
                cached_arr = self._lru.get(path)
                if cached_arr is not None:
                    self._lru.move_to_end(path)
                    self.hits += 1
                    return cached_arr

        arr: np.ndarray | None = None
        ck = self._cache_map.get(path)
        if ck is not None and ck.is_file():
            try:
                if ck.stat().st_size > 0:
                    arr = np.load(ck)
            except Exception:
                arr = None
        if arr is None:
            st = _source_stat(path)
            if path not in self._path_set and path not in self._cache_map and st is None:
                raise KeyError(path)
            arr = cached_goes(path)
            new_ck, _ = goes_cache_key_for(path, st[1] if st is not None else None)
            with self._lock:
                self._cache_map[path] = new_ck
                self._path_set.add(path)

        with self._lock:
            self.misses += 1
            if self.max_ram_frames > 0:
                self._lru[path] = arr
                self._lru.move_to_end(path)
                while len(self._lru) > self.max_ram_frames:
                    self._lru.popitem(last=False)
                if len(self._lru) > self.peak_resident_frames:
                    self.peak_resident_frames = len(self._lru)
        return arr

    def __getstate__(self) -> dict:
        # Strip resident numpy arrays and threading.Lock for Windows spawn DataLoader workers
        worker_cap = min(self.max_ram_frames, max(32, self.max_ram_frames // 4)) if self.max_ram_frames > 0 else 0
        return {
            "_paths": self._paths,
            "max_ram_frames": worker_cap,
            "_cache_map": self._cache_map,
        }

    def __setstate__(self, state: dict) -> None:
        self._paths = tuple(state.get("_paths", ()))
        self._path_set = set(self._paths)
        self.max_ram_frames = int(state.get("max_ram_frames", 0))
        self._cache_map = dict(state.get("_cache_map", {}))
        self._lru = collections.OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.peak_resident_frames = 0


def compute_goes_norm_stats(
    paths: list[Path],
    goes_store: collections.abc.Mapping,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass streaming per-band GOES nanmean/nanstd without allocating a ~1 GiB stacked float32 tensor."""
    n_bands = len(BANDS)
    if not paths:
        return np.zeros(n_bands, dtype=np.float32), np.ones(n_bands, dtype=np.float32)
    sum_b = np.zeros(n_bands, dtype=np.float64)
    cnt_b = np.zeros(n_bands, dtype=np.int64)
    for p in paths:
        arr = goes_store[p].astype(np.float64, copy=False)
        fin = np.isfinite(arr)
        cnt_b += fin.sum(axis=(1, 2))
        sum_b += np.where(fin, arr, 0.0).sum(axis=(1, 2))
    safe_cnt = np.maximum(cnt_b, 1)
    mean_b = np.where(cnt_b > 0, sum_b / safe_cnt, 0.0)

    sq_b = np.zeros(n_bands, dtype=np.float64)
    for p in paths:
        arr = goes_store[p].astype(np.float64, copy=False)
        fin = np.isfinite(arr)
        diff = np.where(fin, arr - mean_b[:, None, None], 0.0)
        sq_b += (diff * diff).sum(axis=(1, 2))
    std_b = np.where(cnt_b > 0, np.sqrt(sq_b / safe_cnt), 1.0) + 1e-3
    return mean_b.astype(np.float32), std_b.astype(np.float32)


def _is_completely_quiet_sample(
    s: dict,
    radar_arr: dict,
    *,
    max_site_dbz: float = 5.0,
    max_domain_dbz: float = 15.0,
) -> bool:
    """True only when every available radar slot (-50..+60m) on `s` is covered clear-air below thresholds."""
    checked = 0
    for _off, p in (s.get("radar") or {}).items():
        if p is None:
            continue
        r = radar_arr.get((p, s["radar_src"]))
        if r is None or not is_site_radar_valid(r):
            return False
        checked += 1
        s_max = float(r.get("site_refl_max", np.nan))
        if not math.isfinite(s_max) or s_max >= max_site_dbz:
            return False
        refl = r.get("refl")
        if isinstance(refl, np.ndarray) and np.isfinite(refl).any():
            if float(np.nanmax(refl)) >= max_domain_dbz:
                return False
    return checked > 0


def downsample_quiet_train_samples(
    train_s: list[dict],
    radar_arr: dict,
    *,
    stride: int,
) -> tuple[list[dict], dict]:
    """Deterministically stride completely quiet clear-air training samples while preserving 100% of wet/transition rows."""
    st = max(1, int(stride))
    if st <= 1 or not train_s:
        return train_s, {
            "applied": False,
            "stride": st,
            "before": len(train_s),
            "after": len(train_s),
            "quiet_dropped": 0,
            "active_preserved": len(train_s),
        }
    kept: list[dict] = []
    quiet_seen = 0
    quiet_dropped = 0
    active_kept = 0
    for s in train_s:
        if _is_completely_quiet_sample(s, radar_arr):
            if (quiet_seen % st) == 0:
                kept.append(s)
            else:
                quiet_dropped += 1
            quiet_seen += 1
        else:
            kept.append(s)
            active_kept += 1
    return kept, {
        "applied": quiet_dropped > 0,
        "stride": st,
        "before": len(train_s),
        "after": len(kept),
        "quiet_total": quiet_seen,
        "quiet_dropped": quiet_dropped,
        "active_preserved": active_kept,
    }


def _pool_1d_reduce(arr: np.ndarray, n_out: int, axis: int, op: str) -> np.ndarray:
    n_in = arr.shape[axis]
    if n_in == n_out:
        return arr
    if n_in > n_out:
        starts = np.floor(np.arange(n_out, dtype=np.float64) * (float(n_in) / float(n_out))).astype(np.int64)
        if op == "max":
            return np.maximum.reduceat(arr, starts, axis=axis)
        return np.add.reduceat(arr, starts, axis=axis)
    # Upsampling fallback (e.g. coarse synthetic test grids where NLAT < OUT_H)
    idx = np.clip(
        np.floor((np.arange(n_out, dtype=np.float64) + 0.5) * (float(n_in) / float(n_out))).astype(np.int64),
        0,
        max(0, n_in - 1),
    )
    return np.take(arr, idx, axis=axis)


def pool_radar_to_grid(
    field: np.ndarray,
    out_hw: tuple[int, int] = (OUT_H, OUT_W),
    *,
    cov_mask: np.ndarray | None = None,
    mode: str = "max",
    min_valid_frac: float = 0.5,
) -> np.ndarray:
    """Core-preserving NaN-aware 2D block pooling (`max`, `linear_z_mean`, or `mean`) (`Wave 2c` `#6` / `R9`)."""
    a = np.asarray(field, dtype=np.float32)
    oh, ow = int(out_hw[0]), int(out_hw[1])
    if a.size == 0:
        return np.full((oh, ow), np.nan, dtype=np.float32)

    fin = np.isfinite(a)
    cov = np.asarray(cov_mask, dtype=bool) if cov_mask is not None else fin
    ones = np.ones(a.shape, dtype=np.float32)
    tot_cnt = np.maximum(_pool_1d_reduce(_pool_1d_reduce(ones, oh, 0, "sum"), ow, 1, "sum"), 1.0)
    fin_cnt = _pool_1d_reduce(_pool_1d_reduce(fin.astype(np.float32), oh, 0, "sum"), ow, 1, "sum")
    cov_cnt = _pool_1d_reduce(_pool_1d_reduce(cov.astype(np.float32), oh, 0, "sum"), ow, 1, "sum")
    vf = fin_cnt / tot_cnt
    cov_vf = cov_cnt / tot_cnt

    if mode == "max":
        work = np.where(fin, a, -np.inf).astype(np.float32)
        pooled = _pool_1d_reduce(_pool_1d_reduce(work, oh, 0, "max"), ow, 1, "max")
        return np.where(vf >= min_valid_frac, pooled, np.where(cov_vf >= min_valid_frac, 0.0, np.nan)).astype(np.float32)
    if mode == "linear_z_mean":
        z_lin = np.where(fin, np.power(10.0, 0.1 * np.clip(a, -30.0, REFL_MAX_CLIP)), 0.0).astype(np.float64)
        z_sum = _pool_1d_reduce(_pool_1d_reduce(z_lin, oh, 0, "sum"), ow, 1, "sum")
        z_mean = z_sum / np.maximum(fin_cnt.astype(np.float64), 1.0)
        dbz = np.where(z_mean > 1e-12, 10.0 * np.log10(np.maximum(z_mean, 1e-12)), 0.0)
        return np.where(vf >= min_valid_frac, dbz, np.where(cov_vf >= min_valid_frac, 0.0, np.nan)).astype(np.float32)
    if mode == "mean":
        v_sum = _pool_1d_reduce(_pool_1d_reduce(np.where(fin, a, 0.0).astype(np.float32), oh, 0, "sum"), ow, 1, "sum")
        mean_v = v_sum / np.maximum(fin_cnt, 1.0)
        return np.where(vf >= min_valid_frac, mean_v, np.nan).astype(np.float32)
    raise ValueError(f"Unsupported radar pooling mode: {mode!r}")


def verify_radar_grid_axes(
    lat: np.ndarray | None,
    lon: np.ndarray | None,
    *,
    expected_bounds: tuple[float, float, float, float] | None = None,
    tol_deg: float | None = None,
) -> tuple[bool, bool]:
    """Verify saved radar `lat`/`lon` axes match configured domain bounds (`Wave 3` `R11`).

    Returns `(flip_lat, flip_lon)` booleans so south-to-north ascending `lat` (or east-to-west `lon`)
    is oriented to canonical north-to-south (`lat[0] > lat[-1]`), west-to-east (`lon[0] < lon[-1]`).
    Raises `ValueError` if axes are empty, non-finite, non-monotonic, or outside configured domain bounds.
    """
    if lat is None or lon is None:
        return False, False
    la = np.asarray(lat, dtype=np.float64).ravel()
    lo = np.asarray(lon, dtype=np.float64).ravel()
    if la.size == 0 or lo.size == 0:
        raise ValueError("Empty radar lat/lon coordinate axis")
    if not (np.isfinite(la).all() and np.isfinite(lo).all()):
        raise ValueError("Non-finite radar lat/lon coordinate axis")
    if la.size >= 2:
        d_la = np.diff(la)
        if not (np.all(d_la < 0) or np.all(d_la > 0)):
            raise ValueError("Non-monotonic radar latitude axis")
    if lo.size >= 2:
        d_lo = np.diff(lo)
        if not (np.all(d_lo > 0) or np.all(d_lo < 0)):
            raise ValueError("Non-monotonic radar longitude axis")
    lat_min, lat_max, lon_min, lon_max = (
        expected_bounds if expected_bounds is not None else (cfg.LAT_MIN, cfg.LAT_MAX, cfg.LON_MIN, cfg.LON_MAX)
    )
    tol = float(tol_deg) if tol_deg is not None else max(0.25, 3.0 * float(STEP))
    f_lat_min, f_lat_max = float(la.min()), float(la.max())
    f_lon_min, f_lon_max = float(lo.min()), float(lo.max())
    if (
        abs(f_lat_min - float(lat_min)) > tol
        or abs(f_lat_max - float(lat_max)) > tol
        or abs(f_lon_min - float(lon_min)) > tol
        or abs(f_lon_max - float(lon_max)) > tol
    ):
        raise ValueError(
            f"Radar .npz lat/lon bounds [{f_lat_min:.3f},{f_lat_max:.3f}]x[{f_lon_min:.3f},{f_lon_max:.3f}] "
            f"mismatch configured domain [{float(lat_min):.3f},{float(lat_max):.3f}]x[{float(lon_min):.3f},{float(lon_max):.3f}] "
            f"(tol={tol:.3f} deg)"
        )
    flip_lat = bool(la.size >= 2 and la[0] < la[-1])
    flip_lon = bool(lo.size >= 2 and lo[0] > lo[-1])
    return flip_lat, flip_lon


def cached_radar(path: Path, src: str) -> dict[str, np.ndarray]:
    st = _source_stat(path)
    key, base_stem = radar_cache_key_for(path, src, st[1] if st is not None else None)
    if st is not None and key.is_file():
        try:
            kst = key.stat()
            if kst.st_size > 0 and kst.st_mtime >= st[0]:
                with np.load(key, allow_pickle=False) as z:
                    loaded = {k: z[k] for k in z.files}
                loaded["_cache_key"] = np.str_(str(key))
                return loaded
        except Exception:
            try:
                key.unlink(missing_ok=True)
            except OSError:
                pass
    _check_safe_npz_file(path)
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        missing = {str(x) for x in z["missing"]} if "missing" in files else set()
        refl_missing = ("reflectivity" not in files) or ("reflectivity" in missing)
        refl = (
            z["reflectivity"].astype(np.float32)
            if not refl_missing
            else np.full((NLAT, NLON), np.nan, np.float32)
        )
        pr = z["precip_rate"].astype(np.float32) if ("precip_rate" in files and "precip_rate" not in missing) else None
        pflag = np.asarray(z["precip_flag"]) if ("precip_flag" in files and "precip_flag" not in missing) else None
        mesh = z["mesh"].astype(np.float32) if ("mesh" in files and "mesh" not in missing) else None
        lat_ax = z["lat"] if "lat" in files else None
        lon_ax = z["lon"] if "lon" in files else None

    if lat_ax is not None and lon_ax is not None:
        flip_lat, flip_lon = verify_radar_grid_axes(lat_ax, lon_ax)
        if flip_lat:
            refl = refl[::-1, :]
            if pr is not None and pr.ndim == 2:
                pr = pr[::-1, :]
            if pflag is not None and pflag.ndim == 2:
                pflag = pflag[::-1, :]
            if mesh is not None and mesh.ndim == 2:
                mesh = mesh[::-1, :]
        if flip_lon:
            refl = refl[:, ::-1]
            if pr is not None and pr.ndim == 2:
                pr = pr[:, ::-1]
            if pflag is not None and pflag.ndim == 2:
                pflag = pflag[:, ::-1]
            if mesh is not None and mesh.ndim == 2:
                mesh = mesh[:, ::-1]

    # Distinguish true radar coverage (finite reflectivity, MRMS precip_flag >= 0, or finite MRMS precip_rate)
    # from missing reflectivity / radar outages (-999 reflectivity & -3 precip_flag/precip_rate) so missing
    # radar is never mislabeled as 0.0 dBZ dry clear air.
    if refl_missing:
        cov_mask = np.zeros(refl.shape, dtype=bool)
    else:
        cov_mask = np.isfinite(refl)
        if src == "mrms":
            if pflag is not None and pflag.shape == refl.shape:
                cov_mask = cov_mask | (pflag >= 0)
            if pr is not None and pr.shape == refl.shape:
                cov_mask = cov_mask | np.isfinite(pr)

    # Wave 2c (#6 / R9): core-preserving 2D block max-pooling on reflectivity (avoids dBZ bilinear smoothing)
    filled = pool_radar_to_grid(refl, (OUT_H, OUT_W), cov_mask=cov_mask, mode="max")
    out["refl"] = filled.astype(np.float16)
    out["refl_missing"] = np.uint8(1 if refl_missing else 0)
    out["grid_refl_valid"] = np.float32(cov_mask.mean()) if cov_mask.size else np.float32(0.0)
    if pr is not None:
        p = pool_radar_to_grid(pr, (OUT_H, OUT_W), mode="mean")
        out["prate"] = np.where(np.isfinite(p), np.clip(p, 0.0, None), np.nan).astype(np.float16)
    if mesh is not None:
        out["mesh_max"] = np.float32(np.nanmax(mesh)) if np.isfinite(mesh).any() else np.float32(np.nan)
    # Site box scalars on the native MRMS grid (50 km default + Wave 2b R5 5 km & 25 km hyperlocal boxes).
    # Clamp sub-zero clear-air returns (e.g. -8 dBZ) to 0.0 dBZ ONLY when >= 50% of the box has valid
    # radar coverage; when reflectivity is missing or coverage < 0.5, emit NaN so the slot is treated as absent.
    li, lj = site_box_indices()
    box = refl[np.ix_(li, lj)]
    box_cov = float(cov_mask[np.ix_(li, lj)].mean()) if box.size else 0.0
    out["site_refl_valid"] = np.float32(box_cov)
    if refl_missing or box_cov < MIN_SITE_REFL_VALID:
        out["site_refl_max"] = np.float32(np.nan)
    else:
        raw_site_max = float(np.nanmax(box)) if np.isfinite(box).any() else 0.0
        out["site_refl_max"] = np.float32(max(0.0, raw_site_max))
    for tag, hkm in MULTISCALE_BOX_KM:
        li_m, lj_m = site_box_indices_km(hkm)
        sub_b = refl[np.ix_(li_m, lj_m)]
        sub_cov = float(cov_mask[np.ix_(li_m, lj_m)].mean()) if sub_b.size else 0.0
        out[f"site_{tag}_refl_valid"] = np.float32(sub_cov)
        if refl_missing or sub_cov < MIN_SITE_REFL_VALID:
            out[f"site_{tag}_refl_max"] = np.float32(np.nan)
        else:
            raw_sub_max = float(np.nanmax(sub_b)) if np.isfinite(sub_b).any() else 0.0
            out[f"site_{tag}_refl_max"] = np.float32(max(0.0, raw_sub_max))
    if pr is not None and not refl_missing and box_cov >= MIN_SITE_REFL_VALID:
        pb = pr[np.ix_(li, lj)]
        pb_valid = float(np.isfinite(pb).mean()) if pb.size else 0.0
        out["site_prate_valid"] = np.float32(pb_valid)
        if pb_valid >= MIN_SITE_REFL_VALID:
            raw_pr_max = float(np.nanmax(pb)) if np.isfinite(pb).any() else 0.0
            out["site_prate_max"] = np.float32(max(0.0, raw_pr_max))
    key.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{key.name}.tmp.", dir=str(key.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **out)
            fh.flush()
        _chmod_umask_readable(tmp)
        _os_replace_with_retry(tmp, key)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _unlink_superseded_cache_siblings(key, base_stem, ".npz")
    ret = dict(out)
    ret["_cache_key"] = np.str_(str(key))
    return ret


def ensure_radar_cached(path: Path, src: str) -> Path:
    """Ensure pooled fp16 radar `.npz` cache exists on local SSD without keeping the frame dict in RAM."""
    st = _source_stat(path)
    key, _base_stem = radar_cache_key_for(path, src, st[1] if st is not None else None)
    if st is not None and key.is_file():
        try:
            kst = key.stat()
            if kst.st_size > 0 and kst.st_mtime >= st[0]:
                return key
        except OSError:
            pass
    cached_radar(path, src)
    return key


class LazyRadarFrameStore(collections.abc.Mapping):
    """Bounded-RAM LRU store backed by local-SSD radar `.npz` frame caches (`F4`).

    Eliminates unbounded in-memory `dict[(Path, str), dict]` growth across multi-year live + storm archives
    while remaining a drop-in picklable `Mapping[tuple[Path, str], dict[str, np.ndarray]]` for sample validation,
    split stratification, Stage 1 featurization, Stage 2 datasets, and Windows `spawn` DataLoader workers.
    """

    def __init__(
        self,
        keys: list[tuple[Path, str]] | set[tuple[Path, str]] | tuple[tuple[Path, str], ...],
        *,
        max_ram_frames: int | None = None,
        cache_map: dict[tuple[Path, str], Path] | None = None,
    ):
        norm_keys = [(Path(p), str(s)) for p, s in keys]
        self._keys: tuple[tuple[Path, str], ...] = tuple(dict.fromkeys(norm_keys))
        self._key_set: set[tuple[Path, str]] = set(self._keys)
        cap = cfg.RADAR_RAM_CACHE_FRAMES if max_ram_frames is None else int(max_ram_frames)
        self.max_ram_frames: int = max(0, cap)
        self._cache_map: dict[tuple[Path, str], Path] = dict(cache_map) if cache_map is not None else {}
        self._lru: collections.OrderedDict[tuple[Path, str], dict[str, np.ndarray]] = collections.OrderedDict()
        self._lock = threading.Lock()
        self.hits: int = 0
        self.misses: int = 0
        self.peak_resident_frames: int = 0

    def warm_ssd(self, workers: int = 8) -> dict[tuple[Path, str], Path]:
        if not self._keys:
            return self._cache_map
        n_w = max(1, int(workers))
        if n_w == 1 or len(self._keys) <= 2:
            ckeys = [ensure_radar_cached(p, src) for p, src in self._keys]
        else:
            with ThreadPoolExecutor(n_w) as ex:
                ckeys = list(ex.map(lambda ps: ensure_radar_cached(ps[0], ps[1]), self._keys))
        self._cache_map = dict(zip(self._keys, ckeys))
        return self._cache_map

    def active_cache_filenames(self) -> set[str]:
        return {ck.name for ck in self._cache_map.values()}

    @property
    def resident_frames(self) -> int:
        with self._lock:
            return len(self._lru)

    def clear_ram(self) -> None:
        with self._lock:
            self._lru.clear()

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self):
        return iter(self._keys)

    def __contains__(self, item: object) -> bool:
        if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], Path)):
            return False
        norm = (item[0], str(item[1]))
        return norm in self._key_set or norm in self._cache_map

    def __getitem__(self, item: tuple[Path, str]) -> dict[str, np.ndarray]:
        if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], Path)):
            raise KeyError(item)
        norm = (item[0], str(item[1]))
        path, src = norm
        if self.max_ram_frames > 0:
            with self._lock:
                cached_obj = self._lru.get(norm)
                if cached_obj is not None:
                    self._lru.move_to_end(norm)
                    self.hits += 1
                    return cached_obj

        frame_dict: dict[str, np.ndarray] | None = None
        ck = self._cache_map.get(norm)
        if ck is not None and ck.is_file():
            try:
                if ck.stat().st_size > 0:
                    with np.load(ck, allow_pickle=False) as z:
                        frame_dict = {k: z[k] for k in z.files}
                    frame_dict["_cache_key"] = np.str_(str(ck))
            except Exception:
                frame_dict = None
        if frame_dict is None:
            st = _source_stat(path)
            if norm not in self._key_set and norm not in self._cache_map and st is None:
                raise KeyError(item)
            frame_dict = cached_radar(path, src)
            new_ck, _ = radar_cache_key_for(path, src, st[1] if st is not None else None)
            with self._lock:
                self._cache_map[norm] = new_ck
                self._key_set.add(norm)

        with self._lock:
            self.misses += 1
            if self.max_ram_frames > 0:
                self._lru[norm] = frame_dict
                self._lru.move_to_end(norm)
                while len(self._lru) > self.max_ram_frames:
                    self._lru.popitem(last=False)
                if len(self._lru) > self.peak_resident_frames:
                    self.peak_resident_frames = len(self._lru)
        return frame_dict

    def __getstate__(self) -> dict:
        worker_cap = min(self.max_ram_frames, max(64, self.max_ram_frames // 4)) if self.max_ram_frames > 0 else 0
        return {
            "_keys": self._keys,
            "max_ram_frames": worker_cap,
            "_cache_map": self._cache_map,
        }

    def __setstate__(self, state: dict) -> None:
        self._keys = tuple(state.get("_keys", ()))
        self._key_set = set(self._keys)
        self.max_ram_frames = int(state.get("max_ram_frames", 0))
        self._cache_map = dict(state.get("_cache_map", {}))
        self._lru = collections.OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.peak_resident_frames = 0


_SIZE_SUFFIX_RE = re.compile(r"_s\d+$")


def prune_stale_frame_cache(
    frame_cache: Path | None = None,
    min_tmp_age_s: float = 3600.0,
    *,
    max_age_days: float | None = None,
    max_cache_gib: float | None = None,
    protected_files: set[str] | None = None,
    now_ts: float | None = None,
) -> dict:
    """Remove superseded prefixes, aged .tmp files, old-size siblings, and optional aged/over-budget unreferenced entries."""
    fc = frame_cache or _active_frame_cache()
    ref_ts = float(now_ts) if now_ts is not None else time.time()
    prot = set(protected_files) if protected_files else set()
    removed = 0
    reclaimed_bytes = 0
    aged_removed = 0
    budget_removed = 0
    siblings_removed = 0
    by_subdir: dict[str, int] = {"goes": 0, "radar": 0}
    survivors: list[tuple[str, Path, float, int]] = []  # (sub, path, mtime, size)

    def _remove_entry(sub: str, p: Path, sz: int) -> bool:
        nonlocal removed, reclaimed_bytes
        try:
            p.unlink(missing_ok=True)
            removed += 1
            reclaimed_bytes += sz
            by_subdir[sub] = by_subdir.get(sub, 0) + 1
            return True
        except OSError:
            return False

    for sub, active_prefix, ext in (("goes", GOES_CACHE_PREFIX, ".npy"), ("radar", RADAR_CACHE_PREFIX, ".npz")):
        d = fc / sub
        if not d.is_dir():
            continue
        by_base: dict[str, list[tuple[Path, float, int]]] = {}
        for p in d.iterdir():
            if not p.is_file():
                continue
            name = p.name
            try:
                pst = p.stat()
                mtime, sz = float(pst.st_mtime), int(pst.st_size)
            except OSError:
                continue
            if ".tmp" in name:
                if (ref_ts - mtime) >= min_tmp_age_s:
                    _remove_entry(sub, p, sz)
                continue
            if not name.startswith(active_prefix):
                _remove_entry(sub, p, sz)
                continue
            stem_no_ext = name[:-len(ext)] if name.endswith(ext) else name
            base_id = _SIZE_SUFFIX_RE.sub("", stem_no_ext)
            by_base.setdefault(base_id, []).append((p, mtime, sz))

        # Deduplicate superseded _s<size> / legacy unsized siblings for the same source frame
        for _base_id, group in by_base.items():
            if len(group) == 1:
                p, mtime, sz = group[0]
                survivors.append((sub, p, mtime, sz))
                continue
            group_sorted = sorted(group, key=lambda x: (x[0].name in prot, x[1]), reverse=True)
            keeper = group_sorted[0]
            survivors.append((sub, keeper[0], keeper[1], keeper[2]))
            for extra_p, extra_mt, extra_sz in group_sorted[1:]:
                if extra_p.name in prot:
                    survivors.append((sub, extra_p, extra_mt, extra_sz))
                elif _remove_entry(sub, extra_p, extra_sz):
                    siblings_removed += 1

    # Optional age-based pruning of unreferenced cache entries
    if max_age_days is not None and float(max_age_days) > 0:
        max_age_s = float(max_age_days) * 86400.0
        still_alive: list[tuple[str, Path, float, int]] = []
        for sub, p, mtime, sz in survivors:
            if p.name not in prot and (ref_ts - mtime) > max_age_s:
                if _remove_entry(sub, p, sz):
                    aged_removed += 1
                else:
                    still_alive.append((sub, p, mtime, sz))
            else:
                still_alive.append((sub, p, mtime, sz))
        survivors = still_alive

    # Optional total disk-budget eviction (oldest unreferenced files first)
    total_bytes = sum(x[3] for x in survivors)
    if max_cache_gib is not None and float(max_cache_gib) > 0:
        budget_bytes = int(float(max_cache_gib) * (1024 ** 3))
        if total_bytes > budget_bytes:
            evict_order = sorted(survivors, key=lambda x: x[2])  # oldest mtime first
            kept_after_budget: list[tuple[str, Path, float, int]] = []
            for sub, p, mtime, sz in evict_order:
                if total_bytes > budget_bytes and p.name not in prot:
                    if _remove_entry(sub, p, sz):
                        total_bytes -= sz
                        budget_removed += 1
                    else:
                        kept_after_budget.append((sub, p, mtime, sz))
                else:
                    kept_after_budget.append((sub, p, mtime, sz))
            survivors = kept_after_budget

    return {
        "files_removed": removed,
        "reclaimed_mib": round(reclaimed_bytes / (1024.0 * 1024.0), 2),
        "remaining_mib": round(total_bytes / (1024.0 * 1024.0), 2),
        "superseded_siblings_removed": siblings_removed,
        "aged_removed": aged_removed,
        "budget_removed": budget_removed,
        "by_subdir": by_subdir,
    }


_SITE_IDX_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def site_box_indices_km(half_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Native radar grid indices within `half_km` of `(SITE_LAT, SITE_LON)` (always >=1 cell on coarse grids)."""
    ckey = (
        round(float(half_km), 3),
        NLAT,
        NLON,
        round(float(LAT0), 5),
        round(float(LON0), 5),
        round(float(STEP), 5),
        round(float(SITE_LAT), 5),
        round(float(SITE_LON), 5),
    )
    if ckey not in _SITE_IDX_CACHE:
        dlat = float(half_km) / 111.0
        dlon = float(half_km) / (111.0 * max(0.1, math.cos(math.radians(SITE_LAT))))
        lats = LAT0 - STEP * np.arange(NLAT)
        lons = LON0 + STEP * np.arange(NLON)
        li = np.where(np.abs(lats - SITE_LAT) <= dlat)[0]
        lj = np.where(np.abs(lons - SITE_LON) <= dlon)[0]
        if li.size == 0 and lats.size > 0:
            li = np.array([int(np.argmin(np.abs(lats - SITE_LAT)))], dtype=np.intp)
        if lj.size == 0 and lons.size > 0:
            lj = np.array([int(np.argmin(np.abs(lons - SITE_LON)))], dtype=np.intp)
        _SITE_IDX_CACHE[ckey] = (li, lj)
    return _SITE_IDX_CACHE[ckey]


def site_box_indices():
    return site_box_indices_km(BOX_KM)


def resized_box_slices_km(half_km: float) -> tuple[slice, slice]:
    li, lj = site_box_indices_km(half_km)
    r0 = max(0, min(OUT_H - 1, int(math.floor(li.min() * OUT_H / max(1, NLAT)))))
    r1 = max(r0 + 1, min(OUT_H, int(math.ceil((li.max() + 1) * OUT_H / max(1, NLAT)))))
    c0 = max(0, min(OUT_W - 1, int(math.floor(lj.min() * OUT_W / max(1, NLON)))))
    c1 = max(c0 + 1, min(OUT_W, int(math.ceil((lj.max() + 1) * OUT_W / max(1, NLON)))))
    return slice(r0, r1), slice(c0, c1)


def resized_site_box_slices() -> tuple[slice, slice]:
    return resized_box_slices_km(BOX_KM)


def extra_site_box_slices() -> dict[str, tuple[slice, slice]]:
    return {tag: resized_box_slices_km(hkm) for tag, hkm in MULTISCALE_BOX_KM}


def _radar_box_max_dbz(r: dict | None, tag: str | None = None) -> float:
    """Resolve clipped >=0 dBZ site-box max (50 km default, or '5km'/'25km' multi-scale) from cached or synthetic radar dict."""
    if not is_site_radar_valid(r) or r is None:
        return np.nan
    if tag is None:
        if "site_refl_max" in r and math.isfinite(float(r["site_refl_max"])):
            return max(0.0, min(REFL_MAX_CLIP, float(r["site_refl_max"])))
        rs, cs = resized_site_box_slices()
    else:
        vk = f"site_{tag}_refl_valid"
        mk = f"site_{tag}_refl_max"
        if vk in r and (not math.isfinite(float(r[vk])) or float(r[vk]) < MIN_SITE_REFL_VALID):
            return np.nan
        if mk in r and math.isfinite(float(r[mk])):
            return max(0.0, min(REFL_MAX_CLIP, float(r[mk])))
        hkm = dict(MULTISCALE_BOX_KM).get(tag, BOX_KM)
        rs, cs = resized_box_slices_km(hkm)
    if "refl" in r:
        arr = np.asarray(r["refl"], dtype=np.float32)
        if arr.shape == (OUT_H, OUT_W):
            sub = arr[rs, cs]
            if np.isfinite(sub).any():
                return max(0.0, min(REFL_MAX_CLIP, float(np.nanmax(sub))))
    if tag is not None and "site_refl_max" in r and math.isfinite(float(r["site_refl_max"])):
        return max(0.0, min(REFL_MAX_CLIP, float(r["site_refl_max"])))
    return np.nan


def radar_km_per_pixel() -> tuple[float, float]:
    return adv.grid_km_per_pixel(OUT_H, OUT_W, cfg.LAT_MIN, cfg.LAT_MAX, cfg.LON_MIN, cfg.LON_MAX, SITE_LAT)



# ---------------------------------------------------------------- sample index & stratified split
def build_samples(groups: list[Group], smoke: bool):
    samples = []
    counts = {}
    for g in groups:
        n_seq = 0
        for t in sorted(g.goes):
            if not all((t + dt.timedelta(minutes=o)) in g.goes for o in HIST_OFFSETS):
                continue
            tgts = {lead: g.radar.get(t + dt.timedelta(minutes=lead)) for lead in (*RADAR_HIST_OFFSETS, *RADAR_FWD_OFFSETS)}
            if tgts[30] is None and tgts[60] is None:
                continue
            n_seq += 1
            samples.append({"group": g.name, "kind": g.kind, "t": t, "radar_src": g.radar_src,
                            "goes": {o: g.goes[t + dt.timedelta(minutes=o)] for o in HIST_OFFSETS},
                            "radar": tgts})
        counts[g.name] = {"kind": g.kind, "radar_source": g.radar_src, "goes_frames": len(g.goes), "radar_frames": len(g.radar),
                          "paired_samples": n_seq}
        log(f"{g.name}: goes={len(g.goes)} radar={len(g.radar)} ({g.radar_src}) paired_samples={n_seq}")
    return samples, counts


def _group_storm_stats(by_group: dict[str, list], radar_arr: dict | None) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for gname, lst in by_group.items():
        max_dbz = 0.0
        wet_n = 0
        if radar_arr is not None:
            for s in lst:
                sample_max = 0.0
                for lead in (0, 30, 60):
                    p = s["radar"].get(lead)
                    r = radar_arr.get((p, s["radar_src"])) if p is not None else None
                    if r is not None and "site_refl_max" in r:
                        v = float(r["site_refl_max"])
                        if math.isfinite(v):
                            sample_max = max(sample_max, v)
                max_dbz = max(max_dbz, sample_max)
                if sample_max >= WET_DBZ_THRESHOLD:
                    wet_n += 1
        else:
            # fallback before radar frames are loaded: treat historical storm catalog events as stormy
            if lst[0].get("kind") == "historical":
                max_dbz = 35.0
                wet_n = len(lst)
        stats[gname] = {
            "kind": lst[0].get("kind", "live"),
            "t_min": min(s["t"] for s in lst),
            "n": len(lst),
            "max_site_dbz": round(max_dbz, 2),
            "wet_samples": wet_n,
            "is_stormy": wet_n > 0 or max_dbz >= WET_DBZ_THRESHOLD,
        }
    return stats


def _active_group_storm_stats(by_group: dict[str, list], radar_arr: dict | None) -> dict[str, dict]:
    tw_mod = sys.modules.get("train_weather")
    fn = getattr(tw_mod, "_group_storm_stats", _group_storm_stats) if tw_mod is not None else _group_storm_stats
    return fn(by_group, radar_arr)


def _pick_quantile_groups(ordered_pool: list[str], k: int) -> list[str]:
    """Deterministically select `k` interior quantile representatives across an ordered group list."""
    n = len(ordered_pool)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(ordered_pool)
    if k == 1:
        return [ordered_pool[n // 2]]
    out: list[str] = []
    for i in range(k):
        idx = min(n - 1, max(0, int(round((i + 0.5) * n / k - 0.5))))
        cand = ordered_pool[idx]
        if cand not in out:
            out.append(cand)
    if len(out) < k:
        for cand in ordered_pool:
            if cand not in out:
                out.append(cand)
                if len(out) == k:
                    break
    return out


def resolve_confirmation_groups(
    samples: list[dict],
    radar_arr: dict | None = None,
    ckpt_dir: Path | None = None,
    *,
    persist_confirmation: bool = False,
    exclude_groups: set[str] | None = None,
) -> set[str]:
    """Resolve rarely-scored quarterly confirmation holdout groups (`R6`), kept strictly disjoint from train/val/benchmark."""
    by_group: dict[str, list] = {}
    for s in samples:
        by_group.setdefault(s["group"], []).append(s)
    if len(by_group) < 6:
        env_c = [x.strip() for x in (cfg.env("WEATHER_ML_CONFIRMATION_GROUPS", "") or "").split(",") if x.strip()]
        return {n for n in env_c if n in by_group and len(by_group) - len(env_c) >= 3}

    gstats = _active_group_storm_stats(by_group, radar_arr)
    names = sorted(by_group, key=lambda n: (gstats[n]["t_min"], n))
    excl = set(exclude_groups or ())
    env_conf = [x.strip() for x in (cfg.env("WEATHER_ML_CONFIRMATION_GROUPS", "") or "").split(",") if x.strip()]
    conf_file = (ckpt_dir / "confirmation_groups.json") if ckpt_dir is not None else None

    if env_conf:
        return {n for n in env_conf if n in by_group and n not in excl}
    if conf_file is not None and conf_file.is_file():
        try:
            saved = json.loads(conf_file.read_text(encoding="utf-8"))
            cand = [n for n in (saved.get("groups") or []) if n in by_group and n not in excl]
            if cand and len(cand) < len(names) - 3:
                return set(cand)
        except Exception as exc:
            log(f"WARNING: failed to read {conf_file}: {exc!r}")

    # Auto-create confirmation holdout once the catalog reaches >=24 total groups & >=12 stormy historical events
    avail = [n for n in names if n not in excl]
    stormy_hist = sorted(
        [n for n in avail if gstats[n]["kind"] == "historical" and gstats[n]["is_stormy"]],
        key=lambda n: (gstats[n]["wet_samples"], gstats[n]["max_site_dbz"], n),
    )
    live_avail = [n for n in avail if gstats[n]["kind"] == "live"]
    if len(avail) >= 24 and len(stormy_hist) >= 12:
        picked = set(_pick_quantile_groups(stormy_hist, 3))
        interior_live = live_avail[1:-1] if len(live_avail) >= 4 else live_avail
        picked.update(_pick_quantile_groups(interior_live, min(2, len(interior_live))))
        if persist_confirmation and conf_file is not None and picked:
            atomic_write_json(
                conf_file,
                {
                    "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "purpose": "quarterly_confirmation_holdout_never_used_for_daily_promotion",
                    "groups": sorted(picked),
                    "group_stats": {n: gstats[n] for n in sorted(picked)},
                },
                default=str,
            )
        return picked
    return set()


BENCHMARK_GROWTH_MAX_PER_RUN = 2
BENCHMARK_GROWTH_MAX_GROUPS = 12
BENCHMARK_GROWTH_MIN_REMAINING = 4


def _collect_train_val_groups(obj: dict | None) -> set[str]:
    """Train/val group names recorded on a pointer or summary, including nested `split` blocks."""
    groups: set[str] = set()
    if not isinstance(obj, dict):
        return groups
    blobs = [obj]
    split = obj.get("split")
    if isinstance(split, dict):
        blobs.append(split)
    for blob in blobs:
        for prefix in ("", "stage1_", "stage2_", "stage2_online_"):
            for kind in ("train_groups", "val_groups"):
                groups.update(str(v) for v in (blob.get(f"{prefix}{kind}") or []) if v)
    return groups


def incumbent_checkpoints_present(ckpt_dir: Path | None) -> bool:
    """True when an active Stage 1 + Stage 2 incumbent can be resolved, or legacy weight files exist."""
    if ckpt_dir is None:
        return False
    try:
        info = resolve_active_checkpoints(ckpt_dir)
        s1 = info.get("stage1_dir")
        s2 = info.get("stage2_best")
        if s1 is not None and Path(s1).is_dir() and s2 is not None and Path(s2).is_file():
            return True
    except Exception:
        pass
    return (ckpt_dir / "current.json").is_file() or (
        (ckpt_dir / "stage1_lgbm").is_dir() and (ckpt_dir / "stage2_unet" / "best.pt").is_file()
    )


def active_training_groups(ckpt_dir: Path | None) -> set[str] | None:
    """Union of train/val groups of every active checkpoint (Stage 1, Stage 2 offline, and Stage 2 online).

    Recovers groups from current.json (including legacy top-level `train_groups` / `val_groups`),
    per-stage pointer keys, and matching active/latest/run summaries.     Returns None when split provenance is unknown (legacy incumbent, or no recoverable groups),
    in which case no group can be proven disjoint and the benchmark must not grow automatically.
    """
    if ckpt_dir is None:
        return None
    groups: set[str] = set()
    ptr_obj: dict | None = None
    ptr_file = ckpt_dir / "current.json"
    if ptr_file.is_file():
        try:
            loaded = json.loads(ptr_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ptr_obj = loaded
                groups |= _collect_train_val_groups(ptr_obj)
        except Exception:
            ptr_obj = None
    try:
        info = resolve_active_checkpoints(ckpt_dir)
    except Exception:
        info = {}
    groups |= _collect_train_val_groups(info if isinstance(info, dict) else None)
    run_ids = {
        str(x)
        for x in (
            (ptr_obj or {}).get("run_id"),
            (ptr_obj or {}).get("stage1_run_id"),
            (ptr_obj or {}).get("stage2_run_id"),
            (ptr_obj or {}).get("stage2_online_run_id"),
            info.get("run_id") if isinstance(info, dict) else None,
            info.get("stage1_run_id") if isinstance(info, dict) else None,
            info.get("stage2_run_id") if isinstance(info, dict) else None,
            info.get("stage2_online_run_id") if isinstance(info, dict) else None,
        )
        if x
    }
    summary_paths: list[Path] = [ckpt_dir / "active_summary.json", ckpt_dir / "latest_summary.json"]
    summ_path = info.get("summary_path") if isinstance(info, dict) else None
    if isinstance(summ_path, Path):
        summary_paths.append(summ_path)
    for rid in sorted(run_ids):
        summary_paths.append(ckpt_dir / "runs" / rid / "summary.json")
    seen: set[str] = set()
    for sp in summary_paths:
        key = str(sp)
        if key in seen or not sp.is_file():
            continue
        seen.add(key)
        try:
            sobj = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(sobj, dict):
            continue
        sid = str(sobj.get("run_id") or "")
        if run_ids and sid and sid not in run_ids:
            continue
        groups |= _collect_train_val_groups(sobj)
    if groups:
        return groups
    return None


def select_benchmark_growth(
    bench_names: set[str],
    names: list[str],
    gstats: dict[str, dict],
    protected: set[str] | None,
    *,
    max_new: int = BENCHMARK_GROWTH_MAX_PER_RUN,
    max_total: int = BENCHMARK_GROWTH_MAX_GROUPS,
    min_remaining: int = BENCHMARK_GROWTH_MIN_REMAINING,
) -> list[str]:
    """Pick new groups to append to a frozen benchmark without moving any checkpoint in-sample.

    A group is eligible only if it is absent from `protected` (every active checkpoint's train/val groups),
    is not the newest (possibly partial) live day, and leaves `min_remaining` groups for train/val.
    """
    if protected is None:
        return []
    live = [n for n in names if gstats[n]["kind"] == "live"]
    newest_live = max(live, key=lambda n: (gstats[n]["t_min"], n)) if live else None
    eligible = [
        n for n in names
        if n not in bench_names and n not in protected and n != newest_live
    ]
    eligible.sort(key=lambda n: (not gstats[n]["is_stormy"], -gstats[n]["wet_samples"], n))
    budget = min(
        int(max_new),
        int(max_total) - len(bench_names),
        len(names) - len(bench_names) - int(min_remaining),
    )
    return sorted(eligible[: max(0, budget)])


def prune_benchmark_in_sample(bench_names: set[str], protected: set[str] | None) -> list[str]:
    """Benchmark groups an active checkpoint trained/early-stopped on.

    Leaked groups are always removed when provenance is known, even if that empties the benchmark.
    Growth can then add clean groups. Unknown provenance (`protected is None`) prunes nothing.
    """
    if protected is None:
        return []
    return sorted(n for n in bench_names if n in protected)


def clean_benchmark_groups(bench_names: set[str] | list[str], protected: set[str] | None) -> list[str]:
    """Benchmark groups that are eligible for bootstrap / gate evaluation."""
    names = [str(n) for n in bench_names]
    if protected is None:
        return sorted(names)
    return sorted(n for n in names if n not in protected)


def benchmark_bootstrap_warning(
    bench_names: set[str] | list[str],
    protected: set[str] | None,
    *,
    min_groups: int = 4,
) -> str | None:
    """Warn when the clean benchmark is too small for the paired block bootstrap."""
    clean = clean_benchmark_groups(bench_names, protected)
    if len(clean) >= int(min_groups):
        return None
    leaked = []
    if protected is not None:
        leaked = sorted(str(n) for n in bench_names if str(n) in protected)
    leak_note = f"; excluded leaked group(s) {leaked}" if leaked else ""
    return (
        f"clean_benchmark_below_bootstrap_min: {len(clean)} clean group(s) < {int(min_groups)}"
        f"{leak_note}; paired bootstrap disabled; Stage 1 baseline and primary BSS gates still apply"
    )


def select_fresh_benchmark(names: list[str], gstats: dict[str, dict]) -> set[str]:
    """Stratified fresh benchmark selection from `names` (3-5 storm events + up to 3 interior live days)."""
    bench_names: set[str] = set()
    if not names:
        return bench_names
    hist_names = [n for n in names if gstats[n]["kind"] == "historical"]
    live_names = [n for n in names if gstats[n]["kind"] == "live"]
    stormy_hist = sorted(
        [n for n in hist_names if gstats[n]["is_stormy"]],
        key=lambda n: (gstats[n]["wet_samples"], gstats[n]["max_site_dbz"], n),
    )
    if len(stormy_hist) >= 15:
        n_bh = 5
    elif len(stormy_hist) >= 8:
        n_bh = 3
    elif len(stormy_hist) >= 3:
        n_bh = 1
    else:
        n_bh = 0
    if n_bh > 0:
        bench_names.update(_pick_quantile_groups(stormy_hist, n_bh))
    elif len(hist_names) >= 3:
        bench_names.add(hist_names[len(hist_names) // 2])

    if len(live_names) >= 10:
        interior_live = live_names[1:-1]
        bench_names.update(_pick_quantile_groups(interior_live, 3))
    elif len(live_names) >= 6:
        interior_live = live_names[1:-1]
        bench_names.update(_pick_quantile_groups(interior_live, 2))
    elif len(live_names) >= 3:
        # pick an early full UTC day (avoid index -1 partial current day and index 0 partial first day)
        bench_names.add(live_names[1])
    if not bench_names:
        stormy_all = sorted(
            [n for n in names if gstats[n]["is_stormy"]],
            key=lambda n: (gstats[n]["wet_samples"], gstats[n]["max_site_dbz"], n),
        )
        if len(stormy_all) >= 3:
            bench_names.add(stormy_all[len(stormy_all) // 2])
        elif len(names) >= 2:
            bench_names.add(names[-2])
    return bench_names


def split_samples(
    samples: list[dict],
    radar_arr: dict | None = None,
    ckpt_dir: Path | None = None,
    persist_benchmark: bool = False,
    reseed_benchmark: bool = False,
):
    """Stratified split: train, val (early stopping / epoch choice), and frozen multi-storm+live benchmark (`R6`)."""
    by_group: dict[str, list] = {}
    for s in samples:
        by_group.setdefault(s["group"], []).append(s)
    gstats = _active_group_storm_stats(by_group, radar_arr)
    all_names = sorted(by_group, key=lambda n: (gstats[n]["t_min"], n))

    if len(all_names) < 2:
        ordered = sorted(samples, key=lambda s: s["t"])
        n = len(ordered)
        if n >= 24:
            k1 = int(round(0.7 * n))
            k2 = int(round(0.85 * n))
            train = ordered[:k1]
            val = ordered[min(n, k1 + 6):k2]
            bench = ordered[min(n, k2 + 6):]
            note = f"single group ({all_names}); chronological 70/15/15 split with 1-hour gaps"
            return train, val, bench, note, "chronological_70_15_15"
        k = int(round(0.8 * n))
        note = f"fewer than 2 events/days have paired frames ({all_names}); falling back to chronological 80/20 split with a 1-hour gap"
        return ordered[:k], ordered[min(n, k + 6):], [], note, "chronological_80_20"

    # 0. Reserve explicit/existing confirmation groups first so they never leak into train, val, or benchmark
    env_bench = [x.strip() for x in (cfg.env("WEATHER_ML_BENCHMARK_GROUPS", "") or "").split(",") if x.strip()]
    bench_file = (ckpt_dir / "benchmark_groups.json") if ckpt_dir is not None else None
    preexisting_bench: set[str] = set()
    if env_bench:
        preexisting_bench = {n for n in env_bench if n in by_group}
    elif bench_file is not None and bench_file.is_file() and not reseed_benchmark:
        try:
            preexisting_bench = {
                n for n in (json.loads(bench_file.read_text(encoding="utf-8")).get("groups") or []) if n in by_group
            }
        except Exception:
            preexisting_bench = set()

    confirm_names = resolve_confirmation_groups(
        samples,
        radar_arr=radar_arr,
        ckpt_dir=ckpt_dir,
        persist_confirmation=persist_benchmark,
        exclude_groups=preexisting_bench,
    )
    names = [n for n in all_names if n not in confirm_names]

    # 1. Fixed benchmark selection (scales to 3-5 stratified storm events + up to 3 live days as catalog grows)
    bench_names: set[str] = set()
    total_stormy = sum(1 for n in names if gstats[n]["is_stormy"])
    previous_saved_groups: list[str] | None = None
    protected = active_training_groups(ckpt_dir) if ckpt_dir is not None else None
    has_incumbent = incumbent_checkpoints_present(ckpt_dir) if ckpt_dir is not None else False
    reseed_pool: list[str] | None = None
    reseed_fallback: set[str] = set()
    reseed_handled = False
    persisted_benchmark_loaded = False

    if env_bench:
        bench_names = {n for n in env_bench if n in by_group and n not in confirm_names}
    elif bench_file is not None and bench_file.is_file():
        try:
            saved = json.loads(bench_file.read_text(encoding="utf-8"))
            saved_groups = list(saved.get("groups") or [])
            if reseed_benchmark:
                previous_saved_groups = saved_groups
                log(f"re-seeding benchmark_groups.json (--reseed-benchmark); previous={saved_groups}")
                if has_incumbent and protected is None:
                    # Unknown incumbent train/val groups: refuse to reseed rather than leak in-sample events.
                    bench_names = {n for n in saved_groups if n in by_group and n not in confirm_names}
                    persisted_benchmark_loaded = True
                    reseed_handled = True
                    previous_saved_groups = None
                    log(
                        "WARNING: --reseed-benchmark refused because the active incumbent's train/val groups "
                        f"are unknown; keeping existing benchmark_groups.json {sorted(bench_names)}"
                    )
                else:
                    # Never re-select groups any active checkpoint trained or early-stopped on.
                    prot = protected or set()
                    reseed_pool = [n for n in names if n not in prot]
                    saved_present = {n for n in saved_groups if n in by_group and n not in confirm_names}
                    leaked_saved = sorted(saved_present & prot)
                    reseed_fallback = saved_present - prot
                    if leaked_saved:
                        log(
                            f"WARNING: --reseed-benchmark previous benchmark contains leaked group(s) {leaked_saved}; "
                            "they will be dropped if the disjoint reseed cannot run"
                        )
                    reseed_handled = True
            else:
                missing_saved = [n for n in saved_groups if n not in by_group]
                if missing_saved:
                    log(f"WARNING: benchmark_groups.json references missing group(s): {missing_saved}")
                cand = [n for n in saved_groups if n in by_group and n not in confirm_names]
                if cand and len(cand) < len(names) - 1:
                    bench_names = set(cand)
                    persisted_benchmark_loaded = True
                    has_storm = any(gstats[n]["is_stormy"] for n in cand)
                    if not has_storm and total_stormy >= 3:
                        log("NOTE: persisted benchmark_groups.json has 0 stormy groups while >=3 stormy groups exist; pass --reseed-benchmark to re-select.")
                    pruned = prune_benchmark_in_sample(bench_names, protected)
                    if pruned:
                        bench_names.difference_update(pruned)
                        log(f"benchmark prune: removing {pruned} (in an active checkpoint's train/val groups)")
                    added = select_benchmark_growth(bench_names, names, gstats, protected)
                    if added:
                        bench_names.update(added)
                        log(f"benchmark growth: adding {added} (disjoint from all active checkpoint train/val groups)")
                    if (added or pruned) and persist_benchmark and bench_file is not None:
                        saved["groups"] = sorted(bench_names)
                        saved["group_stats"] = {n: gstats[n] for n in sorted(bench_names)}
                        saved.setdefault("growth_log", []).append(
                            {
                                "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                "added": sorted(added),
                                "pruned": sorted(pruned),
                            }
                        )
                        atomic_write_json(bench_file, saved, default=str)
        except Exception as exc:
            log(f"WARNING: failed to read {bench_file}: {exc!r}")

    if reseed_pool is not None:
        fresh = select_fresh_benchmark(reseed_pool, gstats) if reseed_pool else set()
        if fresh and len(names) - len(fresh) >= BENCHMARK_GROWTH_MIN_REMAINING:
            bench_names = fresh
        else:
            bench_names = set(reseed_fallback)
            dropped = sorted(set(previous_saved_groups or []) - bench_names)
            log(
                f"WARNING: --reseed-benchmark found too few groups disjoint from active checkpoints' train/val "
                f"groups ({len(reseed_pool)} available); keeping previous clean benchmark {sorted(bench_names)}"
                + (f" after dropping leaked/unavailable group(s) {dropped}" if dropped else "")
            )
            if persist_benchmark and bench_file is not None and dropped:
                payload_fb: dict = {
                    "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "groups": sorted(bench_names),
                    "group_stats": {n: gstats[n] for n in sorted(bench_names)},
                    "previous_groups": list(previous_saved_groups or []),
                    "reseed_fallback_dropped_leaked_groups": dropped,
                }
                atomic_write_json(bench_file, payload_fb, default=str)
            elif not dropped:
                previous_saved_groups = None  # nothing changes on disk
        if fresh and bench_names == fresh and persist_benchmark and bench_file is not None:
            payload_r: dict = {
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "groups": sorted(bench_names),
                "group_stats": {n: gstats[n] for n in sorted(bench_names)},
                "previous_groups": list(previous_saved_groups or []),
                "reseeded_disjoint_from_active_checkpoints": True,
            }
            atomic_write_json(bench_file, payload_r, default=str)

    if not bench_names and not reseed_handled and not persisted_benchmark_loaded and len(names) >= 4:
        bench_names = select_fresh_benchmark(names, gstats)
        if persist_benchmark and bench_file is not None and bench_names:
            payload: dict = {
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "groups": sorted(bench_names),
                "group_stats": {n: gstats[n] for n in sorted(bench_names)},
            }
            if previous_saved_groups is not None:
                payload["previous_groups"] = previous_saved_groups
            atomic_write_json(bench_file, payload, default=str)

    boot_warn = benchmark_bootstrap_warning(bench_names, protected, min_groups=4)
    if boot_warn:
        log(f"WARNING: {boot_warn}")

    # 2. Stratified validation selection from remaining groups (keeps both storms and live days in train AND val)
    rem = [n for n in names if n not in bench_names]
    rem_hist = [n for n in rem if gstats[n]["kind"] == "historical"]
    rem_live = [n for n in rem if gstats[n]["kind"] == "live"]
    val_names: set[str] = set()

    if len(rem_hist) >= 2:
        n_vh = max(1, min(len(rem_hist) - 1, round(0.15 * len(rem_hist))))
        stormy_rh = sorted(
            [n for n in rem_hist if gstats[n]["is_stormy"]],
            key=lambda n: (gstats[n]["wet_samples"], gstats[n]["max_site_dbz"], n),
        )
        pool = stormy_rh if stormy_rh else rem_hist
        # pick from upper-middle intensity so val always tests storm skill without starving train
        start_idx = max(0, (2 * len(pool)) // 3 - (n_vh - 1))
        for n in pool[start_idx:start_idx + n_vh]:
            val_names.add(n)
        for n in reversed(rem_hist):
            if len(val_names) >= n_vh:
                break
            val_names.add(n)

    if len(rem_live) >= 2:
        # guarantee at least half of remaining live days stay in train so local_station & quiet background are learned
        n_vl = max(1, min(len(rem_live) // 2, round(0.2 * len(rem_live))))
        for n in rem_live[-n_vl:]:
            val_names.add(n)

    if not val_names and len(rem) >= 2:
        val_names.add(rem[-1])

    excluded_train = val_names | bench_names | confirm_names
    train = [s for s in samples if s["group"] not in excluded_train]
    val = [s for s in samples if s["group"] in val_names]
    bench = [s for s in samples if s["group"] in bench_names]
    if not train:
        train, val = val, []
    conf_suffix = f" confirmation={sorted(confirm_names)}" if confirm_names else ""
    note = f"stratified event/day split: val={sorted(val_names)} benchmark={sorted(bench_names)}{conf_suffix}"
    if boot_warn:
        note = f"{note} | {boot_warn}"
    return train, val, bench, note, "stratified_event_day"


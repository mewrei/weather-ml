#!/usr/bin/env python
r"""Daily weather-ML trainer (GPU host, e.g. an RTX 3080).

Discovers historical events (<data root>/historical/<event>) and accumulated live days
(<data root>/live/YYYY/MM/DD), aligns GOES-16/19 ABI 7-band frames with radar targets
(MRMS, or gridded NEXRAD Level II for events that predate the MRMS archive) on 10-minute slots,
then trains:
  Stage 1: LightGBM residual-over-persistence regressors (+ direct satellite/surface fallback
           and binary 20/35 dBZ exceedance classifiers) -> site-area max reflectivity at
           +30/+60 min (+ max precip rate when MRMS has it).
  Stage 2: compact mixed-precision (bf16) 2D U-Net -> +30/+60 min reflectivity
           and +30 min precip rate maps.

Artifacts are staged inside checkpoints/runs/<run_id>/ and promoted atomically via
checkpoints/current.json (plus legacy mirror slots) only when sanity checks and the
incumbent benchmark comparison pass. --smoke-test never touches production checkpoints.
"""
from __future__ import annotations

import argparse
import collections
import collections.abc
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import wm_config as cfg  # noqa: E402  (loads .env; must precede the constants below)
import advection as adv  # noqa: E402

ROOT = cfg.ROOT
CACHE = ROOT / "cache"
NEXRAD_CACHE = CACHE / "nexrad_mrms"
FRAME_CACHE = CACHE / "frames"
CKPT = ROOT / "checkpoints"
CURRENT_PTR = CKPT / "current.json"
ACTIVE_SUMMARY = CKPT / "active_summary.json"
BENCHMARK_FILE = CKPT / "benchmark_groups.json"
LOGS = cfg.LOGS

NLAT, NLON = cfg.NLAT, cfg.NLON
LAT0, LON0, STEP = cfg.LAT0, cfg.LON0, cfg.STEP
SITE_LAT, SITE_LON = cfg.SITE_LAT, cfg.SITE_LON
BOX_KM = cfg.BOX_KM
OUT_H, OUT_W = 232, 368          # GOES native is (231, 364); pad to multiples of 8
SLOT = dt.timedelta(minutes=10)
HIST_OFFSETS = (-30, -20, -10, 0)  # stacked input frames
LEADS = (0, 30, 60)
BANDS = ["CMI_C02", "CMI_C07", "CMI_C08", "CMI_C09", "CMI_C13", "CMI_C14", "CMI_C15"]

OUT_CH = ["refl_p30", "refl_p60", "prate_p30"]
REFL_SCALE = 70.0
REFL_MAX_CLIP = 85.0
PRATE_SCALE = 100.0
WET_DBZ_THRESHOLD = 20.0

STAGE1_TARGETS = ("y_refl_30", "y_refl_60", "y_prate_30", "y_prate_60")
STAGE1_PROB_SPECS = (
    ("prob_refl20_30", "y_refl_30", 20.0),
    ("prob_refl35_30", "y_refl_30", 35.0),
    ("prob_refl20_60", "y_refl_60", 20.0),
    ("prob_refl35_60", "y_refl_60", 35.0),
)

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
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    _os_replace_with_retry(tmp, path, retries=retries, delay_s=delay_s)


def atomic_write_json(path: Path, obj, **json_kw) -> None:
    kw = {"indent": 2}
    kw.update(json_kw)
    atomic_write_text(path, json.dumps(obj, **kw))


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    _os_replace_with_retry(tmp, dst)


def _best_effort_atomic_copy(src: Path, dst: Path, retries: int = 5, delay_s: float = 0.10) -> str | None:
    """Mirror a file atomically with brief retries so transient Windows file locks do not abort promotion."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{attempt}")
        try:
            shutil.copy2(src, tmp)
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
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    _os_replace_with_retry(tmp, path)


def atomic_lgb_save(booster, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    booster.save_model(str(tmp))
    _os_replace_with_retry(tmp, path)


def touch_train_lock(lock_path: Path | None = None) -> None:
    """Refresh train.lock mtime as a liveness heartbeat when held by an outer training wrapper."""
    lp = lock_path or (CACHE / "train.lock")
    try:
        if lp.is_file():
            os.utime(lp, None)
    except OSError:
        pass


def _resolve_ckpt_rel(ckpt_root: Path, rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ckpt_root / p)


def resolve_active_checkpoints(ckpt_root: Path | None = None) -> dict:
    """Resolve active Stage 1 directory and Stage 2 checkpoint via current.json (with legacy fallback)."""
    base = ckpt_root or CKPT
    ptr_file = base / "current.json"
    active_summ = base / "active_summary.json"
    latest_summ = base / "latest_summary.json"
    if ptr_file.is_file():
        try:
            ptr = json.loads(ptr_file.read_text(encoding="utf-8"))
            s1 = _resolve_ckpt_rel(base, ptr.get("stage1_dir"))
            s2 = _resolve_ckpt_rel(base, ptr.get("stage2_best"))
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
                return {
                    "source": "current.json",
                    "run_id": ptr.get("run_id"),
                    "previous_run_id": ptr.get("previous_run_id"),
                    "promoted_utc": ptr.get("promoted_utc"),
                    "stage1_dir": s1,
                    "stage2_best": s2,
                    "summary_path": summ_path,
                    "train_groups": tr_g,
                    "val_groups": va_g,
                    "benchmark_groups": bm_g,
                    "has_split_provenance": bool(tr_g or va_g or bm_g),
                }
        except Exception:
            pass
    s1_legacy = base / "stage1_lgbm"
    s2_legacy = base / "stage2_unet" / "best.pt"
    return {
        "source": "legacy",
        "run_id": None,
        "previous_run_id": None,
        "promoted_utc": None,
        "stage1_dir": s1_legacy,
        "stage2_best": s2_legacy,
        "summary_path": active_summ if active_summ.is_file() else latest_summ,
        "train_groups": [],
        "val_groups": [],
        "benchmark_groups": [],
        "has_split_provenance": False,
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
    if not m:
        return None
    y, doy, hh, mm = map(int, m.groups())
    t = dt.datetime(y, 1, 1) + dt.timedelta(days=doy - 1, hours=hh, minutes=mm)
    # scan starts ~1-3 min after the slot; round to nearest 10 min
    return slot_floor(t + dt.timedelta(minutes=5))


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
    f"{OUT_H}x{OUT_W}|{cfg.LAT_MIN:.4f},{cfg.LAT_MAX:.4f},{cfg.LON_MIN:.4f},{cfg.LON_MAX:.4f}".encode()
).hexdigest()[:8]
_RADAR_CFG_HASH = hashlib.sha1(
    f"{OUT_H}x{OUT_W}|{NLAT}x{NLON}|{LAT0:.5f},{LON0:.5f},{STEP:.5f}|{SITE_LAT:.4f},{SITE_LON:.4f},{BOX_KM:.3f}".encode()
).hexdigest()[:8]
GOES_CACHE_PREFIX = f"v2_{_GOES_CFG_HASH}_"
RADAR_CACHE_PREFIX = f"v5_{_RADAR_CFG_HASH}_"
MIN_SITE_REFL_VALID = 0.5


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


def goes_cache_key_for(path: Path, src_size: int | None = None) -> tuple[Path, str]:
    tag = cache_path_tag(path)
    stem = _safe_cache_component(path.stem)
    base_stem = f"{GOES_CACHE_PREFIX}{tag}_{stem}"
    if src_size is None:
        st = _source_stat(path)
        src_size = st[1] if st is not None else 0
    return FRAME_CACHE / "goes" / f"{base_stem}_s{int(src_size)}.npy", base_stem


def radar_cache_key_for(path: Path, src: str, src_size: int | None = None) -> tuple[Path, str]:
    tag = cache_path_tag(path)
    stem = _safe_cache_component(path.stem)
    base_stem = f"{RADAR_CACHE_PREFIX}{_safe_cache_component(src)}_{tag}_{stem}"
    if src_size is None:
        st = _source_stat(path)
        src_size = st[1] if st is not None else 0
    return FRAME_CACHE / "radar" / f"{base_stem}_s{int(src_size)}.npz", base_stem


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


def _build_goes_cache(path: Path, key: Path, base_stem: str) -> np.ndarray:
    with np.load(path) as z:
        bands = z["bands"].astype(np.float32)
    out = _resize(bands, (OUT_H, OUT_W)).astype(np.float16)
    key.parent.mkdir(parents=True, exist_ok=True)
    tmp = key.with_name(f".{key.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with open(tmp, "wb") as fh:
        np.save(fh, out)
    _os_replace_with_retry(tmp, key)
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
        st = _source_stat(path)
        if ck is not None and st is not None and ck.name.endswith(f"_s{st[1]}.npy") and ck.is_file():
            try:
                kst = ck.stat()
                if kst.st_size > 0 and kst.st_mtime >= st[0]:
                    arr = np.load(ck)
            except Exception:
                arr = None
        if arr is None:
            if path not in self._path_set and path not in self._cache_map and st is None:
                raise KeyError(path)
            arr = cached_goes(path)
            new_ck, _ = goes_cache_key_for(path)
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


def cached_radar(path: Path, src: str) -> dict[str, np.ndarray]:
    st = _source_stat(path)
    key, base_stem = radar_cache_key_for(path, src, st[1] if st is not None else None)
    if st is not None and key.is_file():
        try:
            kst = key.stat()
            if kst.st_size > 0 and kst.st_mtime >= st[0]:
                with np.load(key) as z:
                    return {k: z[k] for k in z.files}
        except Exception:
            try:
                key.unlink(missing_ok=True)
            except OSError:
                pass
    out: dict[str, np.ndarray] = {}
    with np.load(path) as z:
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

    valid = np.isfinite(refl).astype(np.float32)
    vf = _resize(valid, (OUT_H, OUT_W))[0]
    cov_vf = _resize(cov_mask.astype(np.float32), (OUT_H, OUT_W))[0]
    raw_resized = _resize(np.nan_to_num(refl, nan=0.0), (OUT_H, OUT_W))[0] / np.maximum(vf, 1e-6)
    filled = np.where(vf >= 0.5, raw_resized, np.where(cov_vf >= 0.5, 0.0, np.nan))
    out["refl"] = filled.astype(np.float16)
    out["refl_missing"] = np.uint8(1 if refl_missing else 0)
    out["grid_refl_valid"] = np.float32(cov_mask.mean()) if cov_mask.size else np.float32(0.0)
    if pr is not None:
        v = np.isfinite(pr).astype(np.float32)
        p_vf = _resize(v, (OUT_H, OUT_W))[0]
        p = _resize(np.nan_to_num(pr, nan=0.0), (OUT_H, OUT_W))[0] / np.maximum(p_vf, 1e-6)
        p[p_vf < 0.5] = np.nan
        out["prate"] = np.clip(p, 0, None).astype(np.float16)
    if mesh is not None:
        out["mesh_max"] = np.float32(np.nanmax(mesh)) if np.isfinite(mesh).any() else np.float32(np.nan)
    # Site box scalars on the native MRMS grid.
    # Clamp sub-zero clear-air returns (e.g. -8 dBZ) to 0.0 dBZ ONLY when >= 50% of the site box has valid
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
    if pr is not None and not refl_missing and box_cov >= MIN_SITE_REFL_VALID:
        pb = pr[np.ix_(li, lj)]
        pb_valid = float(np.isfinite(pb).mean()) if pb.size else 0.0
        out["site_prate_valid"] = np.float32(pb_valid)
        if pb_valid >= MIN_SITE_REFL_VALID:
            raw_pr_max = float(np.nanmax(pb)) if np.isfinite(pb).any() else 0.0
            out["site_prate_max"] = np.float32(max(0.0, raw_pr_max))
    key.parent.mkdir(parents=True, exist_ok=True)
    tmp = key.with_name(f".{key.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with open(tmp, "wb") as fh:
        np.savez(fh, **out)
    _os_replace_with_retry(tmp, key)
    _unlink_superseded_cache_siblings(key, base_stem, ".npz")
    return out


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
    fc = frame_cache or FRAME_CACHE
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


_SITE_IDX = None


def site_box_indices():
    global _SITE_IDX
    if _SITE_IDX is None:
        dlat = BOX_KM / 111.0
        dlon = BOX_KM / (111.0 * math.cos(math.radians(SITE_LAT)))
        lats = LAT0 - STEP * np.arange(NLAT)
        lons = LON0 + STEP * np.arange(NLON)
        li = np.where(np.abs(lats - SITE_LAT) <= dlat)[0]
        lj = np.where(np.abs(lons - SITE_LON) <= dlon)[0]
        _SITE_IDX = (li, lj)
    return _SITE_IDX


def resized_site_box_slices() -> tuple[slice, slice]:
    li, lj = site_box_indices()
    r0 = int(math.floor(li.min() * OUT_H / NLAT))
    r1 = int(math.ceil((li.max() + 1) * OUT_H / NLAT))
    c0 = int(math.floor(lj.min() * OUT_W / NLON))
    c1 = int(math.ceil((lj.max() + 1) * OUT_W / NLON))
    return slice(max(r0, 0), min(r1, OUT_H)), slice(max(c0, 0), min(c1, OUT_W))


def radar_km_per_pixel() -> tuple[float, float]:
    return adv.grid_km_per_pixel(OUT_H, OUT_W, cfg.LAT_MIN, cfg.LAT_MAX, cfg.LON_MIN, cfg.LON_MAX, SITE_LAT)


# ---------------------------------------------------------------- surface & GOES features (shared train/serve)
SURF_VARS = ["tmpf", "dwpf", "relh", "sknt", "gust", "alti", "vsby"]
SURF_TREND_VARS = ["tmpf", "dwpf", "alti", "sknt"]
LOCAL_VAR_MAP = [
    ("temperatureOutdoor", "temp"),
    ("dewpoint", "dew"),
    ("humidityOutdoor", "rh"),
    ("barometricPressureRelative", "pres"),
    ("windSpeed", "wind"),
    ("windGust", "gust"),
    ("rainHourly", "rain1h"),
    ("solarRadiation", "solar"),
]
LOCAL_TREND_RAW = ("temperatureOutdoor", "barometricPressureRelative")
GOES_BOX_NAMES = ("site", "west", "southwest", "south", "northwest")
RADAR_UPSTREAM_BOX_NAMES = ("west", "southwest", "south", "northwest")
RADAR_RING_SPECS: tuple[tuple[str, float, float], ...] = (
    ("ring_0_25km", 0.0, 25.0),
    ("ring_25_60km", 25.0, 60.0),
    ("ring_60_110km", 60.0, 110.0),
    ("ring_110_175km", 110.0, 175.0),
)
MIN_REGION_REFL_VALID = 0.25
LEGACY_COMPAT_STAGE1_COLUMNS = ("doy_sin", "doy_cos")


def _build_canonical_stage1_columns() -> list[str]:
    cols: list[str] = []
    for off in HIST_OFFSETS:
        tag = f"m{-off}" if off < 0 else "0"
        for bname, _bi in (("c13", 4), ("c08", 2), ("c02", 0), ("c15", 6)):
            for box_name in GOES_BOX_NAMES:
                if bname in ("c02", "c15") and box_name != "site":
                    continue
                cols.append(f"goes_{bname}_{box_name}_mean_t{tag}")
                if bname == "c13":
                    cols.append(f"goes_c13_{box_name}_min_t{tag}")
                    cols.append(f"goes_c13_{box_name}_p10_t{tag}")
        cols.append(f"goes_c13_minus_c15_site_t{tag}")
        cols.append(f"goes_c08_minus_c10_site_t{tag}")
    cols.append("goes_c13_site_trend30")
    cols.append("goes_c13_site_min_trend30")
    for c in SURF_VARS:
        cols.append(f"sfc_{c}")
    for c in SURF_TREND_VARS:
        cols.append(f"sfc_{c}_trend1h")
    for c, nm in LOCAL_VAR_MAP:
        cols.append(f"local_{nm}")
        if c in LOCAL_TREND_RAW:
            cols.append(f"local_{nm}_trend1h")
    # Wave 2a.2 (R3): drop doy_sin / doy_cos so trees cannot memorize per-event day-of-year offsets
    cols.extend(["hour_sin", "hour_cos"])
    # Site scalar & spatial coverage features
    cols.extend([
        "radar_site_max_t0",
        "radar_site_prate_max_t0",
        "radar_site_refl_trend30",
        "radar_site_mean_t0",
        "radar_site_frac20_t0",
        "radar_site_frac35_t0",
        "radar_site_frac20_trend30",
    ])
    # Directional upstream boxes (west, southwest, south, northwest)
    for bname in RADAR_UPSTREAM_BOX_NAMES:
        cols.extend([
            f"radar_{bname}_max_t0",
            f"radar_{bname}_mean_t0",
            f"radar_{bname}_frac20_t0",
            f"radar_{bname}_frac35_t0",
            f"radar_{bname}_max_trend30",
        ])
    # Concentric distance rings around the site (0-25, 25-60, 60-110, 110-175 km)
    for rname, _rin, _rout in RADAR_RING_SPECS:
        cols.extend([
            f"radar_{rname}_max_t0",
            f"radar_{rname}_mean_t0",
            f"radar_{rname}_frac20_t0",
            f"radar_{rname}_frac35_t0",
        ])
    # Causal radar lag, estimated optical-flow motion vector, and semi-Lagrangian advected site projections
    cols.extend([
        "radar_lag_min",
        "radar_motion_u_east_kmh",
        "radar_motion_v_north_kmh",
        "radar_motion_speed_kmh",
        "radar_motion_quality",
        "radar_motion_echo_frac",
        "radar_advect_site_refl_30",
        "radar_advect_site_refl_60",
        "radar_advect_site_prate_30",
        "radar_advect_site_prate_60",
        "radar_advect_delta_refl_30",
        "radar_advect_delta_refl_60",
        "radar_advect_site_mean_30",
        "radar_advect_site_mean_60",
        "radar_advect_site_frac20_30",
        "radar_advect_site_frac20_60",
    ])
    return cols


STAGE1_FEATURE_COLUMNS = _build_canonical_stage1_columns()
STAGE1_DIRECT_FEATURE_COLUMNS = [c for c in STAGE1_FEATURE_COLUMNS if not c.startswith("radar_")]


def stage1_schema_hash(cols: list[str]) -> str:
    return hashlib.sha256("\n".join(cols).encode("utf-8")).hexdigest()[:16]


def compute_legacy_doy_features(t: dt.datetime) -> dict[str, float]:
    """Deterministic retired doy_sin/doy_cos values for zero-downtime serving of pre-Wave-2a.2 bundles."""
    doy = t.timetuple().tm_yday
    return {
        "doy_sin": math.sin(2 * math.pi * doy / 365.25),
        "doy_cos": math.cos(2 * math.pi * doy / 365.25),
    }


def supply_legacy_stage1_row(bundle: dict | None, row: dict[str, float], t: dt.datetime) -> dict[str, float]:
    """Supply retired doy_sin/doy_cos keys on a shallow copy ONLY when an older saved bundle expects them."""
    if not bundle:
        return row
    needed = set(bundle.get("feat_cols") or ()) | set(bundle.get("direct_feat_cols") or ())
    want_legacy = [k for k in LEGACY_COMPAT_STAGE1_COLUMNS if k in needed and k not in row]
    if not want_legacy:
        return row
    out = dict(row)
    doy_vals = compute_legacy_doy_features(t)
    for k in want_legacy:
        out[k] = doy_vals[k]
    return out


def prepare_df_for_stage1_bundle(bundle: dict | None, df):
    """Attach retired doy_sin/doy_cos columns from _legacy_doy_* ONLY when evaluating a pre-Wave-2a.2 bundle."""
    if not bundle or len(df) == 0:
        return df
    needed = set(bundle.get("feat_cols") or ()) | set(bundle.get("direct_feat_cols") or ())
    assign_kw = {}
    for k in LEGACY_COMPAT_STAGE1_COLUMNS:
        helper = f"_legacy_{k}"
        if k in needed and k not in df.columns and helper in df.columns:
            assign_kw[k] = df[helper]
    return df.assign(**assign_kw) if assign_kw else df


def load_surface(files: list[Path]):
    import pandas as pd
    frames = []
    seen: set[Path] = set()
    for f in files:
        if f in seen:
            continue
        seen.add(f)
        try:
            df = pd.read_csv(f, na_values=["M"], low_memory=False)
            if "valid" in df.columns:
                frames.append(df)
        except Exception:
            continue
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["valid"] = pd.to_datetime(df["valid"], errors="coerce")
    dedup_cols = ["station", "valid"] if "station" in df.columns else ["valid"]
    df = df.dropna(subset=["valid"]).drop_duplicates(subset=dedup_cols).sort_values("valid")
    for c in SURF_VARS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_local(files: list[Path]):
    import pandas as pd
    rows = []
    seen: set[Path] = set()
    for f in files:
        if f in seen:
            continue
        seen.add(f)
        try:
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        except Exception:
            pass
    if not rows:
        return None
    df = pd.DataFrame(rows)
    tcol = "eventDate" if "eventDate" in df.columns else "received_utc"
    df["valid"] = pd.to_datetime(df[tcol], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["valid"]).sort_values("valid")
    return df


def surface_features(surf, local, t: dt.datetime) -> dict[str, float]:
    import pandas as pd
    # Pre-populate all canonical surface & local feature keys with NaN so sensor outages
    # produce normal NaN values rather than absent schema columns.
    feats: dict[str, float] = {}
    for c in SURF_VARS:
        feats[f"sfc_{c}"] = np.nan
    for c in SURF_TREND_VARS:
        feats[f"sfc_{c}_trend1h"] = np.nan
    for c, nm in LOCAL_VAR_MAP:
        feats[f"local_{nm}"] = np.nan
        if c in LOCAL_TREND_RAW:
            feats[f"local_{nm}_trend1h"] = np.nan

    if surf is not None:
        # Strict causal cutoff at t (no t+5m lookahead into post-t0 observations)
        win = surf[(surf["valid"] <= t) & (surf["valid"] >= t - dt.timedelta(minutes=90))]
        recent = win[win["valid"] >= t - dt.timedelta(minutes=20)]
        past = win[win["valid"] <= t - dt.timedelta(minutes=50)]
        if "station" in win.columns:
            rec_stn = recent.groupby("station")[SURF_VARS].mean() if len(recent) else None
            past_stn = past.groupby("station")[SURF_TREND_VARS].mean() if len(past) else None
            for c in SURF_VARS:
                v = rec_stn[c].dropna() if rec_stn is not None else ()
                feats[f"sfc_{c}"] = float(v.mean()) if len(v) else np.nan
            for c in SURF_TREND_VARS:
                if rec_stn is not None and past_stn is not None:
                    delta = (rec_stn[c] - past_stn[c]).dropna()
                    feats[f"sfc_{c}_trend1h"] = float(delta.mean()) if len(delta) else np.nan
                else:
                    feats[f"sfc_{c}_trend1h"] = np.nan
        else:
            for c in SURF_VARS:
                feats[f"sfc_{c}"] = float(recent[c].mean()) if len(recent) else np.nan
            for c in SURF_TREND_VARS:
                now = float(recent[c].mean()) if len(recent) else np.nan
                before = float(past[c].mean()) if len(past) else np.nan
                feats[f"sfc_{c}_trend1h"] = now - before
    if local is not None:
        # Strict causal cutoff at t (no t+2m lookahead into post-t0 local station readings)
        win = local[(local["valid"] <= t) & (local["valid"] >= t - dt.timedelta(minutes=70))]
        for c, nm in LOCAL_VAR_MAP:
            if c in win.columns and len(win):
                v = pd.to_numeric(win[c], errors="coerce")
                ok = v.notna()
                vals = v[ok]
                feats[f"local_{nm}"] = float(vals.iloc[-1]) if len(vals) else np.nan
                if c in LOCAL_TREND_RAW:
                    if len(vals) >= 2:
                        ts = win.loc[ok, "valid"]
                        dt_h = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / 3600.0
                        feats[f"local_{nm}_trend1h"] = float((vals.iloc[-1] - vals.iloc[0]) / dt_h) if dt_h >= 0.5 else np.nan
                    else:
                        feats[f"local_{nm}_trend1h"] = np.nan
    return feats


def goes_pixel_boxes():
    """Approximate pixel boxes on the resized GOES image using bbox fractions (GOES crop == same lat/lon bbox)."""
    def rc(lat, lon):
        # GOES crop covers the same lat/lon domain as the radar grid
        r = (cfg.LAT_MAX - lat) / (cfg.LAT_MAX - cfg.LAT_MIN) * OUT_H
        c = (lon - cfg.LON_MIN) / (cfg.LON_MAX - cfg.LON_MIN) * OUT_W
        return r, c
    dlat = BOX_KM / 111.0
    dlon = BOX_KM / (111.0 * math.cos(math.radians(SITE_LAT)))
    boxes = {
        "site": (SITE_LAT, SITE_LON),
        "west": (SITE_LAT, SITE_LON - 1.5),
        "southwest": (SITE_LAT - 1.0, SITE_LON - 1.2),
        "south": (SITE_LAT - 1.3, SITE_LON),
        "northwest": (SITE_LAT + 1.0, SITE_LON - 1.2),
    }
    out = {}
    for k, (la, lo) in boxes.items():
        r0, c0 = rc(la + dlat, lo - dlon)
        r1, c1 = rc(la - dlat, lo + dlon)
        out[k] = (max(int(r0), 0), min(int(math.ceil(r1)), OUT_H), max(int(c0), 0), min(int(math.ceil(c1)), OUT_W))
    return out


def goes_features(frames: dict[int, np.ndarray]) -> dict[str, float]:
    boxes = goes_pixel_boxes()
    feats: dict[str, float] = {}
    for off in HIST_OFFSETS:
        tag = f"m{-off}" if off < 0 else "0"
        fr = frames.get(off)
        f = fr.astype(np.float32) if fr is not None else None
        for bname, bi in (("c13", 4), ("c08", 2), ("c02", 0), ("c15", 6)):
            for bname2 in GOES_BOX_NAMES:
                if bname in ("c02", "c15") and bname2 != "site":
                    continue
                r0, r1, c0, c1 = boxes[bname2]
                patch = f[bi, r0:r1, c0:c1] if f is not None else None
                has_fin = patch is not None and np.isfinite(patch).any()
                feats[f"goes_{bname}_{bname2}_mean_t{tag}"] = float(np.nanmean(patch)) if has_fin else np.nan
                if bname == "c13":
                    feats[f"goes_c13_{bname2}_min_t{tag}"] = float(np.nanmin(patch)) if has_fin else np.nan
                    feats[f"goes_c13_{bname2}_p10_t{tag}"] = float(np.nanpercentile(patch, 10)) if has_fin else np.nan
        # split-window / water vapour differences over Site (index 3 is CMI_C09; column name kept for saved Stage 1 compatibility)
        r0, r1, c0, c1 = boxes["site"]
        if f is not None:
            d13_15 = f[4, r0:r1, c0:c1] - f[6, r0:r1, c0:c1]
            d08_09 = f[2, r0:r1, c0:c1] - f[3, r0:r1, c0:c1]
            feats[f"goes_c13_minus_c15_site_t{tag}"] = float(np.nanmean(d13_15)) if np.isfinite(d13_15).any() else np.nan
            feats[f"goes_c08_minus_c10_site_t{tag}"] = float(np.nanmean(d08_09)) if np.isfinite(d08_09).any() else np.nan
        else:
            feats[f"goes_c13_minus_c15_site_t{tag}"] = np.nan
            feats[f"goes_c08_minus_c10_site_t{tag}"] = np.nan
    r0, r1, c0, c1 = boxes["site"]
    if 0 in frames and -30 in frames:
        a = frames[0].astype(np.float32)[4, r0:r1, c0:c1]
        b = frames[-30].astype(np.float32)[4, r0:r1, c0:c1]
        if np.isfinite(a).any() and np.isfinite(b).any():
            feats["goes_c13_site_trend30"] = float(np.nanmean(a) - np.nanmean(b))
            feats["goes_c13_site_min_trend30"] = float(np.nanmin(a) - np.nanmin(b))
        else:
            feats["goes_c13_site_trend30"] = np.nan
            feats["goes_c13_site_min_trend30"] = np.nan
    else:
        feats["goes_c13_site_trend30"] = np.nan
        feats["goes_c13_site_min_trend30"] = np.nan
    return feats


RADAR_HIST_OFFSETS = (-50, -40, -30, -20, -10, 0)
TRAIN_RADAR_LAG10_PROB = 0.35


def select_persistence_radar(
    get_radar_at_offset_fn,
    *,
    prefer_lag_min: int = 0,
    allow_lag10_fallback: bool = True,
    lag10_only: bool = False,
) -> dict:
    """Select causal persistence radar (t0 or t0-10m fallback) and rate-anchored trend base (-30/-20/-40m).

    Shared between training and live inference so train/serve radar lag semantics stay aligned.
    Only frames passing is_site_radar_valid() are accepted.
    """
    if lag10_only:
        cand_lags = [10]
    elif prefer_lag_min == 10:
        cand_lags = [10, 0] if allow_lag10_fallback else [10]
    else:
        cand_lags = [0, 10] if allow_lag10_fallback else [0]

    r0 = None
    r0_off: int | None = None
    for lag in cand_lags:
        off = -lag
        cand = get_radar_at_offset_fn(off)
        if is_site_radar_valid(cand):
            r0 = cand
            r0_off = off
            break
    rm30 = None
    rm30_off: int | None = None
    trend_span_min: float = 30.0
    if r0 is not None and r0_off is not None:
        for span in (30, 20, 40):
            cand_off = r0_off - span
            cand_prev = get_radar_at_offset_fn(cand_off)
            if is_site_radar_valid(cand_prev):
                rm30 = cand_prev
                rm30_off = cand_off
                trend_span_min = float(span)
                break
    return {
        "r0": r0,
        "r0_offset_min": r0_off,
        "lag_min": (-r0_off) if r0_off is not None else None,
        "rm30": rm30,
        "rm30_offset_min": rm30_off,
        "trend_span_min": trend_span_min,
        "has_trend_base": rm30 is not None,
    }


_RADAR_GEOM_CACHE: tuple | None = None


def _radar_geometry_masks() -> tuple[dict[str, tuple[slice, slice, int]], dict[str, tuple[np.ndarray, int]]]:
    """Precompute upstream box slices and concentric distance-ring flat indices on (OUT_H, OUT_W)."""
    global _RADAR_GEOM_CACHE
    gkey = (
        OUT_H,
        OUT_W,
        NLAT,
        NLON,
        round(float(LAT0), 5),
        round(float(LON0), 5),
        round(float(STEP), 5),
        round(float(SITE_LAT), 5),
        round(float(SITE_LON), 5),
        round(float(BOX_KM), 3),
    )
    if _RADAR_GEOM_CACHE is not None and _RADAR_GEOM_CACHE[0] == gkey:
        return _RADAR_GEOM_CACHE[1], _RADAR_GEOM_CACHE[2]

    nat_i = (np.arange(OUT_H, dtype=np.float32) + 0.5) * (NLAT / float(OUT_H)) - 0.5
    nat_j = (np.arange(OUT_W, dtype=np.float32) + 0.5) * (NLON / float(OUT_W)) - 0.5
    lats_1d = float(LAT0) - float(STEP) * nat_i
    lons_1d = float(LON0) + float(STEP) * nat_j
    cos_lat = max(0.1, math.cos(math.radians(SITE_LAT)))
    dlat = BOX_KM / 111.0
    dlon = BOX_KM / (111.0 * cos_lat)
    centers = {
        "site": (SITE_LAT, SITE_LON),
        "west": (SITE_LAT, SITE_LON - 1.5),
        "southwest": (SITE_LAT - 1.0, SITE_LON - 1.2),
        "south": (SITE_LAT - 1.3, SITE_LON),
        "northwest": (SITE_LAT + 1.0, SITE_LON - 1.2),
    }
    box_slices: dict[str, tuple[slice, slice, int]] = {}
    for bname, (la, lo) in centers.items():
        ri = np.where(np.abs(lats_1d - la) <= dlat)[0]
        cj = np.where(np.abs(lons_1d - lo) <= dlon)[0]
        if ri.size and cj.size:
            r0_i, r1_i = int(ri[0]), int(ri[-1]) + 1
            c0_i, c1_i = int(cj[0]), int(cj[-1]) + 1
            box_slices[bname] = (slice(r0_i, r1_i), slice(c0_i, c1_i), (r1_i - r0_i) * (c1_i - c0_i))
        else:
            box_slices[bname] = (slice(0, 0), slice(0, 0), 0)

    dy_km = (lats_1d[:, None] - SITE_LAT) * 111.0
    dx_km = (lons_1d[None, :] - SITE_LON) * (111.0 * cos_lat)
    dist_km = np.hypot(dy_km, dx_km)
    ring_masks: dict[str, tuple[np.ndarray, int]] = {}
    for rname, r_in, r_out in RADAR_RING_SPECS:
        idx = np.flatnonzero((dist_km >= float(r_in)) & (dist_km < float(r_out)))
        ring_masks[rname] = (idx, int(idx.size))

    _RADAR_GEOM_CACHE = (gkey, box_slices, ring_masks)
    return box_slices, ring_masks


def _region_refl_stats(vals_1d: np.ndarray, n_total: int) -> tuple[float, float, float, float]:
    if n_total <= 0 or vals_1d.size == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    fin = vals_1d[np.isfinite(vals_1d)]
    if fin.size == 0 or (fin.size / float(n_total)) < MIN_REGION_REFL_VALID:
        return (np.nan, np.nan, np.nan, np.nan)
    return (
        float(np.max(fin)),
        float(np.mean(fin)),
        float(np.mean(fin >= 20.0)),
        float(np.mean(fin >= 35.0)),
    )


def _extract_radar_spatial_stats(
    r: dict | None,
    memo: dict[int, dict[str, tuple[float, float, float, float]]] | None = None,
) -> dict[str, tuple[float, float, float, float]]:
    if not is_site_radar_valid(r) or r is None or "refl" not in r:
        return {}
    if memo is not None and id(r) in memo:
        return memo[id(r)]
    arr = np.asarray(r["refl"], dtype=np.float32)
    if arr.shape != (OUT_H, OUT_W):
        return {}
    clipped = np.where(np.isfinite(arr), np.clip(arr, 0.0, REFL_MAX_CLIP), np.nan)
    flat = clipped.ravel()
    box_slices, ring_masks = _radar_geometry_masks()
    stats: dict[str, tuple[float, float, float, float]] = {}
    for bname, (rs, cs, n_tot) in box_slices.items():
        stats[bname] = _region_refl_stats(clipped[rs, cs].ravel(), n_tot)
    for rname, (fidx, n_tot) in ring_masks.items():
        stats[rname] = _region_refl_stats(flat[fidx] if n_tot > 0 else flat[:0], n_tot)
    if memo is not None:
        memo[id(r)] = stats
    return stats


def build_feature_row(
    frames: dict[int, np.ndarray],
    surf,
    local,
    t: dt.datetime,
    r0: dict | None,
    r_prev30: dict | None = None,
    radar_trend_span_min: float = 30.0,
    *,
    radar_lag_min: int | float | None = None,
    adv_forecast: dict | None = None,
    spatial_memo: dict[int, dict[str, tuple[float, float, float, float]]] | None = None,
) -> dict[str, float]:
    """Single shared Stage 1 feature builder used identically by training and live inference."""
    row: dict[str, float] = {col: np.nan for col in STAGE1_FEATURE_COLUMNS}
    row.update(goes_features(frames))
    row.update(surface_features(surf, local, t))
    hour = t.hour + t.minute / 60.0
    row["hour_sin"] = math.sin(2 * math.pi * hour / 24.0)
    row["hour_cos"] = math.cos(2 * math.pi * hour / 24.0)

    r0_ok = is_site_radar_valid(r0)
    rp_ok = is_site_radar_valid(r_prev30)
    r0_refl = max(0.0, float(r0["site_refl_max"])) if (r0_ok and r0 is not None and "site_refl_max" in r0) else np.nan
    r0_prate = (
        max(0.0, float(r0["site_prate_max"]))
        if (r0_ok and r0 is not None and "site_prate_max" in r0 and math.isfinite(float(r0["site_prate_max"])))
        else np.nan
    )
    row["radar_site_max_t0"] = r0_refl
    row["radar_site_prate_max_t0"] = r0_prate
    rate_scale = (30.0 / float(radar_trend_span_min)) if (radar_trend_span_min and radar_trend_span_min > 0) else np.nan
    if math.isfinite(r0_refl) and rp_ok and r_prev30 is not None and "site_refl_max" in r_prev30 and math.isfinite(rate_scale):
        raw_delta = r0_refl - max(0.0, float(r_prev30["site_refl_max"]))
        row["radar_site_refl_trend30"] = raw_delta * rate_scale
    else:
        row["radar_site_refl_trend30"] = np.nan

    if not r0_ok or r0 is None:
        return row

    lag_val = float(radar_lag_min) if (radar_lag_min is not None and math.isfinite(float(radar_lag_min))) else 0.0
    row["radar_lag_min"] = lag_val

    sp0 = _extract_radar_spatial_stats(r0, spatial_memo)
    spp = _extract_radar_spatial_stats(r_prev30, spatial_memo) if rp_ok else {}
    if "site" in sp0:
        _smax, smean, sf20, sf35 = sp0["site"]
        row["radar_site_mean_t0"] = smean
        row["radar_site_frac20_t0"] = sf20
        row["radar_site_frac35_t0"] = sf35
        if "site" in spp and math.isfinite(sf20) and math.isfinite(spp["site"][2]) and math.isfinite(rate_scale):
            row["radar_site_frac20_trend30"] = (sf20 - spp["site"][2]) * rate_scale

    for bname in RADAR_UPSTREAM_BOX_NAMES:
        if bname in sp0:
            bmax, bmean, bf20, bf35 = sp0[bname]
            row[f"radar_{bname}_max_t0"] = bmax
            row[f"radar_{bname}_mean_t0"] = bmean
            row[f"radar_{bname}_frac20_t0"] = bf20
            row[f"radar_{bname}_frac35_t0"] = bf35
            if bname in spp and math.isfinite(bmax) and math.isfinite(spp[bname][0]) and math.isfinite(rate_scale):
                row[f"radar_{bname}_max_trend30"] = (bmax - spp[bname][0]) * rate_scale

    for rname, _rin, _rout in RADAR_RING_SPECS:
        if rname in sp0:
            rmax, rmean, rf20, rf35 = sp0[rname]
            row[f"radar_{rname}_max_t0"] = rmax
            row[f"radar_{rname}_mean_t0"] = rmean
            row[f"radar_{rname}_frac20_t0"] = rf20
            row[f"radar_{rname}_frac35_t0"] = rf35

    rs_box, cs_box = resized_site_box_slices()
    adv_fc = adv_forecast
    if adv_fc is None:
        km_y, km_x = radar_km_per_pixel()
        dt_mot = float(radar_trend_span_min) if (rp_ok and radar_trend_span_min and radar_trend_span_min > 0) else None
        adv_fc = adv.forecast_advection_from_radar(
            r0,
            r_prev30 if rp_ok else None,
            dt_motion_min=dt_mot,
            lag_min=lag_val,
            horizons=(30, 60),
            site_box_slices=(rs_box, cs_box),
            km_per_px_y=km_y,
            km_per_px_x=km_x,
            refl_max_clip=REFL_MAX_CLIP,
        )

    if isinstance(adv_fc, dict) and bool(adv_fc.get("available")):
        mot = adv_fc.get("motion") or {}
        for mcol, mkey in (
            ("radar_motion_u_east_kmh", "u_east_kmh"),
            ("radar_motion_v_north_kmh", "v_north_kmh"),
            ("radar_motion_speed_kmh", "speed_kmh"),
            ("radar_motion_quality", "quality"),
            ("radar_motion_echo_frac", "echo_frac"),
        ):
            mv = mot.get(mkey)
            if mv is not None and math.isfinite(float(mv)):
                row[mcol] = float(mv)
        adv_site = adv_fc.get("site") or {}
        adv_grids = adv_fc.get("grids") or {}
        for lead in (30, 60):
            ar = adv_site.get(f"site_refl_max_{lead}")
            ap = adv_site.get(f"site_prate_max_{lead}")
            if ar is not None and math.isfinite(float(ar)):
                arf = float(ar)
                row[f"radar_advect_site_refl_{lead}"] = arf
                if math.isfinite(r0_refl):
                    row[f"radar_advect_delta_refl_{lead}"] = arf - r0_refl
            if ap is not None and math.isfinite(float(ap)):
                row[f"radar_advect_site_prate_{lead}"] = float(ap)
            gkey = f"refl_p{lead}"
            if gkey in adv_grids:
                g_box = np.asarray(adv_grids[gkey], dtype=np.float32)[rs_box, cs_box]
                g_fin = g_box[np.isfinite(g_box)]
                if g_fin.size > 0:
                    row[f"radar_advect_site_mean_{lead}"] = float(np.mean(g_fin))
                    row[f"radar_advect_site_frac20_{lead}"] = float(np.mean(g_fin >= 20.0))

    return row


def featurize_samples(
    lst: list[dict],
    goes_arr: dict,
    radar_arr: dict,
    surf_cache: dict,
    *,
    simulate_lag10_prob: float = 0.0,
    lag10_only: bool = False,
    rng=None,
):
    """Build Stage 1 feature & target DataFrame from indexed samples with optional t0-10m radar lag simulation."""
    import pandas as pd

    if not lst:
        return pd.DataFrame(
            columns=[
                *STAGE1_FEATURE_COLUMNS,
                "_persist_prate_t0",
                "_radar_lag_min",
                "_legacy_doy_sin",
                "_legacy_doy_cos",
                "_advect_refl_30",
                "_advect_refl_60",
                "_advect_prate_30",
                "_advect_prate_60",
                *STAGE1_TARGETS,
                "group",
            ]
        )

    def _radar_of(s: dict, lead: int):
        p = s["radar"].get(lead)
        if p is None:
            return None
        r = radar_arr.get((p, s["radar_src"]))
        return r if is_site_radar_valid(r) else None

    km_y, km_x = radar_km_per_pixel()
    rs_box, cs_box = resized_site_box_slices()
    spatial_memo: dict[int, dict[str, tuple[float, float, float, float]]] = {}
    rows = []
    for s in lst:
        frames = {o: goes_arr[p] for o, p in s["goes"].items()}
        surf, local = surf_cache.get(s["group"], (None, None))
        prefer_lag = 10 if (rng is not None and simulate_lag10_prob > 0.0 and float(rng.random()) < simulate_lag10_prob) else 0
        sel = select_persistence_radar(
            lambda off, _s=s: _radar_of(_s, off),
            prefer_lag_min=prefer_lag,
            allow_lag10_fallback=not lag10_only,
            lag10_only=lag10_only,
        )
        r_adv_prev, _adv_off, adv_dt = adv.select_advection_prev_radar(
            lambda off, _s=s: _radar_of(_s, off),
            sel["r0_offset_min"],
            is_site_radar_valid,
        )
        adv_fc = adv.forecast_advection_from_radar(
            sel["r0"],
            r_adv_prev,
            dt_motion_min=adv_dt,
            lag_min=sel["lag_min"],
            horizons=(30, 60),
            site_box_slices=(rs_box, cs_box),
            km_per_px_y=km_y,
            km_per_px_x=km_x,
            refl_max_clip=REFL_MAX_CLIP,
        )
        f = build_feature_row(
            frames,
            surf,
            local,
            s["t"],
            sel["r0"],
            sel["rm30"],
            radar_trend_span_min=float(sel["trend_span_min"]),
            radar_lag_min=sel["lag_min"],
            adv_forecast=adv_fc,
            spatial_memo=spatial_memo,
        )
        f["_persist_prate_t0"] = f["radar_site_prate_max_t0"]
        f["_radar_lag_min"] = float(sel["lag_min"]) if sel["lag_min"] is not None else np.nan
        legacy_doy = compute_legacy_doy_features(s["t"])
        f["_legacy_doy_sin"] = legacy_doy["doy_sin"]
        f["_legacy_doy_cos"] = legacy_doy["doy_cos"]
        adv_site = adv_fc.get("site") or {}
        for lead in (30, 60):
            ar = adv_site.get(f"site_refl_max_{lead}")
            ap = adv_site.get(f"site_prate_max_{lead}")
            f[f"_advect_refl_{lead}"] = float(ar) if (ar is not None and math.isfinite(float(ar))) else np.nan
            f[f"_advect_prate_{lead}"] = float(ap) if (ap is not None and math.isfinite(float(ap))) else np.nan
            r = _radar_of(s, lead)
            f[f"y_refl_{lead}"] = max(0.0, float(r["site_refl_max"])) if r is not None else np.nan
            f[f"y_prate_{lead}"] = (
                max(0.0, float(r["site_prate_max"]))
                if (r is not None and "site_prate_max" in r and math.isfinite(float(r["site_prate_max"])))
                else np.nan
            )
        f["group"] = s["group"]
        rows.append(f)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- shared Stage 1 model bundle
def apply_platt_calibration(raw_prob: np.ndarray, cal: dict | None) -> np.ndarray:
    """Apply JSON-serialized Platt scaling in logit space (identity when cal is absent)."""
    p = np.clip(np.asarray(raw_prob, dtype=float), 0.0, 1.0)
    if not cal:
        return p
    a = float(cal.get("a", 1.0))
    b = float(cal.get("b", 0.0))
    if abs(a - 1.0) < 1e-9 and abs(b) < 1e-9:
        return p
    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    logit = np.log(pc / (1.0 - pc))
    z = np.clip(a * logit + b, -40.0, 40.0)
    return np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0)


def load_stage1_bundle(s1_dir: Path) -> dict:
    """Load Stage 1 regressors, direct fallbacks, exceedance classifiers, and schema metadata."""
    import lightgbm as lgb

    fc_path = s1_dir / "feature_columns.json"
    feat_cols = json.loads(fc_path.read_text(encoding="utf-8"))
    meta_path = s1_dir / "schema_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    dfc_path = s1_dir / "direct_feature_columns.json"
    direct_feat_cols = (
        json.loads(dfc_path.read_text(encoding="utf-8"))
        if dfc_path.is_file()
        else meta.get("direct_feature_columns", [])
    )
    models = {}
    direct_models = {}
    prob_models = {}
    for tgt in STAGE1_TARGETS:
        p = s1_dir / f"{tgt}.txt"
        if p.is_file():
            models[tgt] = lgb.Booster(model_file=str(p))
        dp = s1_dir / f"direct_{tgt}.txt"
        if dp.is_file():
            direct_models[tgt] = lgb.Booster(model_file=str(dp))
    for pname, _tgt, _thr in STAGE1_PROB_SPECS:
        pp = s1_dir / f"{pname}.txt"
        if pp.is_file():
            prob_models[pname] = lgb.Booster(model_file=str(pp))
    return {
        "dir": s1_dir,
        "feat_cols": feat_cols,
        "direct_feat_cols": direct_feat_cols,
        "schema_hash": meta.get("schema_hash"),
        "target_mode": meta.get("target_mode", "direct"),
        "prob_thresholds": meta.get("prob_thresholds", {}),
        "prob_calibrators": meta.get("prob_calibrators", {}),
        "models": models,
        "direct_models": direct_models,
        "prob_models": prob_models,
        "meta": meta,
    }


def check_stage1_schema(bundle: dict, available_columns) -> list[str]:
    """Return any required feature columns missing from available_columns (empty list == valid)."""
    avail = set(available_columns)
    absent = [c for c in bundle["feat_cols"] if c not in avail]
    for c in bundle.get("direct_feat_cols") or []:
        if c not in avail and c not in absent:
            absent.append(c)
    expected_hash = bundle.get("schema_hash")
    if expected_hash and stage1_schema_hash(bundle["feat_cols"]) != expected_hash:
        absent.append("__schema_hash_mismatch__")
    return absent


def _persist_series_for_target(df, tgt: str) -> np.ndarray:
    if "refl" in tgt:
        return df["radar_site_max_t0"].to_numpy(dtype=float) if "radar_site_max_t0" in df.columns else np.full(len(df), np.nan)
    for col in ("radar_site_prate_max_t0", "_persist_prate_t0"):
        if col in df.columns:
            return df[col].to_numpy(dtype=float)
    return np.full(len(df), np.nan)


def _advect_series_for_target(df, tgt: str) -> np.ndarray:
    suffix = tgt[2:] if tgt.startswith("y_") else tgt
    for col in (f"_advect_{suffix}", f"radar_advect_site_{suffix}"):
        if col in df.columns:
            return df[col].to_numpy(dtype=float)
    return np.full(len(df), np.nan)


def _stage1_anchor_series(df, tgt: str, target_mode: str) -> np.ndarray:
    """Resolve the Stage 1 residual anchor series ('advection_residual' falls back to persistence when advection is NaN)."""
    p0 = _persist_series_for_target(df, tgt)
    if target_mode == "advection_residual":
        adv_s = _advect_series_for_target(df, tgt)
        return np.where(np.isfinite(adv_s), adv_s, p0)
    return p0


def predict_stage1_df(bundle: dict, df) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Predict Stage 1 clipped targets (and calibrated exceedance probabilities) for a DataFrame of feature rows."""
    df_prep = prepare_df_for_stage1_bundle(bundle, df)
    absent = check_stage1_schema(bundle, df_prep.columns)
    if absent:
        raise ValueError(f"Stage 1 feature schema mismatch; absent columns: {absent}")
    if len(df_prep) == 0:
        return {k: np.empty(0, dtype=float) for k in bundle["models"]}, {k: np.empty(0, dtype=float) for k in bundle["prob_models"]}
    X = df_prep.reindex(columns=bundle["feat_cols"]).astype(float)
    Xd = df_prep.reindex(columns=bundle["direct_feat_cols"]).astype(float) if bundle["direct_feat_cols"] else None
    tmode = bundle.get("target_mode", "direct")
    preds: dict[str, np.ndarray] = {}
    for tgt, booster in bundle["models"].items():
        raw = np.asarray(booster.predict(X), dtype=float)
        if tmode in ("residual", "advection_residual"):
            anchor = _stage1_anchor_series(df_prep, tgt, tmode)
            out = anchor + raw
            miss = ~np.isfinite(anchor)
            if miss.any():
                if tgt in bundle["direct_models"] and Xd is not None:
                    out[miss] = np.asarray(bundle["direct_models"][tgt].predict(Xd.loc[miss]), dtype=float)
                else:
                    out[miss] = np.nan
        else:
            out = raw
        hi = REFL_MAX_CLIP if "refl" in tgt else None
        preds[tgt] = np.clip(out, 0.0, hi)

    probs: dict[str, np.ndarray] = {}
    calibrators = bundle.get("prob_calibrators") or {}
    for pname, pbooster in bundle["prob_models"].items():
        raw_p = np.asarray(pbooster.predict(X), dtype=float)
        probs[pname] = apply_platt_calibration(raw_p, calibrators.get(pname))
    return preds, probs


# ---------------------------------------------------------------- sample index & stratified split
def build_samples(groups: list[Group], smoke: bool):
    samples = []
    counts = {}
    for g in groups:
        n_seq = 0
        for t in sorted(g.goes):
            if not all((t + dt.timedelta(minutes=o)) in g.goes for o in HIST_OFFSETS):
                continue
            tgts = {lead: g.radar.get(t + dt.timedelta(minutes=lead)) for lead in (*RADAR_HIST_OFFSETS, 30, 60)}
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


def split_samples(
    samples: list[dict],
    radar_arr: dict | None = None,
    ckpt_dir: Path | None = None,
    persist_benchmark: bool = False,
    reseed_benchmark: bool = False,
):
    """Stratified 3-way split: train, val (early stopping / epoch choice), and fixed storm+dry benchmark."""
    by_group: dict[str, list] = {}
    for s in samples:
        by_group.setdefault(s["group"], []).append(s)
    gstats = _group_storm_stats(by_group, radar_arr)
    names = sorted(by_group, key=lambda n: (gstats[n]["t_min"], n))

    if len(names) < 2:
        ordered = sorted(samples, key=lambda s: s["t"])
        n = len(ordered)
        if n >= 24:
            k1 = int(round(0.7 * n))
            k2 = int(round(0.85 * n))
            train = ordered[:k1]
            val = ordered[min(n, k1 + 6):k2]
            bench = ordered[min(n, k2 + 6):]
            note = f"single group ({names}); chronological 70/15/15 split with 1-hour gaps"
            return train, val, bench, note, "chronological_70_15_15"
        k = int(round(0.8 * n))
        note = f"fewer than 2 events/days have paired frames ({names}); falling back to chronological 80/20 split with a 1-hour gap"
        return ordered[:k], ordered[min(n, k + 6):], [], note, "chronological_80_20"

    # 1. Fixed benchmark selection (storm event + complete live day when available)
    bench_names: set[str] = set()
    bench_file = (ckpt_dir / "benchmark_groups.json") if ckpt_dir is not None else None
    env_bench = [x.strip() for x in (cfg.env("WEATHER_ML_BENCHMARK_GROUPS", "") or "").split(",") if x.strip()]
    total_stormy = sum(1 for n in names if gstats[n]["is_stormy"])
    previous_saved_groups: list[str] | None = None

    if env_bench:
        bench_names = {n for n in env_bench if n in by_group}
    elif bench_file is not None and bench_file.is_file():
        try:
            saved = json.loads(bench_file.read_text(encoding="utf-8"))
            saved_groups = list(saved.get("groups") or [])
            if reseed_benchmark:
                previous_saved_groups = saved_groups
                log(f"re-seeding benchmark_groups.json (--reseed-benchmark); previous={saved_groups}")
            else:
                missing_saved = [n for n in saved_groups if n not in by_group]
                if missing_saved:
                    log(f"WARNING: benchmark_groups.json references missing group(s): {missing_saved}")
                cand = [n for n in saved_groups if n in by_group]
                if cand and len(cand) < len(names) - 1:
                    bench_names = set(cand)
                    has_storm = any(gstats[n]["is_stormy"] for n in cand)
                    if not has_storm and total_stormy >= 3:
                        log("NOTE: persisted benchmark_groups.json has 0 stormy groups while >=3 stormy groups exist; pass --reseed-benchmark to re-select.")
        except Exception as exc:
            log(f"WARNING: failed to read {bench_file}: {exc!r}")

    if not bench_names and len(names) >= 4:
        hist_names = [n for n in names if gstats[n]["kind"] == "historical"]
        live_names = [n for n in names if gstats[n]["kind"] == "live"]
        stormy_hist = sorted(
            [n for n in hist_names if gstats[n]["is_stormy"]],
            key=lambda n: (gstats[n]["wet_samples"], gstats[n]["max_site_dbz"], n),
        )
        if len(stormy_hist) >= 3:
            bench_names.add(stormy_hist[len(stormy_hist) // 2])
        elif len(hist_names) >= 3:
            bench_names.add(hist_names[len(hist_names) // 2])
        if len(live_names) >= 3:
            # pick an early full UTC day (avoid index -1 partial current day and index 0 partial first day)
            bench_names.add(live_names[1])
        if not bench_names:
            stormy_all = sorted(
                [n for n in names if gstats[n]["is_stormy"]],
                key=lambda n: (gstats[n]["wet_samples"], gstats[n]["max_site_dbz"], n),
            )
            if len(stormy_all) >= 3:
                bench_names.add(stormy_all[len(stormy_all) // 2])
            else:
                bench_names.add(names[-2])
        if persist_benchmark and bench_file is not None and bench_names:
            payload: dict = {
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "groups": sorted(bench_names),
                "group_stats": {n: gstats[n] for n in sorted(bench_names)},
            }
            if previous_saved_groups is not None:
                payload["previous_groups"] = previous_saved_groups
            atomic_write_json(bench_file, payload, default=str)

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

    train = [s for s in samples if s["group"] not in val_names and s["group"] not in bench_names]
    val = [s for s in samples if s["group"] in val_names]
    bench = [s for s in samples if s["group"] in bench_names]
    if not train:
        train, val = val, []
    note = f"stratified event/day split: val={sorted(val_names)} benchmark={sorted(bench_names)}"
    return train, val, bench, note, "stratified_event_day"


# ---------------------------------------------------------------- metrics
def reg_metrics(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() == 0:
        return {"n": 0}
    e = p[m] - y[m]
    return {"n": int(m.sum()), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2)))}


def csi(y, p, thr=35.0):
    m = np.isfinite(y) & np.isfinite(p)
    yo, po = y[m] >= thr, p[m] >= thr
    hits = int(np.sum(yo & po)); miss = int(np.sum(yo & ~po)); fa = int(np.sum(~yo & po))
    denom = hits + miss + fa
    return {"threshold_dbz": thr, "hits": hits, "misses": miss, "false_alarms": fa, "csi": float(hits / denom) if denom else None,
            "pod": float(hits / (hits + miss)) if hits + miss else None, "far": float(fa / (hits + fa)) if hits + fa else None}


def wet_mask(y: np.ndarray, persist: np.ndarray | None = None, thr: float = WET_DBZ_THRESHOLD) -> np.ndarray:
    """Cases where actual or persistence reaches >= thr dBZ."""
    w = np.isfinite(y) & (y >= thr)
    if persist is not None:
        w = w | (np.isfinite(persist) & (persist >= thr))
    return w


def full_refl_eval(
    y: np.ndarray,
    pred: np.ndarray,
    persist: np.ndarray | None = None,
    advect: np.ndarray | None = None,
) -> dict:
    """Overall + wet-only regression and CSI metrics with matching persistence and advection baselines."""
    res = reg_metrics(y, pred)
    res["csi35"] = csi(y, pred, 35.0)
    res["csi20"] = csi(y, pred, 20.0)
    wm = wet_mask(y, persist, WET_DBZ_THRESHOLD)
    if wm.any():
        wo = reg_metrics(y[wm], pred[wm])
        wo["csi35"] = csi(y[wm], pred[wm], 35.0)
        wo["csi20"] = csi(y[wm], pred[wm], 20.0)
        res["wet_only"] = wo
    else:
        res["wet_only"] = {"n": 0}
    if persist is not None and np.isfinite(persist).any():
        pb = reg_metrics(y, persist)
        pb["csi35"] = csi(y, persist, 35.0)
        pb["csi20"] = csi(y, persist, 20.0)
        if wm.any() and np.isfinite(persist[wm]).any():
            pwo = reg_metrics(y[wm], persist[wm])
            pwo["csi35"] = csi(y[wm], persist[wm], 35.0)
            pwo["csi20"] = csi(y[wm], persist[wm], 20.0)
            pb["wet_only"] = pwo
        else:
            pb["wet_only"] = {"n": 0}
        res["persistence_baseline"] = pb
    if advect is not None and np.isfinite(advect).any():
        ab = reg_metrics(y, advect)
        ab["csi35"] = csi(y, advect, 35.0)
        ab["csi20"] = csi(y, advect, 20.0)
        if wm.any() and np.isfinite(advect[wm]).any():
            awo = reg_metrics(y[wm], advect[wm])
            awo["csi35"] = csi(y[wm], advect[wm], 35.0)
            awo["csi20"] = csi(y[wm], advect[wm], 20.0)
            ab["wet_only"] = awo
        else:
            ab["wet_only"] = {"n": 0}
        res["advection_baseline"] = ab
    return res


def prob_metrics(
    y_true_bin: np.ndarray,
    prob: np.ndarray,
    thr: float = 0.5,
    persist_bin: np.ndarray | None = None,
    advect_bin: np.ndarray | None = None,
) -> dict:
    m = np.isfinite(y_true_bin) & np.isfinite(prob)
    if m.sum() == 0:
        return {"n": 0}
    yb = y_true_bin[m].astype(bool)
    pb = prob[m].astype(float)
    yf = yb.astype(float)
    brier = float(np.mean((pb - yf) ** 2))
    obs_freq = float(np.mean(yf))
    clim_brier = float(obs_freq * (1.0 - obs_freq))
    po = pb >= thr
    hits = int(np.sum(yb & po)); miss = int(np.sum(yb & ~po)); fa = int(np.sum(~yb & po))
    denom = hits + miss + fa
    res = {
        "n": int(m.sum()),
        "positives": int(yb.sum()),
        "observed_freq": round(obs_freq, 4),
        "mean_pred_prob": round(float(np.mean(pb)), 4),
        "prob_threshold": round(float(thr), 3),
        "brier": brier,
        "climatology_brier": clim_brier,
        "hits": hits,
        "misses": miss,
        "false_alarms": fa,
        "csi": float(hits / denom) if denom else None,
        "pod": float(hits / (hits + miss)) if (hits + miss) else None,
        "far": float(fa / (hits + fa)) if (hits + fa) else None,
    }
    if persist_bin is not None:
        pm = persist_bin[m]
        fin_p = np.isfinite(pm)
        if fin_p.any():
            res["persistence_brier"] = float(np.mean((pm[fin_p].astype(float) - yf[fin_p]) ** 2))
    if advect_bin is not None:
        am = advect_bin[m]
        fin_a = np.isfinite(am)
        if fin_a.any():
            res["advection_brier"] = float(np.mean((am[fin_a].astype(float) - yf[fin_a]) ** 2))
    return res


def best_prob_threshold(y_true_bin: np.ndarray, prob: np.ndarray) -> float:
    m = np.isfinite(y_true_bin) & np.isfinite(prob)
    if m.sum() == 0 or int(np.sum(y_true_bin[m] > 0.5)) == 0:
        return 0.5
    best_t, best_c = 0.5, -1.0
    for t in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70):
        pm = prob_metrics(y_true_bin, prob, thr=t)
        c = pm.get("csi")
        if c is not None and c > best_c:
            best_c = c
            best_t = t
    return best_t


def _fit_oof_platt_calibrator(X_df, y_bin: np.ndarray, groups: np.ndarray, lgb_clf_kw: dict, smoke: bool) -> tuple[dict, np.ndarray | None]:
    """Fit 2-parameter Platt calibration (stored as JSON floats) using event/day-grouped OOF predictions."""
    identity = {"a": 1.0, "b": 0.0, "method": "native_binary_logloss"}
    if smoke:
        return identity, None
    uniq_groups = np.unique(groups)
    pos_groups = {g for g in uniq_groups if np.any(y_bin[groups == g] > 0)}
    n_pos = int(np.sum(y_bin > 0))
    n_neg = int(len(y_bin) - n_pos)
    if len(uniq_groups) < 3 or len(pos_groups) < 2 or n_pos < 6 or n_neg < 6:
        return identity, None
    try:
        import lightgbm as lgb
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold

        n_splits = min(5, len(uniq_groups))
        gkf = GroupKFold(n_splits=n_splits)
        oof_raw = np.full(len(y_bin), np.nan, dtype=float)
        oof_kw = dict(lgb_clf_kw)
        oof_kw["n_estimators"] = int(lgb_clf_kw.get("n_estimators", 400))
        for tr_idx, te_idx in gkf.split(X_df, y_bin, groups):
            y_fold = y_bin[tr_idx]
            if int(y_fold.sum()) < 2 or int(len(y_fold) - y_fold.sum()) < 2:
                continue
            f_clf = lgb.LGBMClassifier(**oof_kw)
            f_clf.fit(X_df.iloc[tr_idx], y_fold)
            oof_raw[te_idx] = np.clip(f_clf.booster_.predict(X_df.iloc[te_idx].astype(float)), 0.0, 1.0)

        ok = np.isfinite(oof_raw)
        if int(ok.sum()) < 10 or int(y_bin[ok].sum()) < 3 or int((1 - y_bin[ok]).sum()) < 3:
            return identity, None
        eps = 1e-6
        pc = np.clip(oof_raw[ok], eps, 1.0 - eps)
        logits = np.log(pc / (1.0 - pc))[:, None]
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(logits, y_bin[ok])
        a = float(lr.coef_[0][0])
        b = float(lr.intercept_[0])
        if not (math.isfinite(a) and math.isfinite(b) and a > 0.05):
            return identity, oof_raw
        cand_cal = {"a": round(a, 6), "b": round(b, 6), "method": "oof_group_platt"}
        oof_cal_ok = apply_platt_calibration(oof_raw[ok], cand_cal)
        raw_brier = float(np.mean((oof_raw[ok] - y_bin[ok].astype(float)) ** 2))
        cal_brier = float(np.mean((oof_cal_ok - y_bin[ok].astype(float)) ** 2))
        if cal_brier <= raw_brier + 1e-6:
            oof_full = np.where(ok, apply_platt_calibration(np.nan_to_num(oof_raw, nan=0.5), cand_cal), np.nan)
            return cand_cal, oof_full
        return identity, oof_raw
    except Exception:
        return identity, None


# ---------------------------------------------------------------- Stage 2 architecture & dataset
def build_unet():
    """Return the Stage 2 U-Net class (module level so inference can import the exact same architecture)."""
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, ci, co):
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU(),
                                     nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU())

        def forward(self, x):
            return self.net(x)

    class UNet(nn.Module):
        def __init__(self, cin=28, cout=3, base=32):
            super().__init__()
            b = base
            self.e1 = Block(cin, b); self.e2 = Block(b, 2 * b); self.e3 = Block(2 * b, 4 * b); self.e4 = Block(4 * b, 8 * b)
            self.pool = nn.MaxPool2d(2)
            self.u3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, stride=2); self.d3 = Block(8 * b, 4 * b)
            self.u2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2); self.d2 = Block(4 * b, 2 * b)
            self.u1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2); self.d1 = Block(2 * b, b)
            self.out = nn.Conv2d(b, cout, 1)

        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
            d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
            d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
            d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
            return self.out(d1)

    return UNet


class Stage2Dataset:
    """Top-level dataset class (picklable on Windows spawn DataLoader workers)."""

    def __init__(self, lst: list[dict], goes_arr: dict | None, radar_arr: dict | None, g_mean: np.ndarray, g_std: np.ndarray):
        self.lst = lst
        self.goes_arr = goes_arr
        self.radar_arr = radar_arr
        self.g_mean = g_mean
        self.g_std = g_std

    def __len__(self) -> int:
        return len(self.lst)

    def _get_goes(self, path: Path) -> np.ndarray:
        if self.goes_arr is not None and path in self.goes_arr:
            return self.goes_arr[path]
        return cached_goes(path)

    def _get_radar(self, s: dict, lead: int) -> dict | None:
        p = s["radar"].get(lead)
        if p is None:
            return None
        r = (
            self.radar_arr[(p, s["radar_src"])]
            if (self.radar_arr is not None and (p, s["radar_src"]) in self.radar_arr)
            else cached_radar(p, s["radar_src"])
        )
        return r if is_site_radar_valid(r) else None

    def __getitem__(self, i: int):
        import torch
        s = self.lst[i]
        frames = {o: self._get_goes(s["goes"][o]) for o in HIST_OFFSETS}
        x = normalize_goes_stack(frames, self.g_mean, self.g_std)
        y = np.zeros((3, OUT_H, OUT_W), np.float32)
        m = np.zeros((3, OUT_H, OUT_W), np.float32)
        for ci, (lead, key) in enumerate([(30, "refl"), (60, "refl"), (30, "prate")]):
            r = self._get_radar(s, lead)
            if r is None or key not in r:
                continue
            a = r[key].astype(np.float32)
            ok = np.isfinite(a)
            if key == "refl":
                # cached_radar(v5_) maps covered MRMS clear air to 0.0 dBZ and keeps uncovered/outage
                # regions (and NEXRAD >300 km pixels) as NaN -> train/score only on covered ok pixels.
                y[ci][ok] = np.clip(a[ok], 0, None) / REFL_SCALE
                m[ci][ok] = 1.0
            else:
                y[ci][ok] = np.log1p(np.clip(a[ok], 0, None)) / math.log1p(PRATE_SCALE)
                m[ci][ok] = 1.0
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


def _sample_persistence_refl_grid(s: dict, radar_arr: dict | None) -> np.ndarray:
    """Return resized t0 reflectivity grid in dBZ for wet_mask alignment (NaN where t0 radar is absent/uncovered)."""
    p = s["radar"].get(0)
    if p is None:
        return np.full((OUT_H, OUT_W), np.nan, dtype=np.float32)
    r0 = radar_arr.get((p, s["radar_src"])) if (radar_arr is not None and (p, s["radar_src"]) in radar_arr) else cached_radar(p, s["radar_src"])
    if not is_site_radar_valid(r0) or r0 is None or "refl" not in r0:
        return np.full((OUT_H, OUT_W), np.nan, dtype=np.float32)
    a0 = r0["refl"].astype(np.float32)
    return np.where(np.isfinite(a0), np.clip(a0, 0.0, REFL_MAX_CLIP), np.nan).astype(np.float32)


def evaluate_stage2_model(
    model,
    samples_subset: list[dict],
    goes_arr: dict | None,
    radar_arr: dict | None,
    g_mean: np.ndarray,
    g_std: np.ndarray,
    device,
    batch_size: int = 8,
    workers: int = 0,
    refl_scale: float = REFL_SCALE,
    prate_scale: float = PRATE_SCALE,
):
    """Evaluate a Stage 2 U-Net on a sample list, reporting overall and wet-only metrics."""
    import torch
    from torch.utils.data import DataLoader

    if not samples_subset:
        return {}, None
    dl = DataLoader(Stage2Dataset(samples_subset, goes_arr, radar_arr, g_mean, g_std),
                    batch_size=batch_size, shuffle=False, num_workers=workers)
    use_amp = device.type == "cuda"
    model.eval()
    P = [[] for _ in OUT_CH]
    Y = [[] for _ in OUT_CH]
    P0 = [[] for _ in OUT_CH]
    sample_imgs = None
    finite_all = True
    offset = 0
    with torch.no_grad():
        for x, y, m in dl:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                p = model(x)
            p_np = p.float().cpu().numpy()
            if not np.isfinite(p_np).all():
                finite_all = False
            y_np = y.numpy()
            m_np = m.numpy()
            bsz = y_np.shape[0]
            batch_samples = samples_subset[offset:offset + bsz]
            offset += bsz
            p0_batch = np.stack([_sample_persistence_refl_grid(s, radar_arr) for s in batch_samples], axis=0)
            for ci in range(3):
                ok = m_np[:, ci] > 0
                P[ci].append(p_np[:, ci][ok])
                Y[ci].append(y_np[:, ci][ok])
                if ci < 2:
                    P0[ci].append(p0_batch[ok])
            if sample_imgs is None:
                sample_imgs = (x.float().cpu().numpy()[0], p_np[0], y_np[0], m_np[0])
    res: dict = {"finite": finite_all}
    for ci, name in enumerate(OUT_CH):
        if not P[ci] or sum(len(a) for a in P[ci]) == 0:
            res[name] = {"n_pixels": 0}
            continue
        pp = np.concatenate(P[ci])
        yy = np.concatenate(Y[ci])
        if name.startswith("refl"):
            pp = np.clip(pp * refl_scale, 0.0, REFL_MAX_CLIP)
            yy = np.clip(yy * refl_scale, 0.0, REFL_MAX_CLIP)
            p0_refl = np.concatenate(P0[ci]) if P0[ci] else None
            # Require finite t0 persistence pixel for both overall and wet_only whenever finite t0 pixels exist
            # so model and stage2_persistence_baselines evaluate the exact same pixel domain (e.g. nexrad_gridded).
            paired_p0 = np.isfinite(p0_refl) if p0_refl is not None else np.zeros_like(yy, dtype=bool)
            eval_mask = paired_p0 if paired_p0.any() else np.ones_like(yy, dtype=bool)
            r = reg_metrics(yy[eval_mask], pp[eval_mask])
            r["csi35"] = csi(yy[eval_mask], pp[eval_mask], 35.0)
            r["csi20"] = csi(yy[eval_mask], pp[eval_mask], 20.0)
            if not bool(eval_mask.all()):
                all_t = reg_metrics(yy, pp)
                r["all_target_n_pixels"] = all_t.pop("n", 0)
                r["all_target_mae"] = all_t.get("mae")
                r["all_target_rmse"] = all_t.get("rmse")
                only_unp = ~eval_mask
                unp = reg_metrics(yy[only_unp], pp[only_unp])
                r["unpaired_n_pixels"] = unp.pop("n", 0)
                r["unpaired_mae"] = unp.get("mae")
                r["unpaired_rmse"] = unp.get("rmse")
            wm = paired_p0 & wet_mask(yy, p0_refl, WET_DBZ_THRESHOLD)
            if wm.any():
                wo = reg_metrics(yy[wm], pp[wm])
                wo["csi35"] = csi(yy[wm], pp[wm], 35.0)
                wo["csi20"] = csi(yy[wm], pp[wm], 20.0)
                wo["n_pixels"] = wo.pop("n", 0)
                r["wet_only"] = wo
            else:
                r["wet_only"] = {"n_pixels": 0}
        else:
            pp = np.clip(np.expm1(np.clip(pp, -5.0, 5.0) * math.log1p(prate_scale)), 0.0, None)
            yy = np.clip(np.expm1(yy * math.log1p(prate_scale)), 0.0, None)
            r = reg_metrics(yy, pp)
        r["n_pixels"] = r.pop("n", 0)
        res[name] = r
    return res, sample_imgs


def stage2_persistence_baselines(samples_subset: list[dict], radar_of_fn) -> dict:
    out: dict = {}
    if not samples_subset:
        return out
    for lead, bkey in ((30, "persistence_baseline_refl_p30"), (60, "persistence_baseline_refl_p60")):
        ys, ps = [], []
        for s in samples_subset:
            rt, r0 = radar_of_fn(s, lead), radar_of_fn(s, 0)
            if not is_site_radar_valid(rt) or not is_site_radar_valid(r0) or rt is None or r0 is None:
                continue
            at, a0 = rt["refl"].astype(np.float32), r0["refl"].astype(np.float32)
            ok = np.isfinite(at) & np.isfinite(a0)
            if not ok.any():
                continue
            ys.append(np.clip(at[ok], 0.0, REFL_MAX_CLIP))
            ps.append(np.clip(a0[ok], 0.0, REFL_MAX_CLIP))
        if ys:
            yy, pp = np.concatenate(ys), np.concatenate(ps)
            pb = reg_metrics(yy, pp)
            pb["n_pixels"] = pb.pop("n", 0)
            pb["csi35"] = csi(yy, pp, 35.0)
            pb["csi20"] = csi(yy, pp, 20.0)
            wm = wet_mask(yy, pp, WET_DBZ_THRESHOLD)
            if wm.any():
                pwo = reg_metrics(yy[wm], pp[wm])
                pwo["n_pixels"] = pwo.pop("n", 0)
                pwo["csi35"] = csi(yy[wm], pp[wm], 35.0)
                pwo["csi20"] = csi(yy[wm], pp[wm], 20.0)
                pb["wet_only"] = pwo
            else:
                pb["wet_only"] = {"n_pixels": 0}
            out[bkey] = pb
    ys_pr, ps_pr = [], []
    for s in samples_subset:
        rt, r0 = radar_of_fn(s, 30), radar_of_fn(s, 0)
        if not is_site_radar_valid(rt) or not is_site_radar_valid(r0) or rt is None or r0 is None or "prate" not in rt or "prate" not in r0:
            continue
        at, a0 = rt["prate"].astype(np.float32), r0["prate"].astype(np.float32)
        ok = np.isfinite(at) & np.isfinite(a0)
        if ok.any():
            ys_pr.append(np.clip(at[ok], 0, None))
            ps_pr.append(np.clip(a0[ok], 0, None))
    if ys_pr:
        pr_pb = reg_metrics(np.concatenate(ys_pr), np.concatenate(ps_pr))
        pr_pb["n_pixels"] = pr_pb.pop("n", 0)
        out["persistence_baseline_prate_p30"] = pr_pb
    return out


def stage2_advection_baselines(samples_subset: list[dict], radar_of_fn) -> dict:
    """Evaluate semi-Lagrangian radar advection on the exact same finite pixel domain and wet_only mask as persistence."""
    out: dict = {}
    if not samples_subset:
        return out
    km_y, km_x = radar_km_per_pixel()
    rs, cs = resized_site_box_slices()
    adv_cache: list[tuple[dict, dict | None, dict]] = []
    motion_active = 0
    for s in samples_subset:
        r0 = radar_of_fn(s, 0)
        if not is_site_radar_valid(r0) or r0 is None:
            continue
        r_prev, _prev_off, dt_m = adv.select_advection_prev_radar(
            lambda off, _s=s: radar_of_fn(_s, off), 0, is_site_radar_valid
        )
        adv_fc = adv.forecast_advection_from_radar(
            r0,
            r_prev,
            dt_motion_min=dt_m,
            lag_min=0,
            horizons=(30, 60),
            site_box_slices=(rs, cs),
            km_per_px_y=km_y,
            km_per_px_x=km_x,
            refl_max_clip=REFL_MAX_CLIP,
        )
        spd = (adv_fc.get("motion") or {}).get("speed_kmh")
        if spd is not None and float(spd) > 0.0:
            motion_active += 1
        adv_cache.append((s, r0, adv_fc))

    for lead, bkey in ((30, "advection_baseline_refl_p30"), (60, "advection_baseline_refl_p60")):
        ys, p0s, advs = [], [], []
        for s, r0, adv_fc in adv_cache:
            rt = radar_of_fn(s, lead)
            ag = (adv_fc.get("grids") or {}).get(f"refl_p{lead}")
            if not is_site_radar_valid(rt) or rt is None or r0 is None or ag is None:
                continue
            at = rt["refl"].astype(np.float32)
            a0 = r0["refl"].astype(np.float32)
            ok = np.isfinite(at) & np.isfinite(a0) & np.isfinite(ag)
            if not ok.any():
                continue
            ys.append(np.clip(at[ok], 0.0, REFL_MAX_CLIP))
            p0s.append(np.clip(a0[ok], 0.0, REFL_MAX_CLIP))
            advs.append(np.clip(ag[ok], 0.0, REFL_MAX_CLIP))
        if ys:
            yy, p0, pa = np.concatenate(ys), np.concatenate(p0s), np.concatenate(advs)
            ab = reg_metrics(yy, pa)
            ab["n_pixels"] = ab.pop("n", 0)
            ab["motion_active_samples"] = motion_active
            ab["csi35"] = csi(yy, pa, 35.0)
            ab["csi20"] = csi(yy, pa, 20.0)
            wm = wet_mask(yy, p0, WET_DBZ_THRESHOLD)
            if wm.any():
                awo = reg_metrics(yy[wm], pa[wm])
                awo["n_pixels"] = awo.pop("n", 0)
                awo["csi35"] = csi(yy[wm], pa[wm], 35.0)
                awo["csi20"] = csi(yy[wm], pa[wm], 20.0)
                ab["wet_only"] = awo
            else:
                ab["wet_only"] = {"n_pixels": 0}
            out[bkey] = ab

    ys_pr, advs_pr = [], []
    for s, r0, adv_fc in adv_cache:
        rt = radar_of_fn(s, 30)
        ag_pr = (adv_fc.get("grids") or {}).get("prate_p30")
        if (
            not is_site_radar_valid(rt)
            or rt is None
            or r0 is None
            or ag_pr is None
            or "prate" not in rt
            or "prate" not in r0
        ):
            continue
        at = rt["prate"].astype(np.float32)
        a0 = r0["prate"].astype(np.float32)
        ok = np.isfinite(at) & np.isfinite(a0) & np.isfinite(ag_pr)
        if ok.any():
            ys_pr.append(np.clip(at[ok], 0.0, None))
            advs_pr.append(np.clip(ag_pr[ok], 0.0, None))
    if ys_pr:
        pr_ab = reg_metrics(np.concatenate(ys_pr), np.concatenate(advs_pr))
        pr_ab["n_pixels"] = pr_ab.pop("n", 0)
        out["advection_baseline_prate_p30"] = pr_ab
    return out


# ---------------------------------------------------------------- promotion & safe pruning
def evaluate_stage1_split(bundle: dict, df) -> dict:
    if len(df) == 0:
        return {}
    preds, probs = predict_stage1_df(bundle, df)
    out: dict = {"targets": {}, "exceedance": {}}
    for tgt, pred in preds.items():
        mask = np.isfinite(df[tgt].to_numpy(dtype=float)) & np.isfinite(pred)
        if not mask.any():
            out["targets"][tgt] = {"n": 0}
            continue
        y = df[tgt].to_numpy(dtype=float)[mask]
        p = pred[mask]
        p0_all = _persist_series_for_target(df, tgt)
        p0 = p0_all[mask]
        adv_all = _advect_series_for_target(df, tgt)
        adv_p = adv_all[mask]
        if "refl" in tgt:
            res = full_refl_eval(y, p, p0, advect=adv_p)
        else:
            res = reg_metrics(y, p)
            if np.isfinite(p0).any():
                res["persistence_baseline"] = reg_metrics(y, p0)
            if np.isfinite(adv_p).any():
                res["advection_baseline"] = reg_metrics(y, adv_p)
        out["targets"][tgt] = res
    p0_refl_all = _persist_series_for_target(df, "y_refl_30")
    for pname, tgt, thr_dbz in STAGE1_PROB_SPECS:
        if pname not in probs or tgt not in df.columns:
            continue
        yv = df[tgt].to_numpy(dtype=float)
        ok = np.isfinite(yv)
        if not ok.any():
            continue
        pthr = float(bundle.get("prob_thresholds", {}).get(pname, 0.5))
        p0_bin = np.where(np.isfinite(p0_refl_all[ok]), (p0_refl_all[ok] >= thr_dbz).astype(float), np.nan)
        adv_tgt = _advect_series_for_target(df, tgt)[ok]
        adv_bin = np.where(np.isfinite(adv_tgt), (adv_tgt >= thr_dbz).astype(float), np.nan)
        out["exceedance"][pname] = prob_metrics(
            (yv[ok] >= thr_dbz).astype(float),
            probs[pname][ok],
            thr=pthr,
            persist_bin=p0_bin,
            advect_bin=adv_bin,
        )
    return out


def _composite_s1_rmse(eval_dict: dict) -> float | None:
    vals = []
    for tgt in ("y_refl_30", "y_refl_60"):
        v = (eval_dict.get("targets", {}).get(tgt) or {}).get("rmse")
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def _composite_s1_persistence_rmse(eval_dict: dict) -> float | None:
    vals = []
    for tgt in ("y_refl_30", "y_refl_60"):
        pb = ((eval_dict.get("targets", {}).get(tgt) or {}).get("persistence_baseline")) or {}
        v = pb.get("rmse")
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def _composite_s1_advection_rmse(eval_dict: dict) -> float | None:
    vals = []
    for tgt in ("y_refl_30", "y_refl_60"):
        ab = ((eval_dict.get("targets", {}).get(tgt) or {}).get("advection_baseline")) or {}
        v = ab.get("rmse")
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


STAGE2_BOOTSTRAP_MAX_RMSE = 12.0
STAGE2_BOOTSTRAP_PERSIST_FACTOR = 1.35
STAGE2_BOOTSTRAP_PERSIST_MARGIN = 4.5


def decide_promotion(
    *,
    smoke: bool,
    no_promote: bool,
    force_promote: bool,
    cand_s1_bundle: dict,
    cand_s2_metrics: dict,
    eval_df,
    eval_samples: list[dict],
    goes_arr: dict,
    radar_arr: dict,
    device,
    workers: int,
    active_info: dict,
    eval_groups: list[str] | None = None,
    eval_split: str = "benchmark",
) -> dict:
    """Compare staged candidate models against incumbent production models on the exact same split."""
    if smoke:
        return {"promoted": False, "reason": "smoke_test_never_promotes"}
    if no_promote:
        return {"promoted": False, "reason": "no_promote_flag"}
    if not cand_s1_bundle.get("models"):
        return {"promoted": False, "reason": "sanity_failed_no_stage1_models"}
    if not cand_s2_metrics.get("finite", True):
        return {"promoted": False, "reason": "sanity_failed_stage2_non_finite"}

    def _eval_radar_of(s: dict, lead: int) -> dict | None:
        p = s["radar"].get(lead)
        if p is None:
            return None
        r = radar_arr.get((p, s["radar_src"])) if radar_arr is not None else cached_radar(p, s["radar_src"])
        return r if is_site_radar_valid(r) else None

    cand_s1_eval = evaluate_stage1_split(cand_s1_bundle, eval_df) if len(eval_df) else {}
    cand_s1_rmse = _composite_s1_rmse(cand_s1_eval)
    persist_s1_rmse = _composite_s1_persistence_rmse(cand_s1_eval)
    advect_s1_rmse = _composite_s1_advection_rmse(cand_s1_eval)
    cand_s2_rmse = (cand_s2_metrics.get("refl_p30") or {}).get("rmse")
    s2_pers_eval = stage2_persistence_baselines(eval_samples, _eval_radar_of) if eval_samples else {}
    persist_s2_rmse = (s2_pers_eval.get("persistence_baseline_refl_p30") or {}).get("rmse")
    s2_adv_eval = stage2_advection_baselines(eval_samples, _eval_radar_of) if eval_samples else {}
    advect_s2_rmse = (s2_adv_eval.get("advection_baseline_refl_p30") or {}).get("rmse")

    if force_promote:
        return {
            "promoted": True,
            "reason": "force_promote",
            "persistence_stage1_refl_rmse": persist_s1_rmse,
            "advection_stage1_refl_rmse": advect_s1_rmse,
            "candidate_stage1_refl_rmse": cand_s1_rmse,
            "persistence_stage2_refl_p30_rmse": persist_s2_rmse,
            "advection_stage2_refl_p30_rmse": advect_s2_rmse,
            "candidate_stage2_refl_p30_rmse": cand_s2_rmse,
        }

    if eval_samples and (
        cand_s1_rmse is None
        or not math.isfinite(float(cand_s1_rmse))
        or cand_s2_rmse is None
        or not math.isfinite(float(cand_s2_rmse))
    ):
        return {
            "promoted": False,
            "reason": "sanity_failed_missing_candidate_metrics",
            "persistence_stage1_refl_rmse": persist_s1_rmse,
            "advection_stage1_refl_rmse": advect_s1_rmse,
            "candidate_stage1_refl_rmse": cand_s1_rmse,
            "persistence_stage2_refl_p30_rmse": persist_s2_rmse,
            "advection_stage2_refl_p30_rmse": advect_s2_rmse,
            "candidate_stage2_refl_p30_rmse": cand_s2_rmse,
        }

    inc_s1_dir: Path = active_info["stage1_dir"]
    inc_s2_best: Path = active_info["stage2_best"]
    if not inc_s1_dir.is_dir() or not inc_s2_best.is_file():
        return {
            "promoted": True,
            "reason": "initial_promotion_no_incumbent",
            "persistence_stage1_refl_rmse": persist_s1_rmse,
            "advection_stage1_refl_rmse": advect_s1_rmse,
            "candidate_stage1_refl_rmse": cand_s1_rmse,
            "persistence_stage2_refl_p30_rmse": persist_s2_rmse,
            "advection_stage2_refl_p30_rmse": advect_s2_rmse,
            "candidate_stage2_refl_p30_rmse": cand_s2_rmse,
        }

    if not eval_samples:
        return {
            "promoted": False,
            "reason": "no_holdout_samples_require_force_promote",
            "persistence_stage1_refl_rmse": persist_s1_rmse,
            "advection_stage1_refl_rmse": advect_s1_rmse,
            "candidate_stage1_refl_rmse": cand_s1_rmse,
            "persistence_stage2_refl_p30_rmse": persist_s2_rmse,
            "advection_stage2_refl_p30_rmse": advect_s2_rmse,
            "candidate_stage2_refl_p30_rmse": cand_s2_rmse,
        }

    # Check whether incumbent has clean out-of-sample provenance on the evaluation groups
    eval_group_set = set(eval_groups or {s["group"] for s in eval_samples})
    inc_train = set(active_info.get("train_groups") or [])
    inc_val = set(active_info.get("val_groups") or [])
    inc_used = (inc_train | inc_val) if eval_split == "benchmark" else inc_train
    leaked_groups = sorted(eval_group_set & inc_used)
    bootstrap_reason: str | None = None
    if active_info.get("source") != "current.json" or not active_info.get("has_split_provenance"):
        bootstrap_reason = "legacy_incumbent_without_split_provenance"
    elif leaked_groups:
        bootstrap_reason = f"incumbent_in_sample_on_eval_groups:{','.join(leaked_groups)}"

    # Evaluate incumbent Stage 1 & Stage 2 on the identical evaluation split (logged even during bootstrap)
    inc_s1_rmse = None
    inc_s2_rmse = None
    compat_notes = []
    try:
        inc_bundle = load_stage1_bundle(inc_s1_dir)
        inc_eval_df = prepare_df_for_stage1_bundle(inc_bundle, eval_df)
        absent = check_stage1_schema(inc_bundle, inc_eval_df.columns)
        if absent:
            compat_notes.append(f"incumbent_stage1_schema_incompatible:{len(absent)}")
        else:
            if inc_eval_df is not eval_df:
                compat_notes.append("incumbent_stage1_evaluated_with_retired_doy_compat")
            inc_s1_eval = evaluate_stage1_split(inc_bundle, inc_eval_df)
            inc_s1_rmse = _composite_s1_rmse(inc_s1_eval)
    except Exception as exc:
        compat_notes.append(f"incumbent_stage1_error:{type(exc).__name__}")

    try:
        import torch
        ck = torch.load(inc_s2_best, map_location=device, weights_only=False)
        UNet = build_unet()
        inc_m = UNet().to(device)
        inc_m.load_state_dict(ck["model"])
        inc_g_mean = np.asarray(ck["g_mean"], np.float32)
        inc_g_std = np.asarray(ck["g_std"], np.float32)
        inc_refl_scale = float(ck.get("refl_scale", REFL_SCALE))
        inc_prate_scale = float(ck.get("prate_scale", PRATE_SCALE))
        inc_s2_ev, _ = evaluate_stage2_model(
            inc_m, eval_samples, goes_arr, radar_arr, inc_g_mean, inc_g_std,
            device=device, workers=workers, refl_scale=inc_refl_scale, prate_scale=inc_prate_scale,
        )
        if not inc_s2_ev.get("finite", True):
            compat_notes.append("incumbent_stage2_non_finite")
        else:
            inc_s2_rmse = (inc_s2_ev.get("refl_p30") or {}).get("rmse")
        del inc_m
    except Exception as exc:
        compat_notes.append(f"incumbent_stage2_error:{type(exc).__name__}")

    if bootstrap_reason is not None:
        boot_failures = []
        if persist_s1_rmse is None or not math.isfinite(float(persist_s1_rmse)):
            boot_failures.append("missing_stage1_persistence_baseline_require_force_promote")
        elif cand_s1_rmse > persist_s1_rmse * 1.03 + 0.05:
            boot_failures.append(f"stage1_refl_rmse {cand_s1_rmse:.3f} > persistence {persist_s1_rmse:.3f}")
        if persist_s2_rmse is None or not math.isfinite(float(persist_s2_rmse)):
            boot_failures.append("missing_stage2_persistence_baseline_require_force_promote")
            s2_boot_limit = STAGE2_BOOTSTRAP_MAX_RMSE
        else:
            s2_boot_limit = min(
                STAGE2_BOOTSTRAP_MAX_RMSE,
                float(persist_s2_rmse) * STAGE2_BOOTSTRAP_PERSIST_FACTOR + STAGE2_BOOTSTRAP_PERSIST_MARGIN,
            )
            if cand_s2_rmse > s2_boot_limit:
                boot_failures.append(
                    f"stage2_refl_p30_rmse {cand_s2_rmse:.3f} > bootstrap_limit {s2_boot_limit:.3f} "
                    f"(persistence {persist_s2_rmse:.3f}, ceiling {STAGE2_BOOTSTRAP_MAX_RMSE:.1f})"
                )
        return {
            "promoted": len(boot_failures) == 0,
            "reason": (
                f"bootstrap_promoted:{bootstrap_reason}"
                if not boot_failures
                else f"rejected_bootstrap({bootstrap_reason}): " + "; ".join(boot_failures)
            ),
            "bootstrap_mode": True,
            "bootstrap_trigger": bootstrap_reason,
            "incumbent_run_id": active_info.get("run_id"),
            "incumbent_stage1_refl_rmse": inc_s1_rmse,
            "persistence_stage1_refl_rmse": persist_s1_rmse,
            "advection_stage1_refl_rmse": advect_s1_rmse,
            "candidate_stage1_refl_rmse": cand_s1_rmse,
            "incumbent_stage2_refl_p30_rmse": inc_s2_rmse,
            "persistence_stage2_refl_p30_rmse": persist_s2_rmse,
            "advection_stage2_refl_p30_rmse": advect_s2_rmse,
            "stage2_bootstrap_rmse_limit": round(float(s2_boot_limit), 4),
            "candidate_stage2_refl_p30_rmse": cand_s2_rmse,
            "notes": [*compat_notes, f"incumbent_comparison_bypassed:{bootstrap_reason}"],
        }

    # Strict comparability: when a valid current.json incumbent exists, never silently skip a stage
    if inc_s1_rmse is None or inc_s2_rmse is None:
        why = ",".join(compat_notes) or "missing_incumbent_metric"
        return {
            "promoted": False,
            "reason": f"incumbent_comparison_unavailable_require_force_promote:{why}",
            "incumbent_run_id": active_info.get("run_id"),
            "incumbent_stage1_refl_rmse": inc_s1_rmse,
            "persistence_stage1_refl_rmse": persist_s1_rmse,
            "advection_stage1_refl_rmse": advect_s1_rmse,
            "candidate_stage1_refl_rmse": cand_s1_rmse,
            "incumbent_stage2_refl_p30_rmse": inc_s2_rmse,
            "persistence_stage2_refl_p30_rmse": persist_s2_rmse,
            "advection_stage2_refl_p30_rmse": advect_s2_rmse,
            "candidate_stage2_refl_p30_rmse": cand_s2_rmse,
            "notes": compat_notes,
        }

    # Promotion gate: allow small 3% + 0.05 dBZ statistical tolerance on each stage
    regressions = []
    if cand_s1_rmse > inc_s1_rmse * 1.03 + 0.05:
        regressions.append(f"stage1_refl_rmse {cand_s1_rmse:.3f} > incumbent {inc_s1_rmse:.3f}")
    if cand_s2_rmse > inc_s2_rmse * 1.03 + 0.05:
        regressions.append(f"stage2_refl_p30_rmse {cand_s2_rmse:.3f} > incumbent {inc_s2_rmse:.3f}")

    return {
        "promoted": len(regressions) == 0,
        "reason": "passed_promotion_gate" if not regressions else ("rejected_regression: " + "; ".join(regressions)),
        "bootstrap_mode": False,
        "incumbent_run_id": active_info.get("run_id"),
        "incumbent_stage1_refl_rmse": inc_s1_rmse,
        "persistence_stage1_refl_rmse": persist_s1_rmse,
        "advection_stage1_refl_rmse": advect_s1_rmse,
        "candidate_stage1_refl_rmse": cand_s1_rmse,
        "incumbent_stage2_refl_p30_rmse": inc_s2_rmse,
        "persistence_stage2_refl_p30_rmse": persist_s2_rmse,
        "advection_stage2_refl_p30_rmse": advect_s2_rmse,
        "candidate_stage2_refl_p30_rmse": cand_s2_rmse,
        "notes": compat_notes,
    }


def promote_staged_run(
    run_id: str,
    run_dir: Path,
    prev_run_id: str | None,
    *,
    split_info: dict | None = None,
    summary_obj: dict | None = None,
    ckpt_root: Path | None = None,
) -> dict:
    """Atomically switch checkpoints/current.json FIRST, then best-effort mirror legacy directories."""
    base = ckpt_root or CKPT
    ptr_path = base / "current.json"
    active_summ_path = base / "active_summary.json"
    s1_src = run_dir / "stage1_lgbm"
    s2_src = run_dir / "stage2_unet"
    s1_legacy = base / "stage1_lgbm"
    s2_legacy = base / "stage2_unet"
    sp = split_info or {}

    # Preserve pre-current.json legacy weights on first bootstrap promotion so rollback never loses them.
    # Require an explicit `_backup_complete.json` marker so an interrupted partial copy is retried cleanly,
    # while preserving complete pre-PR-#7 backups by backfilling the marker rather than overwriting them.
    legacy_backup_rel: str | None = None
    need_s1_b = s1_legacy.is_dir() and any(p.is_file() for p in s1_legacy.iterdir())
    need_s2_b = (s2_legacy / "best.pt").is_file()
    if prev_run_id is None and not ptr_path.is_file() and (need_s1_b or need_s2_b):
        backup_dir = base / "legacy_pre_promotion_backup"
        backup_marker = backup_dir / "_backup_complete.json"
        has_pre_marker_complete = (
            backup_dir.is_dir()
            and ((not need_s1_b) or (
                (backup_dir / "stage1_lgbm" / "feature_columns.json").is_file()
                and any((backup_dir / "stage1_lgbm").glob("y_*.txt"))
            ))
            and ((not need_s2_b) or (backup_dir / "stage2_unet" / "best.pt").is_file())
        )
        if backup_marker.is_file() and any(
            p.is_file() and p.name != "_backup_complete.json" for p in backup_dir.rglob("*")
        ):
            legacy_backup_rel = backup_dir.name
        elif has_pre_marker_complete:
            try:
                existing_files = sorted(
                    p.relative_to(backup_dir).as_posix()
                    for p in backup_dir.rglob("*")
                    if p.is_file() and p.name != "_backup_complete.json"
                )
                atomic_write_json(
                    backup_marker,
                    {
                        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                        "run_id": run_id,
                        "backfilled_marker": True,
                        "files": existing_files,
                    },
                )
            except OSError:
                pass
            legacy_backup_rel = backup_dir.name
        else:
            backup_errors: list[str] = []
            copied_files: list[str] = []
            try:
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
                for sub_name, leg_dir in (("stage1_lgbm", s1_legacy), ("stage2_unet", s2_legacy)):
                    if leg_dir.is_dir():
                        src_files = [lf for lf in leg_dir.iterdir() if lf.is_file()]
                        if src_files:
                            dst_sub = backup_dir / sub_name
                            dst_sub.mkdir(parents=True, exist_ok=True)
                            for lf in src_files:
                                err = _best_effort_atomic_copy(lf, dst_sub / lf.name)
                                if err:
                                    backup_errors.append(f"{sub_name}/{err}")
                                else:
                                    copied_files.append(f"{sub_name}/{lf.name}")
                if (base / "latest_summary.json").is_file():
                    err = _best_effort_atomic_copy(base / "latest_summary.json", backup_dir / "latest_summary.json")
                    if err:
                        backup_errors.append(f"summary/{err}")
                    else:
                        copied_files.append("latest_summary.json")
                if not backup_errors and copied_files:
                    atomic_write_json(
                        backup_marker,
                        {
                            "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                            "run_id": run_id,
                            "files": sorted(copied_files),
                        },
                    )
                    legacy_backup_rel = backup_dir.name
            except OSError as exc:
                backup_errors.append(str(exc))
                try:
                    backup_marker.unlink(missing_ok=True)
                except OSError:
                    pass

    ptr = {
        "run_id": run_id,
        "previous_run_id": prev_run_id if prev_run_id != run_id else None,
        "promoted_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "stage1_dir": f"runs/{run_id}/stage1_lgbm",
        "stage2_best": f"runs/{run_id}/stage2_unet/best.pt",
        "summary": f"runs/{run_id}/summary.json",
        "train_groups": list(sp.get("train_groups") or []),
        "val_groups": list(sp.get("val_groups") or []),
        "benchmark_groups": list(sp.get("benchmark_groups") or []),
    }
    if legacy_backup_rel:
        ptr["legacy_backup_dir"] = legacy_backup_rel
    if summary_obj is not None:
        atomic_write_json(run_dir / "summary.json", summary_obj, default=float)

    # 1. Flip current.json and active_summary.json FIRST (staged run_dir is already complete and immutable)
    atomic_write_json(ptr_path, ptr)
    if summary_obj is not None:
        atomic_write_json(active_summ_path, summary_obj, default=float)
    elif (run_dir / "summary.json").is_file():
        _best_effort_atomic_copy(run_dir / "summary.json", active_summ_path)

    # 2. Mirror into legacy compatibility directories best-effort (boosters before schema_meta.json)
    mirror_warnings: list[str] = []
    s1_legacy.mkdir(parents=True, exist_ok=True)
    s2_legacy.mkdir(parents=True, exist_ok=True)
    if s1_src.is_dir():
        txt_files = sorted(f for f in s1_src.iterdir() if f.is_file() and f.suffix == ".txt")
        other_files = sorted(
            (f for f in s1_src.iterdir() if f.is_file() and f.suffix != ".txt"),
            key=lambda p: (p.name == "feature_columns.json", p.name == "schema_meta.json", p.name),
        )
        for f in [*txt_files, *other_files]:
            err = _best_effort_atomic_copy(f, s1_legacy / f.name)
            if err:
                mirror_warnings.append(f"stage1_lgbm/{err}")
        expected_txt = {f.name for f in txt_files}
        for old_txt in s1_legacy.glob("*.txt"):
            if old_txt.name not in expected_txt:
                try:
                    old_txt.unlink(missing_ok=True)
                except OSError:
                    pass
    for name in ("best.pt", "last.pt", "latest_metrics.json", "val_sample.png"):
        src_f = s2_src / name
        if src_f.is_file():
            err = _best_effort_atomic_copy(src_f, s2_legacy / name)
            if err:
                mirror_warnings.append(f"stage2_unet/{err}")
    if mirror_warnings:
        log(f"WARNING: legacy checkpoint mirror had lock/copy warnings (current.json is active): {mirror_warnings}")
        ptr["mirror_warnings"] = mirror_warnings
    return ptr


def prune_run_dirs(ckpt_root: Path, keep_full: int = 5, keep_smoke: int = 2) -> list[str]:
    """Prune old checkpoints/runs/* directories while NEVER deleting active or rollback targets."""
    runs_root = ckpt_root / "runs"
    if not runs_root.is_dir():
        return []
    protected: set[str] = set()
    ptr_file = ckpt_root / "current.json"
    if ptr_file.is_file():
        try:
            ptr = json.loads(ptr_file.read_text(encoding="utf-8"))
            for k in ("run_id", "previous_run_id"):
                if ptr.get(k):
                    protected.add(str(ptr[k]))
        except Exception:
            pass

    all_dirs = sorted([p for p in runs_root.iterdir() if p.is_dir()], key=lambda p: p.name)
    smoke_dirs = [p for p in all_dirs if p.name.endswith("_smoke")]
    full_dirs = [p for p in all_dirs if not p.name.endswith("_smoke")]

    removed: list[str] = []
    for old in [*smoke_dirs[:-keep_smoke], *full_dirs[:-keep_full]]:
        if old.name in protected:
            continue
        shutil.rmtree(old, ignore_errors=True)
        removed.append(old.name)
    return removed


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-promote", action="store_true", help="promote staged checkpoints regardless of incumbent score")
    ap.add_argument("--no-promote", action="store_true", help="stage checkpoints under runs/<run_id>/ without promoting")
    ap.add_argument("--reseed-benchmark", action="store_true", help="explicitly re-select and overwrite checkpoints/benchmark_groups.json")
    ap.add_argument("--goes-ram-frames", type=int, default=None,
                    help=f"override bounded GOES RAM LRU frame cap (default: {cfg.GOES_RAM_CACHE_FRAMES}; 0 = pure SSD)")
    ap.add_argument("--quiet-stride", type=int, default=None,
                    help="optional stride >=1 to downsample completely quiet clear-air training samples (val/benchmark untouched)")
    args = ap.parse_args()

    smoke = args.smoke_test
    set_seed(args.seed)
    t_start = time.time()
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if smoke else "")
    run_dir = CKPT / "runs" / run_id
    s1_dir = run_dir / "stage1_lgbm"
    s2_dir = run_dir / "stage2_unet"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    root = data_root()
    active_before = resolve_active_checkpoints(CKPT)
    log(f"data root: {root}  run_id={run_id}  smoke={smoke}  seed={args.seed}  incumbent={active_before.get('run_id') or active_before.get('source')}")

    groups = discover(root)
    samples, counts = build_samples(groups, smoke)
    if not samples:
        raise SystemExit("no paired GOES/radar samples found")
    if smoke:
        # small subset: keep up to 160 samples spread across groups
        by_g: dict[str, list] = {}
        for s in samples:
            by_g.setdefault(s["group"], []).append(s)
        sub = []
        per = max(20, 240 // max(1, len(by_g)))
        for _n, lst in by_g.items():
            idx = np.linspace(0, len(lst) - 1, min(per, len(lst))).astype(int)
            sub.extend(lst[i] for i in idx)
        samples = sorted(sub, key=lambda s: (s["group"], s["t"]))
        log(f"smoke subset: {len(samples)} samples")

    # ---- load radar frames first (compact scalars + 232x368 grids) so target validity, splitting,
    #      and quiet-period training downsampling run before warming GOES frames on local SSD
    radar_paths = {(p, s["radar_src"]) for s in samples for p in s["radar"].values() if p is not None}
    t0 = time.time()
    rp = list(radar_paths)
    with ThreadPoolExecutor(8) as ex:
        radar_arr = dict(zip(rp, ex.map(lambda x: cached_radar(*x), rp)))
    touch_train_lock()

    def _has_valid_target(s: dict) -> bool:
        for lead in (30, 60):
            p = s["radar"].get(lead)
            if p is not None and is_site_radar_valid(radar_arr.get((p, s["radar_src"]))):
                return True
        return False

    before_valid = len(samples)
    samples = [s for s in samples if _has_valid_target(s)]
    if len(samples) < before_valid:
        log(f"dropped {before_valid - len(samples)} sample(s) lacking valid target radar coverage ({len(samples)} remain)")
    if not samples:
        raise SystemExit("no paired GOES/radar samples with valid target radar coverage found")

    train_s, val_s, bench_s, split_note, split_kind = split_samples(
        samples,
        radar_arr=radar_arr,
        ckpt_dir=CKPT,
        persist_benchmark=not smoke,
        reseed_benchmark=args.reseed_benchmark and not smoke,
    )
    eff_quiet_stride = (
        max(1, int(args.quiet_stride))
        if args.quiet_stride is not None
        else (
            cfg.QUIET_TRAIN_STRIDE
            if (not smoke and cfg.QUIET_DOWNSAMPLE_AFTER_SAMPLES > 0 and len(train_s) > cfg.QUIET_DOWNSAMPLE_AFTER_SAMPLES)
            else 1
        )
    )
    train_s, quiet_ds_info = downsample_quiet_train_samples(train_s, radar_arr, stride=eff_quiet_stride)
    if quiet_ds_info["applied"]:
        log(
            f"quiet-period downsampling (stride={quiet_ds_info['stride']}): "
            f"train {quiet_ds_info['before']} -> {quiet_ds_info['after']} "
            f"(dropped {quiet_ds_info['quiet_dropped']} clear-air rows; preserved {quiet_ds_info['active_preserved']} active rows)"
        )
    log(split_note + f" | train={len(train_s)} val={len(val_s)} benchmark={len(bench_s)}")

    # ---- warm resized GOES frames onto local SSD via bounded-RAM LazyGoesFrameStore (R10: caps RAM at O(max_ram_frames))
    active_samples = [*train_s, *val_s, *bench_s]
    goes_paths = sorted({p for s in active_samples for p in s["goes"].values()})
    goes_arr = LazyGoesFrameStore(goes_paths, max_ram_frames=args.goes_ram_frames)
    goes_arr.warm_ssd(workers=8)
    log(
        f"prepared {len(goes_arr)} GOES (SSD-backed LRU cap={goes_arr.max_ram_frames}) "
        f"+ {len(radar_arr)} radar frames in {time.time() - t0:.1f}s"
    )
    touch_train_lock()

    # Load shared live surface/local observations ONCE instead of reloading per live day over SMB
    surf_cache: dict[str, tuple] = {}
    shared_live_data: tuple | None = None
    for g in groups:
        if g.kind == "live":
            if shared_live_data is None:
                shared_live_data = (load_surface(g.surface_files), load_local(g.local_files))
            surf_cache[g.name] = shared_live_data
        else:
            surf_cache[g.name] = (load_surface(g.surface_files), load_local(g.local_files))

    def radar_of(s, lead):
        p = s["radar"].get(lead)
        if p is None:
            return None
        r = radar_arr.get((p, s["radar_src"]))
        return r if is_site_radar_valid(r) else None

    # ======================= Stage 1: LightGBM =======================
    import lightgbm as lgb
    import pandas as pd

    def featurize(lst, *, simulate_lag10_prob: float = 0.0, lag10_only: bool = False, rng=None):
        return featurize_samples(
            lst,
            goes_arr,
            radar_arr,
            surf_cache,
            simulate_lag10_prob=simulate_lag10_prob,
            lag10_only=lag10_only,
            rng=rng,
        )

    t0 = time.time()
    lag_rng = np.random.default_rng(args.seed)
    df_tr = featurize(train_s, simulate_lag10_prob=TRAIN_RADAR_LAG10_PROB, rng=lag_rng)
    df_va = featurize(val_s)
    df_bm = featurize(bench_s)
    df_bm_lag10 = featurize(bench_s, lag10_only=True) if bench_s else df_bm
    feat_cols = list(STAGE1_FEATURE_COLUMNS)
    direct_feat_cols = list(STAGE1_DIRECT_FEATURE_COLUMNS)
    schema_hash = stage1_schema_hash(feat_cols)

    stage1_target_mode = "advection_residual"
    stage1: dict = {
        "features": len(feat_cols),
        "direct_features": len(direct_feat_cols),
        "schema_hash": schema_hash,
        "target_mode": stage1_target_mode,
        "train_radar_lag_simulation": {
            "lag10_prob": TRAIN_RADAR_LAG10_PROB,
            "lag0_rows": int((df_tr["_radar_lag_min"] == 0.0).sum()) if len(df_tr) else 0,
            "lag10_rows": int((df_tr["_radar_lag_min"] == 10.0).sum()) if len(df_tr) else 0,
            "no_radar_rows": int(df_tr["_radar_lag_min"].isna().sum()) if len(df_tr) else 0,
        },
        "targets": {},
        "exceedance_classifiers": {},
    }
    importances: dict = {}
    prob_thresholds: dict[str, float] = {}

    lgb_reg_kw = dict(
        n_estimators=60 if smoke else 600,
        learning_rate=0.05 if smoke else 0.04,
        num_leaves=15 if smoke else 23,
        min_child_samples=5 if smoke else 25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.0 if smoke else 0.1,
        reg_lambda=0.0 if smoke else 1.0,
        random_state=args.seed,
        verbose=-1,
    )

    for tgt in STAGE1_TARGETS:
        anchor_tr_all = _stage1_anchor_series(df_tr, tgt, stage1_target_mode)
        ok_tr_res = np.isfinite(df_tr[tgt].to_numpy(dtype=float)) & np.isfinite(anchor_tr_all)
        tr_res = df_tr.loc[ok_tr_res]
        tr_dir = df_tr[np.isfinite(df_tr[tgt])]
        if len(tr_res) < 10:
            stage1["targets"][tgt] = {"skipped": f"only {len(tr_res)} paired anchor->target training rows"}
            continue

        # 1. Primary residual-over-advection regressor: learns (y - advection_or_persistence_anchor)
        y_tr_delta = tr_res[tgt].to_numpy(dtype=float) - anchor_tr_all[ok_tr_res]
        model = lgb.LGBMRegressor(**lgb_reg_kw)
        if len(df_va):
            anchor_va_all = _stage1_anchor_series(df_va, tgt, stage1_target_mode)
            ok_va_res = np.isfinite(df_va[tgt].to_numpy(dtype=float)) & np.isfinite(anchor_va_all)
            va_res = df_va.loc[ok_va_res]
        else:
            anchor_va_all = np.empty(0, dtype=float)
            ok_va_res = np.zeros(0, dtype=bool)
            va_res = df_va
        fit_kw = {}
        if len(va_res) >= 5 and not smoke:
            fit_kw = {
                "eval_set": [(va_res[feat_cols], va_res[tgt].to_numpy(dtype=float) - anchor_va_all[ok_va_res])],
                "callbacks": [lgb.early_stopping(50, verbose=False)],
            }
        model.fit(tr_res[feat_cols], y_tr_delta, **fit_kw)
        atomic_lgb_save(model.booster_, s1_dir / f"{tgt}.txt")
        importances[tgt] = dict(sorted(zip(feat_cols, map(int, model.feature_importances_)), key=lambda kv: -kv[1])[:25])

        # 2. Satellite + surface direct fallback regressor (used when t0 radar is unavailable/offline)
        if len(tr_dir) >= 10:
            dmodel = lgb.LGBMRegressor(**lgb_reg_kw)
            va_dir = df_va[np.isfinite(df_va[tgt])] if len(df_va) else df_va
            dfit_kw = {}
            if len(va_dir) >= 5 and not smoke:
                dfit_kw = {
                    "eval_set": [(va_dir[direct_feat_cols], va_dir[tgt])],
                    "callbacks": [lgb.early_stopping(50, verbose=False)],
                }
            dmodel.fit(tr_dir[direct_feat_cols], tr_dir[tgt], **dfit_kw)
            atomic_lgb_save(dmodel.booster_, s1_dir / f"direct_{tgt}.txt")

        stage1["targets"][tgt] = {"train_rows": int(len(tr_res)), "val_rows": int(len(va_res)), "benchmark_rows": int(np.isfinite(df_bm[tgt]).sum()) if len(df_bm) else 0}

    # 3. Binary storm-exceedance classifiers: P(>=20 dBZ) and P(>=35 dBZ) at +30/+60 min
    # Unweighted binary log-loss preserves true empirical base rates; grouped OOF Platt scaling
    # refines probability calibration without pickling sklearn objects.
    prob_calibrators: dict[str, dict] = {}
    lgb_clf_kw = dict(
        objective="binary",
        n_estimators=60 if smoke else 400,
        learning_rate=0.05 if smoke else 0.04,
        num_leaves=15 if smoke else 23,
        min_child_samples=5 if smoke else 25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.0 if smoke else 0.1,
        reg_lambda=0.0 if smoke else 1.0,
        random_state=args.seed,
        verbose=-1,
    )
    for pname, tgt, thr_dbz in STAGE1_PROB_SPECS:
        tr_c = df_tr[np.isfinite(df_tr[tgt])]
        y_bin = (tr_c[tgt].to_numpy(dtype=float) >= thr_dbz).astype(int)
        n_pos = int(y_bin.sum())
        n_neg = int(len(y_bin) - n_pos)
        if len(tr_c) < 10 or n_pos < 2 or n_neg < 2:
            stage1["exceedance_classifiers"][pname] = {"skipped": f"insufficient class balance (pos={n_pos}, neg={n_neg})"}
            continue
        cal_info, oof_cal = _fit_oof_platt_calibrator(
            tr_c[feat_cols], y_bin, tr_c["group"].to_numpy(dtype=str), lgb_clf_kw, smoke=smoke
        )
        prob_calibrators[pname] = cal_info

        clf = lgb.LGBMClassifier(**lgb_clf_kw)
        va_c = df_va[np.isfinite(df_va[tgt])] if len(df_va) else df_va
        cfit_kw = {}
        if len(va_c) >= 5 and not smoke:
            yv_bin = (va_c[tgt].to_numpy(dtype=float) >= thr_dbz).astype(int)
            if 0 < int(yv_bin.sum()) < len(yv_bin):
                cfit_kw = {
                    "eval_set": [(va_c[feat_cols], yv_bin)],
                    "callbacks": [lgb.early_stopping(50, verbose=False)],
                }
        clf.fit(tr_c[feat_cols], y_bin, **cfit_kw)
        atomic_lgb_save(clf.booster_, s1_dir / f"{pname}.txt")

        pthr = 0.5
        thr_source = "default"
        if oof_cal is not None and np.isfinite(oof_cal).any():
            pthr = best_prob_threshold(y_bin.astype(float), oof_cal)
            thr_source = "train_group_oof"
        elif len(va_c):
            pv_raw = np.asarray(clf.booster_.predict(va_c[feat_cols].astype(float)), dtype=float)
            pv_cal = apply_platt_calibration(pv_raw, cal_info)
            pthr = best_prob_threshold((va_c[tgt].to_numpy(dtype=float) >= thr_dbz).astype(float), pv_cal)
            thr_source = "val_fallback"
        prob_thresholds[pname] = pthr
        stage1["exceedance_classifiers"][pname] = {
            "target": tgt,
            "threshold_dbz": thr_dbz,
            "train_rows": int(len(tr_c)),
            "train_positives": n_pos,
            "calibration": cal_info,
            "prob_threshold": pthr,
            "prob_threshold_source": thr_source,
        }

    schema_meta = {
        "schema_version": 3,
        "schema_hash": schema_hash,
        "target_mode": stage1_target_mode,
        "clip_min_zero": True,
        "refl_max_clip": REFL_MAX_CLIP,
        "feature_count": len(feat_cols),
        "direct_feature_columns": direct_feat_cols,
        "prob_thresholds": prob_thresholds,
        "prob_calibrators": prob_calibrators,
        "run_id": run_id,
    }
    atomic_write_json(s1_dir / "feature_columns.json", feat_cols)
    atomic_write_json(s1_dir / "direct_feature_columns.json", direct_feat_cols)
    atomic_write_json(s1_dir / "schema_meta.json", schema_meta)
    atomic_write_json(s1_dir / "feature_importances.json", importances)

    # Evaluate staged Stage 1 bundle through the exact shared inference code path
    cand_s1_bundle = load_stage1_bundle(s1_dir)
    va_s1_eval = evaluate_stage1_split(cand_s1_bundle, df_va)
    bm_s1_eval = evaluate_stage1_split(cand_s1_bundle, df_bm)
    if len(df_bm_lag10) and np.isfinite(df_bm_lag10["_radar_lag_min"].to_numpy(dtype=float)).any():
        stage1["lag10_benchmark"] = evaluate_stage1_split(cand_s1_bundle, df_bm_lag10)

    for tgt in STAGE1_TARGETS:
        if tgt not in cand_s1_bundle["models"]:
            continue
        res = dict(stage1["targets"].get(tgt, {}))
        if tgt in va_s1_eval.get("targets", {}):
            res.update(va_s1_eval["targets"][tgt])
            y_va = df_va[tgt].to_numpy(dtype=float)
            fin_va = np.isfinite(y_va)
            if fin_va.any():
                clim = np.full(int(fin_va.sum()), float(df_tr[tgt].dropna().mean()))
                res["train_mean_baseline"] = reg_metrics(y_va[fin_va], clim)
        if tgt in bm_s1_eval.get("targets", {}):
            res["benchmark"] = bm_s1_eval["targets"][tgt]
        stage1["targets"][tgt] = res
        log(f"stage1 {tgt}: {json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)})}")

    for pname, _tgt, _thr in STAGE1_PROB_SPECS:
        if pname not in cand_s1_bundle["prob_models"]:
            continue
        info = dict(stage1["exceedance_classifiers"].get(pname, {}))
        if pname in va_s1_eval.get("exceedance", {}):
            info["val"] = va_s1_eval["exceedance"][pname]
        if pname in bm_s1_eval.get("exceedance", {}):
            info["benchmark"] = bm_s1_eval["exceedance"][pname]
        stage1["exceedance_classifiers"][pname] = info

    stage1["elapsed_s"] = round(time.time() - t0, 1)
    stage1["model_dir"] = str(s1_dir)
    atomic_write_json(s1_dir / "metrics.json", stage1)
    touch_train_lock()

    # ======================= Stage 2: U-Net =======================
    import torch
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"stage2 device: {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    # deterministic streaming normalisation stats sampled evenly across training GOES frames
    tr_goes = sorted({p for s in train_s for p in s["goes"].values()})
    if len(tr_goes) > 400:
        idx = np.linspace(0, len(tr_goes) - 1, 400, dtype=int)
        tr_goes = [tr_goes[i] for i in idx]
    g_mean, g_std = compute_goes_norm_stats(tr_goes, goes_arr)

    UNet = build_unet()

    def masked_loss(pred, y, m):
        # reflectivity channels: weighted MSE emphasising strong echoes; precip: L1 in log space
        w = m * (1.0 + 4.0 * (y > WET_DBZ_THRESHOLD / REFL_SCALE).float())
        se = ((pred[:, :2] - y[:, :2]) ** 2 * w[:, :2]).sum() / w[:, :2].sum().clamp(min=1.0)
        l1 = ((pred[:, 2:] - y[:, 2:]).abs() * m[:, 2:]).sum() / m[:, 2:].sum().clamp(min=1.0)
        return se + 0.5 * l1

    epochs = args.epochs if args.epochs else (2 if smoke else 12)
    batch = 8
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    model = UNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl_tr = DataLoader(
        Stage2Dataset(train_s, goes_arr, radar_arr, g_mean, g_std),
        batch_size=batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        generator=gen,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl_tr)))
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = []
    best_score = float("inf")
    best_path = s2_dir / "best.pt"
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for x, y, m in dl_tr:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True); m = m.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                p = model(x)
            loss = masked_loss(p.float(), y, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += float(loss.detach()); nb += 1
        vm, _ = evaluate_stage2_model(
            model, val_s, goes_arr, radar_arr, g_mean, g_std, device=device, batch_size=batch, workers=args.workers
        ) if val_s else ({}, None)
        score = (vm.get("refl_p30") or {}).get("rmse")
        if score is None:
            score = tot / max(nb, 1)
        history.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_refl_p30_rmse": (vm.get("refl_p30") or {}).get("rmse")})
        log(f"stage2 epoch {ep}/{epochs} train_loss={tot / max(nb, 1):.4f} val_refl_p30_rmse={(vm.get('refl_p30') or {}).get('rmse')}")
        ck = {
            "model": model.state_dict(),
            "epoch": ep,
            "seed": args.seed,
            "g_mean": g_mean,
            "g_std": g_std,
            "out_channels": OUT_CH,
            "input": "4 GOES frames (t-30,-20,-10,0) x 7 bands, resized to (232,368)",
            "refl_scale": REFL_SCALE,
            "prate_scale": PRATE_SCALE,
            "run_id": run_id,
        }
        atomic_torch_save(ck, s2_dir / "last.pt")
        if math.isfinite(float(score)) and score < best_score:
            best_score = float(score)
            atomic_torch_save(ck, best_path)
        touch_train_lock()

    best_epoch = epochs
    if not best_path.is_file() and (s2_dir / "last.pt").is_file():
        atomic_copy(s2_dir / "last.pt", best_path)
    if best_path.exists():
        best_ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ck["model"])
        best_epoch = int(best_ck.get("epoch", epochs))

    val_metrics, sample_imgs = evaluate_stage2_model(
        model, val_s, goes_arr, radar_arr, g_mean, g_std, device=device, batch_size=batch, workers=args.workers
    ) if val_s else ({}, None)
    bench_metrics, bench_imgs = evaluate_stage2_model(
        model, bench_s, goes_arr, radar_arr, g_mean, g_std, device=device, batch_size=batch, workers=args.workers
    ) if bench_s else ({}, None)
    if sample_imgs is None:
        sample_imgs = bench_imgs

    peak_vram = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    stage2: dict = {
        "device": str(device),
        "params": n_params,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "seed": args.seed,
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "benchmark_samples": len(bench_s),
        "history": history,
        "val_metrics": val_metrics,
        "benchmark_metrics": bench_metrics,
        "best_checkpoint": str(best_path),
        "peak_vram_mib": peak_vram,
        "elapsed_s": round(time.time() - t0, 1),
        "amp": "bfloat16" if use_amp else "off",
    }
    stage2.update(stage2_persistence_baselines(val_s, radar_of))
    stage2.update(stage2_advection_baselines(val_s, radar_of))
    if bench_s:
        stage2["benchmark_persistence"] = stage2_persistence_baselines(bench_s, radar_of)
        stage2["benchmark_advection"] = stage2_advection_baselines(bench_s, radar_of)

    if sample_imgs is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            x0, p0, y0, m0 = sample_imgs
            fig, ax = plt.subplots(2, 3, figsize=(15, 7))
            ir = x0[3 * 7 + 4] * g_std[4] + g_mean[4]
            ax[0, 0].imshow(ir, cmap="gray_r"); ax[0, 0].set_title("GOES C13 at t0 (K)")
            for k, (ci, title) in enumerate([(0, "+30 min reflectivity"), (1, "+60 min reflectivity")]):
                yt = np.where(m0[ci] > 0, y0[ci] * REFL_SCALE, np.nan)
                ax[0, 1 + k].imshow(yt, cmap="turbo", vmin=0, vmax=70); ax[0, 1 + k].set_title("target " + title)
                ax[1, 1 + k].imshow(np.clip(p0[ci], 0, None) * REFL_SCALE, cmap="turbo", vmin=0, vmax=70); ax[1, 1 + k].set_title("U-Net " + title)
            ax[1, 0].imshow(np.clip(p0[2], 0, None), cmap="viridis"); ax[1, 0].set_title("U-Net +30 min precip rate (log-scaled)")
            for a in ax.ravel():
                a.axis("off")
            fig.suptitle(f"stage2 validation sample | run {run_id}")
            fig.tight_layout()
            fig.savefig(s2_dir / "val_sample.png", dpi=90)
            plt.close(fig)
        except Exception as e:
            log(f"val_sample.png failed: {e!r}")

    atomic_write_json(s2_dir / "latest_metrics.json", stage2, default=float)
    atomic_copy(s2_dir / "latest_metrics.json", run_dir / "stage2_metrics.json")
    atomic_copy(s1_dir / "metrics.json", run_dir / "stage1_metrics.json")

    # ======================= promotion gate =======================
    split_info = {
        "kind": split_kind,
        "note": split_note,
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "benchmark_samples": len(bench_s),
        "train_groups": sorted({s["group"] for s in train_s}),
        "val_groups": sorted({s["group"] for s in val_s}),
        "benchmark_groups": sorted({s["group"] for s in bench_s}),
        "quiet_downsampling": quiet_ds_info,
    }
    eval_split_name = "benchmark" if bench_s else "val"
    eval_samples = bench_s if bench_s else val_s
    eval_df = df_bm if len(bench_s) else df_va
    eval_cand_s2 = bench_metrics if bench_s else val_metrics
    eval_group_names = split_info["benchmark_groups"] if bench_s else split_info["val_groups"]
    promotion = decide_promotion(
        smoke=smoke,
        no_promote=args.no_promote,
        force_promote=args.force_promote,
        cand_s1_bundle=cand_s1_bundle,
        cand_s2_metrics=eval_cand_s2,
        eval_df=eval_df,
        eval_samples=eval_samples,
        goes_arr=goes_arr,
        radar_arr=radar_arr,
        device=device,
        workers=args.workers,
        active_info=active_before,
        eval_groups=eval_group_names,
        eval_split=eval_split_name,
    )
    promotion["eval_split"] = eval_split_name

    goes_store_telemetry = {
        "unique_frames": len(goes_arr),
        "max_ram_frames": goes_arr.max_ram_frames,
        "resident_frames_peak": goes_arr.resident_frames,
        "lru_hits": goes_arr.hits,
        "lru_misses": goes_arr.misses,
    }
    goes_arr.clear_ram()

    del model, opt, dl_tr
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_cleanup = None
    if not smoke:
        protected_cache_files = (
            goes_arr.active_cache_filenames()
            | {radar_cache_key_for(p, src)[0].name for p, src in radar_paths}
        )
        cache_cleanup = prune_stale_frame_cache(
            FRAME_CACHE,
            max_age_days=cfg.FRAME_CACHE_MAX_AGE_DAYS if cfg.FRAME_CACHE_MAX_AGE_DAYS > 0 else None,
            max_cache_gib=cfg.FRAME_CACHE_MAX_GIB if cfg.FRAME_CACHE_MAX_GIB > 0 else None,
            protected_files=protected_cache_files,
        )
        if cache_cleanup["files_removed"] > 0:
            log(f"pruned stale frame-cache files: {cache_cleanup}")

    will_promote = bool(promotion.get("promoted"))
    if will_promote:
        expected_active = {
            "run_id": run_id,
            "source": "current.json",
            "stage1_dir": str(s1_dir),
            "stage2_best": str(best_path),
        }
    else:
        expected_active = {
            "run_id": active_before.get("run_id"),
            "source": active_before.get("source"),
            "stage1_dir": str(active_before.get("stage1_dir")),
            "stage2_best": str(active_before.get("stage2_best")),
        }

    summary = {
        "timestamp_local": dt.datetime.now().isoformat(timespec="seconds"),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "smoke_test": smoke,
        "is_active_production": will_promote,
        "seed": args.seed,
        "data_root": str(root),
        "groups": counts,
        "samples_used": len(samples),
        "split": split_info,
        "goes_frame_store": goes_store_telemetry,
        "stage1_lgbm": stage1,
        "stage2_unet": stage2,
        "promotion": promotion,
        "active_checkpoints": expected_active,
        "best_checkpoints": {
            "stage1": [str(p) for p in sorted(s1_dir.glob("y_*.txt"))],
            "stage2": str(best_path),
        },
        "frame_cache_pruned": cache_cleanup,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    # Write run_dir/summary.json BEFORE flipping current.json so current.json never points at a missing summary
    atomic_write_json(run_dir / "summary.json", summary, default=float)

    if will_promote:
        ptr_written = promote_staged_run(
            run_id,
            run_dir,
            active_before.get("run_id"),
            split_info=split_info,
            summary_obj=summary,
            ckpt_root=CKPT,
        )
        promotion["pointer"] = ptr_written
        atomic_write_json(run_dir / "summary.json", summary, default=float)
        atomic_write_json(ACTIVE_SUMMARY, summary, default=float)
        log(f"PROMOTED run {run_id} -> {CURRENT_PTR} & {ACTIVE_SUMMARY.name} ({promotion.get('reason')})")
    else:
        log(f"NOT PROMOTED run {run_id}: {promotion.get('reason')}")

    if smoke:
        atomic_write_json(CKPT / "latest_smoke_summary.json", summary, default=float)
    else:
        atomic_write_json(CKPT / "latest_summary.json", summary, default=float)
        try:
            import notify as wm_notify

            reason_str = str(promotion.get("reason") or "")
            sanity_fail = reason_str.startswith("sanity_failed")
            wm_notify.record_heartbeat(
                "training",
                status="failed" if sanity_fail else "ok",
                exit_code=1 if sanity_fail else 0,
                details={"run_id": run_id, "promoted": will_promote, "reason": reason_str, "elapsed_s": summary["elapsed_s"]},
            )
            if sanity_fail:
                wm_notify.send_alert(
                    "weather-ml training sanity failure",
                    f"Run {run_id} failed promotion sanity check: {reason_str}",
                    component="training",
                    severity="error",
                    details={"run_id": run_id, "promotion": promotion},
                )
        except Exception:
            pass

    pruned_runs = prune_run_dirs(CKPT, keep_full=5, keep_smoke=2)
    if pruned_runs:
        log(f"pruned old run dirs: {pruned_runs}")
    target_summary = CKPT / ("latest_smoke_summary.json" if smoke else "latest_summary.json")
    log(f"done in {summary['elapsed_s']}s; promoted={will_promote} summary -> {target_summary}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as exc:
        if exc.code not in (None, 0):
            try:
                import notify as wm_notify

                wm_notify.record_heartbeat("training", status="failed", exit_code=1, details={"error": str(exc)})
                wm_notify.send_alert(
                    "weather-ml training failed",
                    f"train_weather.py exited: {exc}",
                    component="training",
                    severity="error",
                )
            except Exception:
                pass
        raise
    except Exception as exc:
        traceback.print_exc()
        try:
            import notify as wm_notify

            wm_notify.record_heartbeat("training", status="failed", exit_code=1, details={"error": repr(exc)})
            wm_notify.send_alert(
                "weather-ml training crashed",
                f"train_weather.py raised {type(exc).__name__}: {exc}",
                component="training",
                severity="error",
            )
        except Exception:
            pass
        sys.exit(1)

#!/usr/bin/env python
r"""Daily weather-ML trainer (GPU host, e.g. an RTX 3080).

Discovers historical events (<data root>/historical/<event>) and accumulated live days
(<data root>/live/YYYY/MM/DD), aligns GOES-16/19 ABI 7-band frames with radar targets
(MRMS, or gridded NEXRAD Level II for events that predate the MRMS archive) on 10-minute slots,
then trains:
  Stage 1: LightGBM baseline -> site-area max reflectivity at +30/+60 min
           (+ max precip rate when MRMS has it).
  Stage 2: compact mixed-precision (bf16) 2D U-Net -> +30/+60 min reflectivity
           and +30 min precip rate maps.
Wrap-up writes checkpoints\latest_summary.json and prunes old runs/logs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import wm_config as cfg  # noqa: E402  (loads .env; must precede the constants below)

ROOT = cfg.ROOT
CACHE = ROOT / "cache"
NEXRAD_CACHE = CACHE / "nexrad_mrms"
FRAME_CACHE = CACHE / "frames"
CKPT = ROOT / "checkpoints"
LOGS = ROOT / "logs"

NLAT, NLON = cfg.NLAT, cfg.NLON
LAT0, LON0, STEP = cfg.LAT0, cfg.LON0, cfg.STEP
SITE_LAT, SITE_LON = cfg.SITE_LAT, cfg.SITE_LON
BOX_KM = cfg.BOX_KM
OUT_H, OUT_W = 232, 368          # GOES native is (231, 364); pad to multiples of 8
SLOT = dt.timedelta(minutes=10)
HIST_OFFSETS = (-30, -20, -10, 0)  # stacked input frames
LEADS = (0, 30, 60)
BANDS = ["CMI_C02", "CMI_C07", "CMI_C08", "CMI_C09", "CMI_C13", "CMI_C14", "CMI_C15"]

GOES_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})")
RADAR_RE = re.compile(r"^(\d{8})_(\d{4})\.npz$")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def data_root() -> Path:
    root = cfg.find_data_root("historical")
    if root is None:
        raise SystemExit(cfg.data_root_help())
    return root


def slot_floor(t: dt.datetime) -> dt.datetime:
    return t.replace(minute=t.minute - t.minute % 10, second=0, microsecond=0)


def goes_slot(name: str) -> dt.datetime | None:
    m = GOES_RE.search(name)
    if not m:
        return None
    y, doy, hh, mm = map(int, m.groups())
    t = dt.datetime(y, 1, 1) + dt.timedelta(days=doy - 1, hours=hh, minutes=mm)
    # scan starts ~1-3 min after the slot; round to nearest 10 min
    return slot_floor(t + dt.timedelta(minutes=5))


def radar_slot(name: str) -> dt.datetime | None:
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


def discover(root: Path) -> list[Group]:
    groups: list[Group] = []
    hist = root / "historical"
    if hist.is_dir():
        for ev in sorted(p for p in hist.iterdir() if p.is_dir()):
            goes = ev / "goes"
            if not goes.is_dir():
                continue
            radar_dir, src = None, "none"
            if (ev / "mrms").is_dir() and any((ev / "mrms").glob("*.npz")):
                radar_dir, src = ev / "mrms", "mrms"
            elif (NEXRAD_CACHE / ev.name).is_dir() and any((NEXRAD_CACHE / ev.name).glob("*.npz")):
                radar_dir, src = NEXRAD_CACHE / ev.name, "nexrad_gridded"
            surf = sorted(ev.glob("*asos*.csv"))
            groups.append(Group(ev.name, "historical", goes, radar_dir, src, surf, []))
    live = root / "live"
    if live.is_dir():
        for day in sorted(live.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9]")):
            if not day.is_dir():
                continue
            goes = day / "goes"
            radar_dir = day / "mrms" if (day / "mrms").is_dir() else None
            surf = sorted(day.glob("*asos*.csv"))
            # local station jsonl may live in this UTC day or the neighbouring ones
            local = sorted(day.glob("local_station*.jsonl"))
            name = "live_" + "-".join(day.parts[-3:])
            if not goes.is_dir() and radar_dir is None:
                # surface-only folder (e.g. a UTC day whose GOES landed elsewhere): keep its surface data for neighbours
                continue
            groups.append(Group(name, "live", goes, radar_dir, "mrms" if radar_dir else "none", surf, local))
    # live surface files: share across all live groups (files are small)
    live_surf = sorted(live.rglob("*asos*.csv")) if live.is_dir() else []
    live_local = sorted(live.rglob("local_station*.jsonl")) if live.is_dir() else []
    for g in groups:
        if g.kind == "live":
            g.surface_files = live_surf
            g.local_files = live_local
    for g in groups:
        if g.goes_dir.is_dir():
            for f in g.goes_dir.glob("*.npz"):
                s = goes_slot(f.name)
                if s is not None:
                    g.goes[s] = f
        if g.radar_dir is not None:
            for f in g.radar_dir.glob("*.npz"):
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


def cached_goes(path: Path) -> np.ndarray:
    tag = cache_path_tag(path)
    key = FRAME_CACHE / "goes" / f"v2_{_GOES_CFG_HASH}_{tag}_{_safe_cache_component(path.stem)}.npy"
    if key.exists():
        try:
            return np.load(key)
        except Exception:
            pass
    with np.load(path) as z:
        bands = z["bands"].astype(np.float32)
    out = _resize(bands, (OUT_H, OUT_W)).astype(np.float16)
    key.parent.mkdir(parents=True, exist_ok=True)
    tmp = key.with_name(key.name + f".tmp{os.getpid()}.npy")
    np.save(tmp, out)
    os.replace(tmp, key)
    return out


def cached_radar(path: Path, src: str) -> dict[str, np.ndarray]:
    tag = cache_path_tag(path)
    key = FRAME_CACHE / "radar" / f"v3_{_RADAR_CFG_HASH}_{_safe_cache_component(src)}_{tag}_{_safe_cache_component(path.stem)}.npz"
    if key.exists():
        try:
            with np.load(key) as z:
                return {k: z[k] for k in z.files}
        except Exception:
            pass
    out: dict[str, np.ndarray] = {}
    with np.load(path) as z:
        refl = z["reflectivity"].astype(np.float32) if "reflectivity" in z.files else np.full((NLAT, NLON), np.nan, np.float32)
        missing = set(str(x) for x in z["missing"]) if "missing" in z.files else set()
        pr = z["precip_rate"].astype(np.float32) if ("precip_rate" in z.files and "precip_rate" not in missing) else None
        mesh = z["mesh"].astype(np.float32) if ("mesh" in z.files and "mesh" not in missing) else None
    # preserve NaN mask through resize: resize validity and mark cells with <50% valid coverage as NaN
    valid = np.isfinite(refl).astype(np.float32)
    vf = _resize(valid, (OUT_H, OUT_W))[0]
    filled = _resize(np.nan_to_num(refl, nan=0.0), (OUT_H, OUT_W))[0] / np.maximum(vf, 1e-6)
    filled[vf < 0.5] = np.nan
    out["refl"] = filled.astype(np.float16)
    if pr is not None:
        v = np.isfinite(pr).astype(np.float32)
        vf = _resize(v, (OUT_H, OUT_W))[0]
        p = _resize(np.nan_to_num(pr, nan=0.0), (OUT_H, OUT_W))[0] / np.maximum(vf, 1e-6)
        p[vf < 0.5] = np.nan
        out["prate"] = np.clip(p, 0, None).astype(np.float16)
    if mesh is not None:
        out["mesh_max"] = np.float32(np.nanmax(mesh)) if np.isfinite(mesh).any() else np.float32(np.nan)
    # Site box scalars on the native MRMS grid
    li, lj = site_box_indices()
    box = refl[np.ix_(li, lj)]
    # MRMS/NEXRAD NaN inside the site box means "no echo" (both products cover the site), so an all-NaN box is 0 dBZ.
    out["site_refl_max"] = np.float32(np.nanmax(box)) if np.isfinite(box).any() else np.float32(0.0)
    out["site_refl_valid"] = np.float32(np.isfinite(box).mean())
    if pr is not None:
        pb = pr[np.ix_(li, lj)]
        out["site_prate_max"] = np.float32(np.nanmax(pb)) if np.isfinite(pb).any() else np.float32(0.0)
    key.parent.mkdir(parents=True, exist_ok=True)
    tmp = key.with_name(key.name + f".tmp{os.getpid()}.npz")
    with open(tmp, "wb") as fh:
        np.savez(fh, **out)
    os.replace(tmp, key)
    return out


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


# ---------------------------------------------------------------- surface
SURF_VARS = ["tmpf", "dwpf", "relh", "sknt", "gust", "alti", "vsby"]


def load_surface(files: list[Path]):
    import pandas as pd
    frames = []
    for f in files:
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
    df = df.dropna(subset=["valid"]).drop_duplicates(subset=["station", "valid"]).sort_values("valid")
    for c in SURF_VARS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_local(files: list[Path]):
    import pandas as pd
    rows = []
    for f in files:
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
    feats: dict[str, float] = {}
    if surf is not None:
        win = surf[(surf["valid"] <= t + dt.timedelta(minutes=5)) & (surf["valid"] >= t - dt.timedelta(minutes=90))]
        recent = win[win["valid"] >= t - dt.timedelta(minutes=20)]
        past = win[win["valid"] <= t - dt.timedelta(minutes=50)]
        if "station" in win.columns:
            rec_stn = recent.groupby("station")[SURF_VARS].mean() if len(recent) else None
            past_stn = past.groupby("station")[["tmpf", "dwpf", "alti", "sknt"]].mean() if len(past) else None
            for c in SURF_VARS:
                v = rec_stn[c].dropna() if rec_stn is not None else ()
                feats[f"sfc_{c}"] = float(v.mean()) if len(v) else np.nan
            for c in ["tmpf", "dwpf", "alti", "sknt"]:
                if rec_stn is not None and past_stn is not None:
                    delta = (rec_stn[c] - past_stn[c]).dropna()
                    feats[f"sfc_{c}_trend1h"] = float(delta.mean()) if len(delta) else np.nan
                else:
                    feats[f"sfc_{c}_trend1h"] = np.nan
        else:
            for c in SURF_VARS:
                feats[f"sfc_{c}"] = float(recent[c].mean()) if len(recent) else np.nan
            for c in ["tmpf", "dwpf", "alti", "sknt"]:
                now = float(recent[c].mean()) if len(recent) else np.nan
                before = float(past[c].mean()) if len(past) else np.nan
                feats[f"sfc_{c}_trend1h"] = now - before
    if local is not None:
        win = local[(local["valid"] <= t + dt.timedelta(minutes=2)) & (local["valid"] >= t - dt.timedelta(minutes=70))]
        for c, nm in [("temperatureOutdoor", "temp"), ("dewpoint", "dew"), ("humidityOutdoor", "rh"), ("barometricPressureRelative", "pres"),
                      ("windSpeed", "wind"), ("windGust", "gust"), ("rainHourly", "rain1h"), ("solarRadiation", "solar")]:
            if c in win.columns and len(win):
                v = pd.to_numeric(win[c], errors="coerce")
                ok = v.notna()
                vals = v[ok]
                feats[f"local_{nm}"] = float(vals.iloc[-1]) if len(vals) else np.nan
                if c in ("temperatureOutdoor", "barometricPressureRelative"):
                    if len(vals) >= 2:
                        ts = win.loc[ok, "valid"]
                        dt_h = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / 3600.0
                        feats[f"local_{nm}_trend1h"] = float((vals.iloc[-1] - vals.iloc[0]) / dt_h) if dt_h >= 0.5 else np.nan
                    else:
                        feats[f"local_{nm}_trend1h"] = np.nan
    return feats


# ---------------------------------------------------------------- GOES box stats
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
    for off, fr in frames.items():
        tag = f"m{-off}" if off < 0 else "0"
        f = fr.astype(np.float32)
        for bname, bi in (("c13", 4), ("c08", 2), ("c02", 0), ("c15", 6)):
            for bname2, (r0, r1, c0, c1) in boxes.items():
                if bname in ("c02", "c15") and bname2 != "site":
                    continue
                patch = f[bi, r0:r1, c0:c1]
                feats[f"goes_{bname}_{bname2}_mean_t{tag}"] = float(np.nanmean(patch))
                if bname == "c13":
                    feats[f"goes_c13_{bname2}_min_t{tag}"] = float(np.nanmin(patch))
                    feats[f"goes_c13_{bname2}_p10_t{tag}"] = float(np.nanpercentile(patch, 10))
        # split-window / water vapour differences over Site (index 3 is CMI_C09; column name kept for saved Stage 1 compatibility)
        r0, r1, c0, c1 = boxes["site"]
        feats[f"goes_c13_minus_c15_site_t{tag}"] = float(np.nanmean(f[4, r0:r1, c0:c1] - f[6, r0:r1, c0:c1]))
        feats[f"goes_c08_minus_c10_site_t{tag}"] = float(np.nanmean(f[2, r0:r1, c0:c1] - f[3, r0:r1, c0:c1]))
    if 0 in frames and -30 in frames:
        r0, r1, c0, c1 = boxes["site"]
        a = frames[0].astype(np.float32); b = frames[-30].astype(np.float32)
        feats["goes_c13_site_trend30"] = float(np.nanmean(a[4, r0:r1, c0:c1]) - np.nanmean(b[4, r0:r1, c0:c1]))
        feats["goes_c13_site_min_trend30"] = float(np.nanmin(a[4, r0:r1, c0:c1]) - np.nanmin(b[4, r0:r1, c0:c1]))
    return feats


# ---------------------------------------------------------------- sample index
def build_samples(groups: list[Group], smoke: bool):
    samples = []
    counts = {}
    for g in groups:
        n_pair = 0
        n_seq = 0
        for t in sorted(g.goes):
            if not all((t + dt.timedelta(minutes=o)) in g.goes for o in HIST_OFFSETS):
                continue
            tgts = {lead: g.radar.get(t + dt.timedelta(minutes=lead)) for lead in LEADS}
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


def split_samples(samples):
    by_group: dict[str, list] = {}
    for s in samples:
        by_group.setdefault(s["group"], []).append(s)
    names = sorted(by_group, key=lambda n: min(s["t"] for s in by_group[n]))
    if len(names) >= 2:
        # hold out the latest ~20% of groups (at least one), by chronology of group start
        n_val = max(1, round(0.2 * len(names)))
        val_names = set(names[-n_val:])
        # prefer holding out a severe-weather historical event if the latest groups are quiet live days with few samples
        note = f"split by event/day: val groups = {sorted(val_names)}"
        train = [s for s in samples if s["group"] not in val_names]
        val = [s for s in samples if s["group"] in val_names]
        if not train:
            train, val = val, []
        return train, val, note, "by_event_day"
    ordered = sorted(samples, key=lambda s: s["t"])
    k = int(round(0.8 * len(ordered)))
    # gap of 6 samples (~1h) between train and val to reduce leakage
    note = f"fewer than 2 events/days have paired frames ({names}); falling back to chronological 80/20 split with a 1-hour gap"
    return ordered[:k], ordered[min(len(ordered), k + 6):], note, "chronological_80_20"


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


# ---------------------------------------------------------------- main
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    smoke = args.smoke_test
    t_start = time.time()
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if smoke else "")
    run_dir = CKPT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    root = data_root()
    log(f"data root: {root}  run_id={run_id}  smoke={smoke}")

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
        for n, lst in by_g.items():
            idx = np.linspace(0, len(lst) - 1, min(per, len(lst))).astype(int)
            sub.extend(lst[i] for i in idx)
        samples = sorted(sub, key=lambda s: (s["group"], s["t"]))
        log(f"smoke subset: {len(samples)} samples")

    train_s, val_s, split_note, split_kind = split_samples(samples)
    log(split_note + f" | train={len(train_s)} val={len(val_s)}")

    # ---- load frames (threaded IO; cached locally on the SSD)
    goes_paths = {p for s in samples for p in s["goes"].values()}
    radar_paths = {(p, s["radar_src"]) for s in samples for p in s["radar"].values() if p is not None}
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        goes_arr = dict(zip(goes_paths, ex.map(cached_goes, list(goes_paths))))
        rp = list(radar_paths)
        radar_arr = dict(zip(rp, ex.map(lambda x: cached_radar(*x), rp)))
    log(f"loaded {len(goes_arr)} GOES + {len(radar_arr)} radar frames in {time.time() - t0:.1f}s")

    surf_cache: dict[str, tuple] = {}
    gmap = {g.name: g for g in groups}
    for g in groups:
        surf_cache[g.name] = (load_surface(g.surface_files), load_local(g.local_files))

    def radar_of(s, lead):
        p = s["radar"].get(lead)
        return radar_arr.get((p, s["radar_src"])) if p is not None else None

    # ======================= Stage 1: LightGBM =======================
    import lightgbm as lgb
    import pandas as pd

    def featurize(lst):
        rows = []
        for s in lst:
            frames = {o: goes_arr[p] for o, p in s["goes"].items()}
            f = goes_features(frames)
            surf, local = surf_cache[s["group"]]
            f.update(surface_features(surf, local, s["t"]))
            hour = s["t"].hour + s["t"].minute / 60
            f["hour_sin"] = math.sin(2 * math.pi * hour / 24); f["hour_cos"] = math.cos(2 * math.pi * hour / 24)
            doy = s["t"].timetuple().tm_yday
            f["doy_sin"] = math.sin(2 * math.pi * doy / 365.25); f["doy_cos"] = math.cos(2 * math.pi * doy / 365.25)
            r0 = radar_of(s, 0)
            f["radar_site_max_t0"] = float(r0["site_refl_max"]) if r0 is not None else np.nan
            f["_persist_prate_t0"] = float(r0["site_prate_max"]) if (r0 is not None and "site_prate_max" in r0) else np.nan
            for lead in (30, 60):
                r = radar_of(s, lead)
                f[f"y_refl_{lead}"] = float(r["site_refl_max"]) if r is not None else np.nan
                f[f"y_prate_{lead}"] = float(r["site_prate_max"]) if (r is not None and "site_prate_max" in r) else np.nan
            f["group"] = s["group"]
            rows.append(f)
        return pd.DataFrame(rows)

    t0 = time.time()
    df_tr = featurize(train_s)
    df_va = featurize(val_s) if val_s else df_tr.iloc[0:0]
    ycols = [c for c in df_tr.columns if c.startswith("y_")]
    feat_cols = [c for c in df_tr.columns if c not in ycols and not c.startswith("_") and c != "group"]
    s1_dir = CKPT / "stage1_lgbm"
    s1_dir.mkdir(parents=True, exist_ok=True)
    stage1 = {"features": len(feat_cols), "targets": {}}
    importances = {}
    for tgt in ["y_refl_30", "y_refl_60", "y_prate_30", "y_prate_60"]:
        tr = df_tr[np.isfinite(df_tr[tgt])]
        if len(tr) < 10:
            stage1["targets"][tgt] = {"skipped": f"only {len(tr)} labelled training rows"}
            continue
        # persistence baseline feature included: radar_site_max_t0
        model = lgb.LGBMRegressor(n_estimators=60 if smoke else 600, learning_rate=0.05, num_leaves=15 if smoke else 31,
                                  min_child_samples=5 if smoke else 20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=42, verbose=-1)
        va = df_va[np.isfinite(df_va[tgt])] if len(df_va) else df_va
        fit_kw = {}
        if len(va) >= 5 and not smoke:
            fit_kw = {"eval_set": [(va[feat_cols], va[tgt])], "callbacks": [lgb.early_stopping(50, verbose=False)]}
        model.fit(tr[feat_cols], tr[tgt], **fit_kw)
        model.booster_.save_model(str(s1_dir / f"{tgt}.txt"))
        importances[tgt] = dict(sorted(zip(feat_cols, map(int, model.feature_importances_)), key=lambda kv: -kv[1])[:25])
        res = {"train_rows": int(len(tr)), "val_rows": int(len(va))}
        if len(va):
            pred = model.predict(va[feat_cols])
            y = va[tgt].to_numpy(dtype=float)
            res.update(reg_metrics(y, pred))
            if "refl" in tgt:
                res["csi35"] = csi(y, pred, 35.0)
                res["csi20"] = csi(y, pred, 20.0)
            pers_col = "radar_site_max_t0" if "refl" in tgt else "_persist_prate_t0"
            pers = va[pers_col].to_numpy(dtype=float) if pers_col in va.columns else None
            if pers is not None and np.isfinite(pers).any():
                pb = reg_metrics(y, pers)
                if "refl" in tgt:
                    pb["csi35"] = csi(y, pers, 35.0)
                    pb["csi20"] = csi(y, pers, 20.0)
                res["persistence_baseline"] = pb
            clim = np.full_like(y, float(tr[tgt].mean()))
            res["train_mean_baseline"] = reg_metrics(y, clim)
        stage1["targets"][tgt] = res
        log(f"stage1 {tgt}: {json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)})}")
    (s1_dir / "feature_importances.json").write_text(json.dumps(importances, indent=2), encoding="utf-8")
    (s1_dir / "metrics.json").write_text(json.dumps(stage1, indent=2), encoding="utf-8")
    (s1_dir / "feature_columns.json").write_text(json.dumps(feat_cols, indent=2), encoding="utf-8")
    stage1["elapsed_s"] = round(time.time() - t0, 1)
    stage1["model_dir"] = str(s1_dir)

    # ======================= Stage 2: U-Net =======================
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"stage2 device: {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    # deterministic normalisation stats sampled evenly across training GOES frames
    tr_goes = sorted({p for s in train_s for p in s["goes"].values()})
    if len(tr_goes) > 400:
        idx = np.linspace(0, len(tr_goes) - 1, 400, dtype=int)
        tr_goes = [tr_goes[i] for i in idx]
    stack = np.stack([goes_arr[p].astype(np.float32) for p in tr_goes])
    g_mean = np.nanmean(stack, axis=(0, 2, 3)).astype(np.float32)
    g_std = (np.nanstd(stack, axis=(0, 2, 3)) + 1e-3).astype(np.float32)
    del stack

    OUT_CH = ["refl_p30", "refl_p60", "prate_p30"]
    REFL_SCALE = 70.0

    class DS(Dataset):
        def __init__(self, lst):
            self.lst = lst

        def __len__(self):
            return len(self.lst)

        def __getitem__(self, i):
            s = self.lst[i]
            frames = {o: goes_arr[s["goes"][o]] for o in HIST_OFFSETS}
            x = normalize_goes_stack(frames, g_mean, g_std)
            y = np.zeros((3, OUT_H, OUT_W), np.float32)
            m = np.zeros((3, OUT_H, OUT_W), np.float32)
            for ci, (lead, key) in enumerate([(30, "refl"), (60, "refl"), (30, "prate")]):
                r = radar_of(s, lead)
                if r is None or key not in r:
                    continue
                a = r[key].astype(np.float32)
                ok = np.isfinite(a)
                if key == "refl":
                    # NaN reflectivity in MRMS = no echo / no coverage below detection: treat as 0 dBZ where the
                    # radar frame exists, but only inside coverage; NEXRAD grids have NaN outside 300 km -> mask those.
                    if s["radar_src"] == "nexrad_gridded":
                        y[ci][ok] = np.clip(a[ok], 0, None) / REFL_SCALE
                        m[ci][ok] = 1.0
                    else:
                        y[ci] = np.clip(np.nan_to_num(a, nan=0.0), 0, None) / REFL_SCALE
                        m[ci] = 1.0
                else:
                    y[ci][ok] = np.log1p(a[ok]) / math.log1p(100.0)
                    m[ci][ok] = 1.0
            return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)

    UNet = build_unet()

    def masked_loss(pred, y, m):
        # reflectivity channels: weighted MSE emphasising strong echoes; precip: L1 in log space
        w = m * (1.0 + 4.0 * (y > 20.0 / REFL_SCALE).float())
        se = ((pred[:, :2] - y[:, :2]) ** 2 * w[:, :2]).sum() / w[:, :2].sum().clamp(min=1.0)
        l1 = ((pred[:, 2:] - y[:, 2:]).abs() * m[:, 2:]).sum() / m[:, 2:].sum().clamp(min=1.0)
        return se + 0.5 * l1

    epochs = args.epochs if args.epochs else (2 if smoke else 12)
    batch = 8
    model = UNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl_tr = DataLoader(DS(train_s), batch_size=batch, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    dl_va = DataLoader(DS(val_s), batch_size=batch, shuffle=False, num_workers=args.workers) if val_s else None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl_tr)))
    s2_dir = CKPT / "stage2_unet"
    s2_dir.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def evaluate():
        model.eval()
        P = [[] for _ in OUT_CH]; Y = [[] for _ in OUT_CH]
        sample_imgs = None
        with torch.no_grad():
            for x, y, m in (dl_va or []):
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    p = model(x)
                p = p.float().cpu().numpy(); y = y.numpy(); m = m.numpy()
                for ci in range(3):
                    ok = m[:, ci] > 0
                    P[ci].append(p[:, ci][ok]); Y[ci].append(y[:, ci][ok])
                if sample_imgs is None:
                    sample_imgs = (x.float().cpu().numpy()[0], p[0], y[0], m[0])
        res = {}
        for ci, name in enumerate(OUT_CH):
            if not P[ci] or sum(len(a) for a in P[ci]) == 0:
                res[name] = {"n_pixels": 0}
                continue
            pp = np.concatenate(P[ci]); yy = np.concatenate(Y[ci])
            if name.startswith("refl"):
                pp = pp * REFL_SCALE; yy = yy * REFL_SCALE
                r = reg_metrics(yy, pp)
                r["csi35"] = csi(yy, pp, 35.0); r["csi20"] = csi(yy, pp, 20.0)
            else:
                pp = np.expm1(pp * math.log1p(100.0)); yy = np.expm1(yy * math.log1p(100.0))
                r = reg_metrics(yy, pp)
            r["n_pixels"] = r.pop("n", 0)
            res[name] = r
        return res, sample_imgs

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
        vm, _ = evaluate() if dl_va else ({}, None)
        score = vm.get("refl_p30", {}).get("rmse", tot / max(nb, 1)) if vm else tot / max(nb, 1)
        history.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_refl_p30_rmse": vm.get("refl_p30", {}).get("rmse")})
        log(f"stage2 epoch {ep}/{epochs} train_loss={tot / max(nb, 1):.4f} val_refl_p30_rmse={vm.get('refl_p30', {}).get('rmse')}")
        ck = {"model": model.state_dict(), "epoch": ep, "g_mean": g_mean, "g_std": g_std, "out_channels": OUT_CH,
              "input": "4 GOES frames (t-30,-20,-10,0) x 7 bands, resized to (232,368)", "refl_scale": REFL_SCALE, "run_id": run_id}
        torch.save(ck, s2_dir / "last.pt")
        if score < best_score:
            best_score = score
            torch.save(ck, best_path)
    best_epoch = epochs
    if best_path.exists():
        best_ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ck["model"])
        best_epoch = int(best_ck.get("epoch", epochs))
    val_metrics, sample_imgs = evaluate() if dl_va else ({}, None)
    peak_vram = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    stage2 = {"device": str(device), "params": n_params, "epochs": epochs, "best_epoch": best_epoch,
              "train_samples": len(train_s), "val_samples": len(val_s),
              "history": history, "val_metrics": val_metrics, "best_checkpoint": str(best_path), "peak_vram_mib": peak_vram,
              "elapsed_s": round(time.time() - t0, 1), "amp": "bfloat16" if use_amp else "off"}

    # persistence baselines for +30/+60 reflectivity and +30 precip maps on validation (matching valid pixel masks)
    if val_s:
        for lead, bkey in ((30, "persistence_baseline_refl_p30"), (60, "persistence_baseline_refl_p60")):
            ys, ps = [], []
            for s in val_s:
                rt, r0 = radar_of(s, lead), radar_of(s, 0)
                if rt is None or r0 is None:
                    continue
                at, a0 = rt["refl"].astype(np.float32), r0["refl"].astype(np.float32)
                if s["radar_src"] == "nexrad_gridded":
                    ok = np.isfinite(at) & np.isfinite(a0)
                    if not ok.any():
                        continue
                    ys.append(np.clip(at[ok], 0, None))
                    ps.append(np.clip(a0[ok], 0, None))
                else:
                    ys.append(np.clip(np.nan_to_num(at, nan=0.0), 0, None).ravel())
                    ps.append(np.clip(np.nan_to_num(a0, nan=0.0), 0, None).ravel())
            if ys:
                yy, pp = np.concatenate(ys), np.concatenate(ps)
                pb = reg_metrics(yy, pp)
                pb["csi35"] = csi(yy, pp, 35.0)
                pb["csi20"] = csi(yy, pp, 20.0)
                stage2[bkey] = pb
        ys_pr, ps_pr = [], []
        for s in val_s:
            rt, r0 = radar_of(s, 30), radar_of(s, 0)
            if rt is None or r0 is None or "prate" not in rt or "prate" not in r0:
                continue
            at, a0 = rt["prate"].astype(np.float32), r0["prate"].astype(np.float32)
            ok = np.isfinite(at) & np.isfinite(a0)
            if ok.any():
                ys_pr.append(at[ok])
                ps_pr.append(a0[ok])
        if ys_pr:
            stage2["persistence_baseline_prate_p30"] = reg_metrics(np.concatenate(ys_pr), np.concatenate(ps_pr))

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
    (s2_dir / "latest_metrics.json").write_text(json.dumps(stage2, indent=2, default=float), encoding="utf-8")
    shutil.copy2(s2_dir / "latest_metrics.json", run_dir / "stage2_metrics.json")
    shutil.copy2(s1_dir / "metrics.json", run_dir / "stage1_metrics.json")

    # ======================= wrap-up =======================
    del model, opt, dl_tr, dl_va
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = {
        "timestamp_local": dt.datetime.now().isoformat(timespec="seconds"),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "smoke_test": smoke,
        "data_root": str(root),
        "groups": counts,
        "samples_used": len(samples),
        "split": {"kind": split_kind, "note": split_note, "train_samples": len(train_s), "val_samples": len(val_s),
                  "train_groups": sorted({s["group"] for s in train_s}), "val_groups": sorted({s["group"] for s in val_s})},
        "stage1_lgbm": stage1,
        "stage2_unet": stage2,
        "best_checkpoints": {"stage1": [str(p) for p in sorted(s1_dir.glob("y_*.txt"))], "stage2": str(best_path)},
        "elapsed_s": round(time.time() - t_start, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    tmp = CKPT / "latest_summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, CKPT / "latest_summary.json")

    # prune: keep last 5 timestamped run dirs; keep last 5 stage2 epoch snapshots if any
    runs = sorted((CKPT / "runs").glob("*"), key=lambda p: p.name)
    for old in runs[:-5]:
        shutil.rmtree(old, ignore_errors=True)
    log(f"done in {summary['elapsed_s']}s; summary -> {CKPT / 'latest_summary.json'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)

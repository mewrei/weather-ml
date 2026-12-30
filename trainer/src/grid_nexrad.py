#!/usr/bin/env python
r"""Grid raw NEXRAD Level II volume scans onto the MRMS label grid (`Wave 3` `R11`).

Reads  <data root>/historical/<event>/nexrad/<SITE><YYYYMMDD>_<HHMMSS>_V06   (or <event>/<site id>/)
Writes <WEATHER_ML_ROOT>/cache/nexrad_mrms/<event>/<YYYYMMDD_HHMM>.npz

The radar site ID comes from WEATHER_ML_NEXRAD_SITE (see wm_config.py).

Each output (`schema_version = 2`) holds the composite (column-max over all sweeps)
reflectivity in dBZ, float16, NaN where no gate landed / beyond MAX_RANGE_KM, on the
exact 0.01 deg MRMS grid covering the configured domain (WEATHER_ML_LAT/LON_MIN/MAX):
  - Causal scan selection (`slot - 10 min < scan_time <= slot` by default) prevents
    future post-slot radar echoes from leaking backward into `t0` inputs.
  - Dual-pol `cross_correlation_ratio` (`RHOHV < 0.70` when `reflectivity < 35 dBZ`,
    preserving high-dBZ hail cores) and isolated single-gate 3x3 speckle filtering
    suppress non-meteorological clutter.
  - `grid_config_hash` records geometry + QC settings so stale cached grids are
    automatically rebuilt when domain bounds, grid step, range cap, or QC change.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import wm_config as cfg  # noqa: E402  (loads .env; must precede the constants below)

NLAT, NLON = cfg.NLAT, cfg.NLON
LAT0, LON0, STEP = cfg.LAT0, cfg.LON0, cfg.STEP
LATS = (LAT0 - STEP * np.arange(NLAT)).astype(np.float32)
LONS = (LON0 + STEP * np.arange(NLON)).astype(np.float32)
MAX_RANGE_KM = 300.0  # beyond this the lowest beam is high and gates are sparse
NEXRAD_SCHEMA_VERSION = 2
GRID_QC_VERSION = "v2_causal_rhohv_despeckle"
RHOHV_MIN_METEOROLOGICAL = 0.70
RHOHV_HAIL_BYPASS_DBZ = 35.0
SPECKLE_MIN_DBZ = 15.0

ROOT = cfg.ROOT
CACHE = ROOT / "cache" / "nexrad_mrms"
SITE = cfg.NEXRAD_SITE
NAME_RE = re.compile(r"^" + re.escape(SITE) + r"(\d{8})_(\d{6})")


def resolve_historical() -> Path:
    root = cfg.find_data_root("historical")
    if root is None:
        raise SystemExit(cfg.data_root_help())
    return root / "historical"


def scan_time(path: Path) -> dt.datetime | None:
    m = NAME_RE.match(path.name)
    if not m:
        return None
    return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def slot_of(t: dt.datetime, *, causal: bool = True) -> dt.datetime:
    """Map volume scan timestamp `t` to its 10-minute UTC slot.

    When `causal=True` (default), assigns `t` strictly to the smallest 10-minute slot `s >= t`
    so `s - 10 min < t <= s` (zero lookahead). When `causal=False`, rounds to nearest 10-min slot.
    """
    if causal:
        floored = t.replace(minute=(t.minute // 10) * 10, second=0, microsecond=0)
        return floored if t == floored else (floored + dt.timedelta(minutes=10))
    base = t.replace(second=0, microsecond=0)
    minutes = base.minute + (1 if t.second >= 30 else 0)
    base = base.replace(minute=0) + dt.timedelta(minutes=minutes)
    rem = base.minute % 10
    if rem >= 5:
        base += dt.timedelta(minutes=10 - rem)
    else:
        base -= dt.timedelta(minutes=rem)
    return base


def select_scans_by_slot(
    scans: list[tuple[dt.datetime, Path]],
    *,
    causal: bool = True,
    max_lookback_min: float = 10.0,
) -> dict[dt.datetime, tuple[float, dt.datetime, Path]]:
    """Select one Level II volume per 10-minute slot (strictly `slot - max_lookback_min < t <= slot` when `causal=True`)."""
    by_slot: dict[dt.datetime, tuple[float, dt.datetime, Path]] = {}
    max_lb_s = max(60.0, float(max_lookback_min) * 60.0)
    for t, f in scans:
        s = slot_of(t, causal=causal)
        if causal:
            lag_s = (s - t).total_seconds()
            if lag_s < 0.0 or lag_s >= max_lb_s + 1e-6:
                continue
            d = lag_s
        else:
            d = abs((t - s).total_seconds())
        if s not in by_slot or d < by_slot[s][0]:
            by_slot[s] = (d, t, f)
    return by_slot


def grid_config_hash(
    *,
    site: str = SITE,
    lat0: float = LAT0,
    lon0: float = LON0,
    nlat: int = NLAT,
    nlon: int = NLON,
    step: float = STEP,
    max_range_km: float = MAX_RANGE_KM,
    causal: bool = True,
    qc_version: str = GRID_QC_VERSION,
) -> str:
    payload = {
        "schema_version": NEXRAD_SCHEMA_VERSION,
        "site": str(site).upper(),
        "lat0": round(float(lat0), 6),
        "lon0": round(float(lon0), 6),
        "nlat": int(nlat),
        "nlon": int(nlon),
        "step": round(float(step), 6),
        "max_range_km": round(float(max_range_km), 3),
        "causal": bool(causal),
        "qc_version": str(qc_version),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def nexrad_cache_is_fresh(dest: Path, expected_hash: str) -> bool:
    if not dest.is_file():
        return False
    try:
        if dest.stat().st_size == 0:
            return False
        with np.load(dest) as z:
            if "reflectivity" not in z.files or "grid_config_hash" not in z.files:
                return False
            return str(z["grid_config_hash"]) == str(expected_hash)
    except Exception:
        return False


def filter_dualpol_gates(
    ref_1d: np.ndarray,
    rhohv_1d: np.ndarray | None,
    *,
    rhohv_min: float = RHOHV_MIN_METEOROLOGICAL,
    hail_bypass_dbz: float = RHOHV_HAIL_BYPASS_DBZ,
) -> tuple[np.ndarray, int]:
    """Suppress non-meteorological ground/AP/biological gates (`RHOHV < 0.70` below `35 dBZ`) when dual-pol RHOHV exists."""
    if rhohv_1d is None:
        return np.ones(ref_1d.shape, dtype=bool), 0
    rho = np.asarray(rhohv_1d, dtype=np.float32)
    ref = np.asarray(ref_1d, dtype=np.float32)
    if rho.shape != ref.shape:
        return np.ones(ref.shape, dtype=bool), 0
    bad_rho = np.isfinite(rho) & (rho < float(rhohv_min)) & np.isfinite(ref) & (ref < float(hail_bypass_dbz))
    return ~bad_rho, int(bad_rho.sum())


def despeckle_isolated_gates(
    grid: np.ndarray,
    *,
    min_neighbors: int = 1,
    speckle_min_dbz: float = SPECKLE_MIN_DBZ,
) -> tuple[np.ndarray, int]:
    """Clear isolated single-pixel echoes (`>= speckle_min_dbz` with fewer than `min_neighbors` active `> 5 dBZ` 8-neighbors)."""
    out = np.asarray(grid, dtype=np.float32).copy()
    if out.ndim != 2 or out.size == 0:
        return out, 0
    active = (np.isfinite(out) & (out >= 5.0)).astype(np.int16)
    p = np.pad(active, 1, mode="constant", constant_values=0)
    nbr_cnt = (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    )
    isolated = np.isfinite(out) & (out >= float(speckle_min_dbz)) & (nbr_cnt < int(min_neighbors))
    n_cleared = int(isolated.sum())
    if n_cleared > 0:
        out[isolated] = 0.0
    return out, n_cleared


def composite_on_grid(path: Path) -> tuple[np.ndarray, dict]:
    import pyart

    radar = pyart.io.read_nexrad_archive(str(path))
    if "reflectivity" not in radar.fields:
        raise ValueError("no reflectivity field")
    glat = radar.gate_latitude["data"].ravel()
    glon = radar.gate_longitude["data"].ravel()
    ref = np.ma.filled(np.ma.masked_invalid(radar.fields["reflectivity"]["data"]).astype(np.float32), np.nan).ravel()
    rhohv = None
    for rho_key in ("cross_correlation_ratio", "RHOHV", "rhohv"):
        if rho_key in radar.fields:
            rhohv = np.ma.filled(np.ma.masked_invalid(radar.fields[rho_key]["data"]).astype(np.float32), np.nan).ravel()
            break
    keep_dp, n_rhohv_dropped = filter_dualpol_gates(ref, rhohv)
    rng_km = np.tile(radar.range["data"], radar.nrays) / 1000.0
    ok = np.isfinite(ref) & np.isfinite(glat) & np.isfinite(glon) & (rng_km <= MAX_RANGE_KM) & keep_dp
    i = np.rint((LAT0 - glat[ok]) / STEP).astype(np.int64)
    j = np.rint((glon[ok] - LON0) / STEP).astype(np.int64)
    inb = (i >= 0) & (i < NLAT) & (j >= 0) & (j < NLON)
    flat = np.full(NLAT * NLON, -np.inf, dtype=np.float32)
    np.maximum.at(flat, i[inb] * NLON + j[inb], ref[ok][inb])
    flat[~np.isfinite(flat)] = np.nan
    raw_grid = flat.reshape(NLAT, NLON)
    grid, n_speckle_cleared = despeckle_isolated_gates(raw_grid)
    meta = {
        "sweeps": int(radar.nsweeps),
        "radar_lat": float(radar.latitude["data"][0]),
        "radar_lon": float(radar.longitude["data"][0]),
        "rhohv_available": rhohv is not None,
        "rhohv_gates_filtered": n_rhohv_dropped,
        "speckle_cells_cleared": n_speckle_cleared,
    }
    return grid, meta


_INIT_UMASK = os.umask(0o022)
os.umask(_INIT_UMASK)


def atomic_save(dest: Path, **arrays) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{dest.name}.tmp.", dir=str(dest.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        if os.name != "nt":
            os.chmod(tmp, 0o666 & ~_INIT_UMASK)
        os.replace(tmp, dest)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-files", type=int, default=0, help="grid at most N scans per event (0 = all); for testing")
    ap.add_argument("--event", action="append", help="only this event (repeatable)")
    ap.add_argument("--force", action="store_true", help="re-grid even if fresh output exists")
    ap.add_argument(
        "--allow-nearest-noncausal",
        action="store_true",
        help="use legacy nearest-slot rounding instead of strict causal (slot - 10m < scan <= slot) selection",
    )
    args = ap.parse_args()

    causal_mode = not bool(args.allow_nearest_noncausal)
    cfg_hash = grid_config_hash(causal=causal_mode)
    hist = resolve_historical()
    t_start = time.time()
    summary = {
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "schema_version": NEXRAD_SCHEMA_VERSION,
        "causal": causal_mode,
        "grid_config_hash": cfg_hash,
        "events": {},
    }
    total_new = total_skip = total_fail = 0
    for ev_dir in sorted(p for p in hist.iterdir() if p.is_dir()):
        if args.event and ev_dir.name not in args.event:
            continue
        nex = next((ev_dir / d for d in ("nexrad", SITE.lower()) if (ev_dir / d).is_dir()), None)
        if nex is None:
            continue
        scans = []
        for f in sorted(nex.iterdir()):
            if not f.is_file() or f.name.endswith("_MDM") or "_MDM" in f.name:
                continue
            t = scan_time(f)
            if t is not None:
                scans.append((t, f))
        by_slot = select_scans_by_slot(scans, causal=causal_mode)
        slots = sorted(by_slot)
        if args.max_files:
            slots = slots[: args.max_files]
        out_dir = CACHE / ev_dir.name
        new = skip = fail = 0
        stats = []
        for s in slots:
            lag_s, t, f = by_slot[s]
            dest = out_dir / f"{s:%Y%m%d_%H%M}.npz"
            if not args.force and nexrad_cache_is_fresh(dest, cfg_hash):
                skip += 1
                continue
            t0 = time.time()
            try:
                grid, meta = composite_on_grid(f)
            except Exception as e:  # corrupt/partial scan: log and continue
                fail += 1
                print(f"  FAIL {f.name}: {e!r}", flush=True)
                continue
            qc_meta = {
                "version": GRID_QC_VERSION,
                "causal": causal_mode,
                "scan_lag_s": round(float(lag_s), 1),
                "rhohv_available": meta["rhohv_available"],
                "rhohv_gates_filtered": meta["rhohv_gates_filtered"],
                "speckle_cells_cleared": meta["speckle_cells_cleared"],
            }
            atomic_save(
                dest,
                schema_version=np.int32(NEXRAD_SCHEMA_VERSION),
                reflectivity=grid.astype(np.float16),
                lat=LATS,
                lon=LONS,
                time_utc=np.str_(f"{s:%Y-%m-%dT%H:%M:%S}Z"),
                scan_time_utc=np.str_(f"{t:%Y-%m-%dT%H:%M:%S}Z"),
                grid_config_hash=np.str_(cfg_hash),
                qc_applied=np.str_(json.dumps(qc_meta, sort_keys=True)),
                source=np.str_(f.name),
                product=np.str_(f"{SITE} Level II composite (column-max) reflectivity, QC-filtered & binned to MRMS 0.01deg grid"),
            )
            new += 1
            finite = np.isfinite(grid)
            stats.append(
                dict(
                    file=dest.name,
                    secs=round(time.time() - t0, 2),
                    valid_frac=round(float(finite.mean()), 4),
                    max_dbz=float(np.nanmax(grid)) if finite.any() else None,
                    **meta,
                )
            )
            print(
                f"  {ev_dir.name}/{dest.name} <- {f.name}: {stats[-1]['secs']}s "
                f"valid={stats[-1]['valid_frac']} max={stats[-1]['max_dbz']} dBZ",
                flush=True,
            )
        summary["events"][ev_dir.name] = {
            "scans_found": len(scans),
            "slots_considered": len(slots),
            "gridded_now": new,
            "already_present": skip,
            "failed": fail,
            "outputs_on_disk": len([p for p in out_dir.glob("*.npz") if not p.name.startswith(".")]) if out_dir.is_dir() else 0,
            "new_outputs": stats,
        }
        total_new += new
        total_skip += skip
        total_fail += fail
        print(f"{ev_dir.name}: scans={len(scans)} gridded_now={new} already_present={skip} failed={fail}", flush=True)
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    summary["totals"] = {"gridded_now": total_new, "already_present": total_skip, "failed": total_fail}
    CACHE.mkdir(parents=True, exist_ok=True)
    sum_dest = CACHE / "grid_summary.json"
    fd, tmp_str = tempfile.mkstemp(prefix=".grid_summary.json.tmp.", dir=str(CACHE))
    tmp_sum = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        if os.name != "nt":
            os.chmod(tmp_sum, 0o666 & ~_INIT_UMASK)
        os.replace(tmp_sum, sum_dest)
    except Exception:
        try:
            tmp_sum.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    print(f"grid_nexrad done: new={total_new} skipped={total_skip} failed={total_fail} in {summary['elapsed_s']}s", flush=True)
    return 1 if total_fail and not (total_new or total_skip) else 0


if __name__ == "__main__":
    sys.exit(main())

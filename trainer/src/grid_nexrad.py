#!/usr/bin/env python
r"""Grid raw NEXRAD Level II volume scans onto the MRMS label grid.

Reads  <data root>/historical/<event>/nexrad/<SITE><YYYYMMDD>_<HHMMSS>_V06   (or <event>/<site id>/)
Writes <WEATHER_ML_ROOT>/cache/nexrad_mrms/<event>/<YYYYMMDD_HHMM>.npz

The radar site ID comes from WEATHER_ML_NEXRAD_SITE (see wm_config.py).

Each output holds the composite (column-max over all sweeps) reflectivity in dBZ,
float16, NaN where no gate landed / beyond MAX_RANGE_KM, on the exact MRMS grid:
  the 0.01 deg MRMS grid covering the configured domain (WEATHER_ML_LAT/LON_MIN/MAX).
Scan times are rounded to the nearest 10-minute slot so they line up with the
10-minute GOES/MRMS cadence. Idempotent: existing outputs are skipped; writes are
atomic (temp file + os.replace).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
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


def slot_of(t: dt.datetime) -> dt.datetime:
    base = t.replace(second=0, microsecond=0)
    minutes = base.minute + (1 if t.second >= 30 else 0)
    base = base.replace(minute=0) + dt.timedelta(minutes=minutes)
    # nearest 10-minute slot
    rem = base.minute % 10
    if rem >= 5:
        base += dt.timedelta(minutes=10 - rem)
    else:
        base -= dt.timedelta(minutes=rem)
    return base


def composite_on_grid(path: Path) -> tuple[np.ndarray, dict]:
    import pyart

    radar = pyart.io.read_nexrad_archive(str(path))
    if "reflectivity" not in radar.fields:
        raise ValueError("no reflectivity field")
    glat = radar.gate_latitude["data"].ravel()
    glon = radar.gate_longitude["data"].ravel()
    ref = np.ma.filled(np.ma.masked_invalid(radar.fields["reflectivity"]["data"]).astype(np.float32), np.nan).ravel()
    rng_km = np.tile(radar.range["data"], radar.nrays) / 1000.0
    ok = np.isfinite(ref) & np.isfinite(glat) & np.isfinite(glon) & (rng_km <= MAX_RANGE_KM)
    i = np.rint((LAT0 - glat[ok]) / STEP).astype(np.int64)
    j = np.rint((glon[ok] - LON0) / STEP).astype(np.int64)
    inb = (i >= 0) & (i < NLAT) & (j >= 0) & (j < NLON)
    flat = np.full(NLAT * NLON, -np.inf, dtype=np.float32)
    np.maximum.at(flat, i[inb] * NLON + j[inb], ref[ok][inb])
    flat[~np.isfinite(flat)] = np.nan
    grid = flat.reshape(NLAT, NLON)
    meta = {
        "sweeps": int(radar.nsweeps),
        "radar_lat": float(radar.latitude["data"][0]),
        "radar_lon": float(radar.longitude["data"][0]),
    }
    return grid, meta


def atomic_save(dest: Path, **arrays) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-files", type=int, default=0, help="grid at most N scans per event (0 = all); for testing")
    ap.add_argument("--event", action="append", help="only this event (repeatable)")
    ap.add_argument("--force", action="store_true", help="re-grid even if output exists")
    args = ap.parse_args()

    hist = resolve_historical()
    t_start = time.time()
    summary = {"started_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "events": {}}
    total_new = total_skip = total_fail = 0
    for ev_dir in sorted(p for p in hist.iterdir() if p.is_dir()):
        if args.event and ev_dir.name not in args.event:
            continue
        # raw Level II volumes: <event>/nexrad/ (or <event>/<site id>/)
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
        # one scan per 10-min slot: the one closest to the slot
        by_slot: dict[dt.datetime, tuple[float, dt.datetime, Path]] = {}
        for t, f in scans:
            s = slot_of(t)
            d = abs((t - s).total_seconds())
            if s not in by_slot or d < by_slot[s][0]:
                by_slot[s] = (d, t, f)
        slots = sorted(by_slot)
        if args.max_files:
            slots = slots[: args.max_files]
        out_dir = CACHE / ev_dir.name
        new = skip = fail = 0
        stats = []
        for s in slots:
            _, t, f = by_slot[s]
            dest = out_dir / f"{s:%Y%m%d_%H%M}.npz"
            if dest.exists() and not args.force:
                skip += 1
                continue
            t0 = time.time()
            try:
                grid, meta = composite_on_grid(f)
            except Exception as e:  # corrupt/partial scan: log and continue
                fail += 1
                print(f"  FAIL {f.name}: {e!r}", flush=True)
                continue
            atomic_save(
                dest,
                reflectivity=grid.astype(np.float16),
                lat=LATS,
                lon=LONS,
                time_utc=np.str_(f"{s:%Y-%m-%dT%H:%M:%S}Z"),
                scan_time_utc=np.str_(f"{t:%Y-%m-%dT%H:%M:%S}Z"),
                source=np.str_(f.name),
                product=np.str_(f"{SITE} Level II composite (column-max) reflectivity, nearest-gate binned to MRMS 0.01deg grid"),
            )
            new += 1
            finite = np.isfinite(grid)
            stats.append(dict(file=dest.name, secs=round(time.time() - t0, 2), valid_frac=round(float(finite.mean()), 4),
                              max_dbz=float(np.nanmax(grid)) if finite.any() else None, **meta))
            print(f"  {ev_dir.name}/{dest.name} <- {f.name}: {stats[-1]['secs']}s valid={stats[-1]['valid_frac']} max={stats[-1]['max_dbz']} dBZ", flush=True)
        summary["events"][ev_dir.name] = {"scans_found": len(scans), "slots_considered": len(slots), "gridded_now": new,
                                          "already_present": skip, "failed": fail,
                                          "outputs_on_disk": len(list(out_dir.glob("*.npz"))) if out_dir.is_dir() else 0,
                                          "new_outputs": stats}
        total_new += new; total_skip += skip; total_fail += fail
        print(f"{ev_dir.name}: scans={len(scans)} gridded_now={new} already_present={skip} failed={fail}", flush=True)
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    summary["totals"] = {"gridded_now": total_new, "already_present": total_skip, "failed": total_fail}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "grid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"grid_nexrad done: new={total_new} skipped={total_skip} failed={total_fail} in {summary['elapsed_s']}s", flush=True)
    return 1 if total_fail and not (total_new or total_skip) else 0


if __name__ == "__main__":
    sys.exit(main())

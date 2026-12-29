#!/usr/bin/env python3
"""Automated MRMS historical storm-catalog discovery and stratification (Wave 2a.4 / R4).

Scans the public NOAA MRMS AWS S3 archive (`s3://noaa-mrms-pds/CONUS/`, 2020-10-14 onward)
using a two-stage coarse-to-fine adaptive schedule:
  1. Coarse scout (`--coarse-minutes`, default 60m): lists each day's reflectivity keys once
     and probes hourly crops across the configured domain & site box.
  2. Fine episode framing (`--fine-minutes`, default 30m): refines any scout hit >= scout_dbz
     to pinpoint onset, peak, decay, site-box dBZ, echo footprint, and peak-time MESH /
     PrecipFlag regime (`squall_line`, `supercell`, `convective`, `stratiform`, `winter`).

Progress is persisted atomically in `<DATA_DIR>/historical/storm_discovery_scan.json` so
multi-year unattended scans can stop and resume cleanly. Selected top-N events are stratified
across meteorological seasons (`DJF`, `MAM`, `JJA`, `SON`) and storm regimes, guaranteed not
to overlap existing `events.json` entries, assigned the operational GOES-16/19 satellite
(with optional S3 bucket verification), and written atomically to
`<DATA_DIR>/historical/discovered_events.json` (auto-merged by `collector.py` `backfill`
and `mrms-backfill`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import collector as c  # noqa: E402
import numpy as np  # noqa: E402

SEASONS = ("DJF", "MAM", "JJA", "SON")
REGIMES = ("supercell", "squall_line", "convective", "winter", "stratiform")


def meteorological_season(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def _site_center_and_box_deg() -> tuple[float, float, float, float]:
    lat_c = float(c.SITE_LAT) if c.SITE_LAT else 0.5 * (c.LAT_MIN + c.LAT_MAX)
    lon_c = float(c.SITE_LON) if c.SITE_LON else 0.5 * (c.LON_MIN + c.LON_MAX)
    box_km = float(os.environ.get("WEATHER_ML_SITE_BOX_KM", "50") or "50")
    dlat = box_km / 111.0
    dlon = box_km / max(1e-3, 111.0 * math.cos(math.radians(lat_c)))
    return lat_c, lon_c, dlat, dlon


def summarize_mrms_refl_crop(
    refl: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> dict:
    """Summarize domain and site-box reflectivity statistics from one cropped MRMS reflectivity array."""
    arr = np.asarray(refl, dtype=np.float32)
    # MRMS uses <= -90 / -999 for missing / no coverage; covered clear-air sub-zero values clamp to 0 dBZ.
    valid = np.isfinite(arr) & (arr > -90.0)
    n_tot = int(arr.size)
    n_val = int(valid.sum())
    if n_tot == 0 or n_val == 0:
        return {
            "valid_frac": 0.0,
            "domain_max_dbz": 0.0,
            "site_box_max_dbz": 0.0,
            "area_frac_ge20": 0.0,
            "area_frac_ge35": 0.0,
            "area_frac_ge45": 0.0,
        }
    clean = np.where(valid, np.maximum(arr, 0.0), np.nan)
    vals = clean[valid]
    domain_max = float(np.max(vals))
    area20 = float(np.mean(vals >= 20.0))
    area35 = float(np.mean(vals >= 35.0))
    area45 = float(np.mean(vals >= 45.0))

    lat_c, lon_c, dlat, dlon = _site_center_and_box_deg()
    lat_1d = np.asarray(lat, dtype=np.float32)
    lon_1d = np.asarray(lon, dtype=np.float32)
    li = np.where(np.abs(lat_1d - lat_c) <= dlat)[0]
    lj = np.where(np.abs(lon_1d - lon_c) <= dlon)[0]
    site_max = 0.0
    if li.size > 0 and lj.size > 0:
        sbox = clean[np.ix_(li, lj)]
        if np.isfinite(sbox).any():
            site_max = float(np.nanmax(sbox))

    return {
        "valid_frac": round(n_val / n_tot, 4),
        "domain_max_dbz": round(domain_max, 2),
        "site_box_max_dbz": round(site_max, 2),
        "area_frac_ge20": round(area20, 4),
        "area_frac_ge35": round(area35, 4),
        "area_frac_ge45": round(area45, 4),
    }


def classify_storm_regime(
    *,
    month: int,
    peak_domain_dbz: float,
    peak_site_dbz: float,
    max_area_ge20: float,
    max_area_ge35: float,
    duration_ge35_hours: float,
    peak_mesh_mm: float = 0.0,
    frozen_precip_frac: float = 0.0,
) -> str:
    """Classify an MRMS storm episode into one of five meteorological regimes."""
    eff_peak = max(float(peak_domain_dbz), float(peak_site_dbz))
    if frozen_precip_frac >= 0.15 or (
        month in (12, 1, 2)
        and peak_mesh_mm < 5.0
        and eff_peak < 44.0
        and max_area_ge20 >= 0.12
    ):
        return "winter"
    if peak_mesh_mm >= 15.0 or (eff_peak >= 52.0 and max_area_ge35 < 0.18):
        return "supercell"
    if eff_peak >= 40.0 and (
        max_area_ge35 >= 0.08
        or (max_area_ge20 >= 0.25 and duration_ge35_hours >= 1.5)
    ):
        return "squall_line"
    if eff_peak >= 35.0:
        return "convective"
    return "stratiform"


def episode_priority_score(ep: dict) -> float:
    """Score candidate storm episodes, prioritizing storms that impact the site box."""
    site_dbz = float(ep.get("peak_site_box_dbz", 0.0))
    dom_dbz = float(ep.get("peak_domain_dbz", 0.0))
    a35 = float(ep.get("max_area_frac_ge35", 0.0))
    a20 = float(ep.get("max_area_frac_ge20", 0.0))
    dur35 = min(float(ep.get("duration_ge35_hours", 0.0)), 8.0)
    mesh = min(float(ep.get("peak_mesh_mm", 0.0)), 60.0)
    site_hit_bonus = 15.0 if site_dbz >= 35.0 else (7.0 if site_dbz >= 20.0 else 0.0)
    return round(
        site_hit_bonus
        + 1.6 * site_dbz
        + 0.6 * dom_dbz
        + 22.0 * a35
        + 6.0 * a20
        + 3.5 * dur35
        + 0.35 * mesh,
        3,
    )


def _nearest_key_in_day_list(
    day_entries: list[tuple[datetime, str]],
    target_utc: datetime,
    tolerance: timedelta = timedelta(minutes=12),
) -> tuple[datetime | None, str | None]:
    if not day_entries:
        return None, None
    best = None
    for ts, key in day_entries:
        d = abs(ts - target_utc)
        if d <= tolerance and (best is None or d < best[0]):
            best = (d, ts, key)
    return (best[1], best[2]) if best is not None else (None, None)


def scan_day_probes(
    day_utc: datetime,
    *,
    coarse_minutes: int = 60,
    fine_minutes: int = 30,
    scout_dbz: float = 25.0,
    workers: int = 6,
    list_day_fn=None,
    read_crop_fn=None,
) -> list[dict]:
    """Run two-stage coarse-to-fine MRMS reflectivity probing for one UTC date."""
    list_fn = list_day_fn or c.mrms_list_day
    crop_fn = read_crop_fn or c.read_mrms_crop
    refl_prod = c.MRMS_PRODUCTS["reflectivity"]
    day_start = datetime(day_utc.year, day_utc.month, day_utc.day, tzinfo=timezone.utc)
    entries = list_fn(refl_prod, day_start)
    if not entries:
        return []

    coarse_step = max(10, int(coarse_minutes))
    fine_step = max(10, min(coarse_step, int(fine_minutes)))
    coarse_targets = [
        day_start + timedelta(minutes=m)
        for m in range(0, 1440, coarse_step)
    ]

    probed: dict[str, dict] = {}

    def _probe_targets(targets: list[datetime]) -> list[dict]:
        todo: list[tuple[datetime, str]] = []
        seen_keys = set(probed.keys())
        for tgt in targets:
            actual_ts, key = _nearest_key_in_day_list(entries, tgt, tolerance=timedelta(minutes=max(12, fine_step // 2)))
            if key is not None and key not in seen_keys:
                seen_keys.add(key)
                todo.append((actual_ts, key))
        if not todo:
            return []

        def _one(item: tuple[datetime, str]) -> tuple[str, dict | None]:
            ts, k = item
            try:
                sub, lat, lon = crop_fn(k)
                stats = summarize_mrms_refl_crop(sub, lat, lon)
                stats["timestamp_utc"] = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
                return k, stats
            except Exception as exc:
                c.log(f"  storm-discover probe warning {k}: {type(exc).__name__}: {exc}")
                return k, None

        n_w = max(1, min(int(workers), len(todo)))
        if n_w == 1:
            results = [_one(it) for it in todo]
        else:
            with ThreadPoolExecutor(n_w) as ex:
                results = list(ex.map(_one, todo))
        added = []
        for k, st in results:
            if st is not None:
                probed[k] = st
                added.append(st)
        return added

    coarse_hits = _probe_targets(coarse_targets)
    # Stage B: refine any coarse probe exceeding scout_dbz at fine_minutes resolution
    active_coarse = [
        datetime.fromisoformat(st["timestamp_utc"].replace("Z", "+00:00"))
        for st in coarse_hits
        if max(float(st["domain_max_dbz"]), float(st["site_box_max_dbz"])) >= float(scout_dbz)
    ]
    if active_coarse and fine_step < coarse_step:
        fine_set: set[datetime] = set()
        radius_min = coarse_step
        for hit_ts in active_coarse:
            base_min = int((hit_ts - day_start).total_seconds() // 60)
            lo_m = max(0, ((base_min - radius_min) // fine_step) * fine_step)
            hi_m = min(1439, ((base_min + radius_min) // fine_step) * fine_step)
            for m in range(lo_m, hi_m + 1, fine_step):
                fine_set.add(day_start + timedelta(minutes=m))
        _probe_targets(sorted(fine_set))

    return sorted(probed.values(), key=lambda r: r["timestamp_utc"])


def build_episodes_from_probes(
    probes: list[dict],
    *,
    active_dbz: float = 25.0,
    min_peak_dbz: float = 35.0,
    include_stratiform_winter: bool = True,
    merge_gap_hours: float = 3.0,
    fine_step_hours: float = 0.5,
    enrich_peak_fn=None,
) -> list[dict]:
    """Cluster chronologically sorted probe records into distinct storm episodes and classify regime."""
    if not probes:
        return []
    ordered = sorted(probes, key=lambda p: p["timestamp_utc"])
    active = [
        p for p in ordered
        if max(float(p.get("domain_max_dbz", 0.0)), float(p.get("site_box_max_dbz", 0.0))) >= float(active_dbz)
    ]
    if not active:
        return []

    gap_td = timedelta(hours=float(merge_gap_hours))
    clusters: list[list[dict]] = [[active[0]]]
    for p in active[1:]:
        t_prev = datetime.fromisoformat(clusters[-1][-1]["timestamp_utc"].replace("Z", "+00:00"))
        t_curr = datetime.fromisoformat(p["timestamp_utc"].replace("Z", "+00:00"))
        if (t_curr - t_prev) <= gap_td:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    episodes: list[dict] = []
    for cl in clusters:
        peak_rec = max(
            cl,
            key=lambda r: (float(r.get("site_box_max_dbz", 0.0)), float(r.get("domain_max_dbz", 0.0))),
        )
        peak_dom = max(float(r.get("domain_max_dbz", 0.0)) for r in cl)
        peak_site = max(float(r.get("site_box_max_dbz", 0.0)) for r in cl)
        eff_peak = max(peak_dom, peak_site)
        max_a20 = max(float(r.get("area_frac_ge20", 0.0)) for r in cl)
        max_a35 = max(float(r.get("area_frac_ge35", 0.0)) for r in cl)
        max_a45 = max(float(r.get("area_frac_ge45", 0.0)) for r in cl)

        t_first = datetime.fromisoformat(cl[0]["timestamp_utc"].replace("Z", "+00:00"))
        t_last = datetime.fromisoformat(cl[-1]["timestamp_utc"].replace("Z", "+00:00"))
        t_peak = datetime.fromisoformat(peak_rec["timestamp_utc"].replace("Z", "+00:00"))
        n_ge35 = sum(
            1 for r in cl
            if max(float(r.get("domain_max_dbz", 0.0)), float(r.get("site_box_max_dbz", 0.0))) >= 35.0
        )
        dur35_h = round(n_ge35 * float(fine_step_hours), 2)

        qualifies_conv = eff_peak >= float(min_peak_dbz)
        qualifies_strat_win = (
            include_stratiform_winter
            and eff_peak >= max(25.0, float(min_peak_dbz) - 9.0)
            and (max_a20 >= 0.22 or t_peak.month in (12, 1, 2))
        )
        if not (qualifies_conv or qualifies_strat_win):
            continue

        peak_mesh_mm = 0.0
        frozen_frac = 0.0
        if enrich_peak_fn is not None:
            try:
                aux = enrich_peak_fn(t_peak) or {}
                peak_mesh_mm = float(aux.get("peak_mesh_mm", 0.0) or 0.0)
                frozen_frac = float(aux.get("frozen_precip_frac", 0.0) or 0.0)
            except Exception as exc:
                c.log(f"  storm-discover peak aux warning {t_peak.isoformat()}: {type(exc).__name__}: {exc}")

        regime = classify_storm_regime(
            month=t_peak.month,
            peak_domain_dbz=peak_dom,
            peak_site_dbz=peak_site,
            max_area_ge20=max_a20,
            max_area_ge35=max_a35,
            duration_ge35_hours=dur35_h,
            peak_mesh_mm=peak_mesh_mm,
            frozen_precip_frac=frozen_frac,
        )
        if not qualifies_conv and regime not in ("winter", "stratiform"):
            continue

        ep = {
            "onset_utc": t_first.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "peak_utc": t_peak.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_utc": t_last.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "season": meteorological_season(t_peak.month),
            "regime": regime,
            "peak_domain_dbz": round(peak_dom, 2),
            "peak_site_box_dbz": round(peak_site, 2),
            "max_area_frac_ge20": round(max_a20, 4),
            "max_area_frac_ge35": round(max_a35, 4),
            "max_area_frac_ge45": round(max_a45, 4),
            "duration_ge35_hours": dur35_h,
            "peak_mesh_mm": round(peak_mesh_mm, 2),
            "frozen_precip_frac": round(frozen_frac, 4),
            "probes_in_cluster": len(cl),
        }
        ep["priority_score"] = episode_priority_score(ep)
        episodes.append(ep)
    return episodes


def probe_peak_aux_products(peak_utc: datetime, *, nearest_fn=None, read_crop_fn=None) -> dict:
    """Fetch 1 peak-time MESH_00.50 and PrecipFlag_00.00 crop to distinguish hail supercells and winter snow/ice."""
    n_fn = nearest_fn or c.mrms_nearest
    crop_fn = read_crop_fn or c.read_mrms_crop
    peak_mesh = 0.0
    frozen_frac = 0.0

    _ts_m, key_m = n_fn(c.MRMS_PRODUCTS["mesh"], peak_utc)
    if key_m:
        sub_m, _la, _lo = crop_fn(key_m)
        vm = sub_m[np.isfinite(sub_m) & (sub_m >= 0.0)]
        if vm.size > 0:
            peak_mesh = float(np.max(vm))

    _ts_f, key_f = n_fn(c.MRMS_PRODUCTS["precip_flag"], peak_utc)
    if key_f:
        sub_f, _la, _lo = crop_fn(key_f)
        vf = sub_f[np.isfinite(sub_f) & (sub_f >= 0)]
        if vf.size > 0:
            precip_px = vf[vf > 0]
            if precip_px.size > 0:
                # MRMS PrecipFlag codes: 3 = snow, 7 = cold stratiform/freezing, 91 = frozen/ice
                frozen = np.isin(precip_px.astype(np.int32), [3, 7, 91])
                frozen_frac = float(np.mean(frozen))

    return {"peak_mesh_mm": peak_mesh, "frozen_precip_frac": frozen_frac}


def episode_to_event_entry(
    ep: dict,
    *,
    lead_pad_hours: int = 3,
    tail_pad_hours: int = 2,
    min_hours: int = 8,
    max_hours: int = 24,
    probe_goes_s3: bool = False,
    select_sat_fn=None,
    used_names: set[str] | None = None,
) -> dict:
    """Frame a storm episode into a collector-compatible event dictionary."""
    onset = datetime.fromisoformat(ep["onset_utc"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(ep["end_utc"].replace("Z", "+00:00"))
    raw_start = onset - timedelta(hours=max(1, int(lead_pad_hours)))
    aligned_start = raw_start.replace(minute=0, second=0, microsecond=0)
    if aligned_start < c.MRMS_START:
        aligned_start = c.MRMS_START.replace(minute=0, second=0, microsecond=0)

    span_hours = math.ceil(max(0.0, (end - aligned_start).total_seconds()) / 3600.0) + max(1, int(tail_pad_hours))
    hours = max(int(min_hours), min(int(max_hours), int(span_hours)))

    sat_fn = select_sat_fn or c.select_goes_satellite
    sat = int(sat_fn(aligned_start, probe_s3=probe_goes_s3))
    regime = str(ep.get("regime") or "convective")
    base_name = f"{aligned_start:%Y-%m-%d}_{regime}_{aligned_start:%H}z"
    name = base_name
    if used_names is not None:
        idx = 2
        while name in used_names:
            name = f"{base_name}_{idx}"
            idx += 1
        used_names.add(name)

    return {
        "name": name,
        "sat": sat,
        "start": aligned_start.strftime("%Y-%m-%dT%H:%M"),
        "hours": hours,
        "label": regime,
        "discovery": {
            "season": ep.get("season"),
            "regime": regime,
            "peak_utc": ep.get("peak_utc"),
            "peak_site_box_dbz": ep.get("peak_site_box_dbz"),
            "peak_domain_dbz": ep.get("peak_domain_dbz"),
            "max_area_frac_ge20": ep.get("max_area_frac_ge20"),
            "max_area_frac_ge35": ep.get("max_area_frac_ge35"),
            "duration_ge35_hours": ep.get("duration_ge35_hours"),
            "peak_mesh_mm": ep.get("peak_mesh_mm"),
            "priority_score": ep.get("priority_score"),
        },
    }


def select_stratified_events(
    episodes: list[dict],
    *,
    existing_events: list[dict] | None = None,
    target_total_events: int = 100,
    min_gap_hours: float = 6.0,
    lead_pad_hours: int = 3,
    tail_pad_hours: int = 2,
    min_hours: int = 8,
    max_hours: int = 24,
    probe_goes_s3: bool = False,
    select_sat_fn=None,
) -> list[dict]:
    """Select non-overlapping storm events up to `target_total_events`, stratified by season and regime."""
    curated = list(existing_events or [])
    budget_new = max(0, int(target_total_events) - len(curated))
    if budget_new == 0 or not episodes:
        return []

    # Bucket candidates by (season, regime), sorted within each bucket by descending priority_score
    buckets: dict[tuple[str, str], list[dict]] = {}
    for ep in episodes:
        bkey = (str(ep.get("season") or "MAM"), str(ep.get("regime") or "convective"))
        buckets.setdefault(bkey, []).append(ep)
    for bkey in buckets:
        buckets[bkey].sort(key=lambda r: (-float(r.get("priority_score", 0.0)), r.get("peak_utc", "")))

    # Deterministic bucket rotation ordered by regime priority across all 4 meteorological seasons
    bucket_order: list[tuple[str, str]] = [
        (season, regime)
        for regime in REGIMES
        for season in SEASONS
        if (season, regime) in buckets
    ]
    for extra_key in sorted(buckets.keys()):
        if extra_key not in bucket_order:
            bucket_order.append(extra_key)

    accepted_all: list[dict] = list(curated)
    selected_new: list[dict] = []
    used_names: set[str] = {str(ev.get("name")) for ev in curated if ev.get("name")}
    cursors: dict[tuple[str, str], int] = {k: 0 for k in bucket_order}

    made_progress = True
    while len(selected_new) < budget_new and made_progress:
        made_progress = False
        for bkey in bucket_order:
            if len(selected_new) >= budget_new:
                break
            blist = buckets[bkey]
            idx = cursors[bkey]
            while idx < len(blist):
                cand_ep = blist[idx]
                idx += 1
                cand_ev = episode_to_event_entry(
                    cand_ep,
                    lead_pad_hours=lead_pad_hours,
                    tail_pad_hours=tail_pad_hours,
                    min_hours=min_hours,
                    max_hours=max_hours,
                    probe_goes_s3=False,  # probe GOES S3 only after non-overlap check passes
                    select_sat_fn=select_sat_fn,
                )
                if any(c.events_overlap(cand_ev, prev, buffer_hours=min_gap_hours) for prev in accepted_all):
                    continue
                if probe_goes_s3:
                    sat_fn = select_sat_fn or c.select_goes_satellite
                    start_dt = datetime.fromisoformat(cand_ev["start"]).replace(tzinfo=timezone.utc)
                    cand_ev["sat"] = int(sat_fn(start_dt, probe_s3=True))
                # Ensure unique name
                nm = cand_ev["name"]
                s_idx = 2
                while nm in used_names:
                    nm = f"{cand_ev['name']}_{s_idx}"
                    s_idx += 1
                cand_ev["name"] = nm
                used_names.add(nm)

                accepted_all.append(cand_ev)
                selected_new.append(cand_ev)
                made_progress = True
                break
            cursors[bkey] = idx

    selected_new.sort(key=lambda ev: ev["start"])
    return selected_new


def _scan_config_signature(coarse_minutes: int, fine_minutes: int, scout_dbz: float) -> str:
    raw = (
        f"{c.LAT_MIN:.4f},{c.LAT_MAX:.4f},{c.LON_MIN:.4f},{c.LON_MAX:.4f}|"
        f"{c.SITE_LAT},{c.SITE_LON}|{int(coarse_minutes)}|{int(fine_minutes)}|{float(scout_dbz):.1f}"
    )
    return hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def _existing_live_dates(data_dir: Path) -> set[str]:
    live_root = data_dir / "live"
    if not live_root.is_dir():
        return set()
    out: set[str] = set()
    for d in live_root.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9]"):
        if (d / "mrms").is_dir() and any(not p.name.startswith(".") for p in (d / "mrms").glob("*.npz")):
            out.add("-".join(d.parts[-3:]))
    return out


def discover_storm_catalog(
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    target_events: int = 100,
    min_peak_dbz: float = 35.0,
    coarse_minutes: int = 60,
    fine_minutes: int = 30,
    min_gap_hours: float = 6.0,
    max_days_this_run: int | None = None,
    workers: int = 6,
    include_stratiform_winter: bool = True,
    enrich_aux_at_peak: bool = True,
    probe_goes_s3: bool = True,
    include_live_days: bool = False,
    output_path: Path | None = None,
    ledger_path: Path | None = None,
    checkpoint_every_days: int = 3,
    list_day_fn=None,
    read_crop_fn=None,
    nearest_fn=None,
    select_sat_fn=None,
) -> dict:
    """Scan MRMS archive (resumable), select season/regime-stratified top-N events, and write catalog atomically."""
    s_date = start_date or date(2020, 10, 15)
    e_date = end_date or (c.utcnow().date() - timedelta(days=1))
    if s_date < c.MRMS_START.date():
        s_date = c.MRMS_START.date()
    if e_date < s_date:
        raise SystemExit(f"discover-storms: end_date ({e_date}) precedes start_date ({s_date})")

    scout_dbz = max(20.0, min(25.0, float(min_peak_dbz) - 10.0))
    sig = _scan_config_signature(coarse_minutes, fine_minutes, scout_dbz)
    led_file = ledger_path or (c.DATA / "historical" / "storm_discovery_scan.json")
    out_file = output_path or c.discovered_events_path()

    scanned_days: dict[str, list[dict]] = {}
    if led_file.is_file():
        try:
            prev_led = json.loads(led_file.read_text(encoding="utf-8"))
            if prev_led.get("config_signature") == sig and isinstance(prev_led.get("scanned_days"), dict):
                scanned_days = {str(k): list(v) for k, v in prev_led["scanned_days"].items()}
                c.log(f"storm-discover: resumed ledger with {len(scanned_days)} previously scanned days ({led_file})")
        except Exception as exc:
            c.log(f"storm-discover: ignoring unreadable ledger {led_file}: {exc}")

    curated_events = c.load_events_catalog(allow_missing_base=True, include_discovered=False)
    live_dates = set() if include_live_days else _existing_live_dates(c.DATA)

    def _save_ledger() -> None:
        doc = {
            "config_signature": sig,
            "updated_utc": c.utcnow().isoformat(),
            "bbox": {"lat_min": c.LAT_MIN, "lat_max": c.LAT_MAX, "lon_min": c.LON_MIN, "lon_max": c.LON_MAX},
            "coarse_minutes": int(coarse_minutes),
            "fine_minutes": int(fine_minutes),
            "scout_dbz": scout_dbz,
            "scanned_day_count": len(scanned_days),
            "scanned_days": scanned_days,
        }
        c.atomic_write_text(led_file, json.dumps(doc, indent=2) + "\n")

    # Iterate newest-to-oldest so recent GOES-19 / GOES-16 storms populate quickly on partial runs
    all_dates: list[date] = []
    cur = e_date
    while cur >= s_date:
        ds = cur.isoformat()
        if ds not in live_dates:
            all_dates.append(cur)
        cur -= timedelta(days=1)

    newly_scanned = 0
    probed_days_since_ckpt = 0
    for d_obj in all_dates:
        ds = d_obj.isoformat()
        if ds in scanned_days:
            continue
        if max_days_this_run is not None and newly_scanned >= int(max_days_this_run):
            break
        day_dt = datetime(d_obj.year, d_obj.month, d_obj.day, tzinfo=timezone.utc)
        day_probes = scan_day_probes(
            day_dt,
            coarse_minutes=coarse_minutes,
            fine_minutes=fine_minutes,
            scout_dbz=scout_dbz,
            workers=workers,
            list_day_fn=list_day_fn,
            read_crop_fn=read_crop_fn,
        )
        scanned_days[ds] = day_probes
        newly_scanned += 1
        if day_probes:
            probed_days_since_ckpt += 1
            if probed_days_since_ckpt >= max(1, int(checkpoint_every_days)):
                _save_ledger()
                probed_days_since_ckpt = 0
                c.log(f"storm-discover: scanned {newly_scanned} new days (total ledger days={len(scanned_days)}; last={ds})")

    if newly_scanned > 0 or not led_file.is_file():
        _save_ledger()

    # Combine probes across all scanned dates within [s_date, e_date] so midnight-spanning storms merge cleanly
    window_probes: list[dict] = []
    for ds, plist in scanned_days.items():
        try:
            d_parsed = date.fromisoformat(ds)
        except ValueError:
            continue
        if s_date <= d_parsed <= e_date:
            window_probes.extend(plist)

    enrich_fn = (
        (lambda pk_dt: probe_peak_aux_products(pk_dt, nearest_fn=nearest_fn, read_crop_fn=read_crop_fn))
        if enrich_aux_at_peak
        else None
    )
    episodes = build_episodes_from_probes(
        window_probes,
        active_dbz=scout_dbz,
        min_peak_dbz=min_peak_dbz,
        include_stratiform_winter=include_stratiform_winter,
        fine_step_hours=max(10, int(fine_minutes)) / 60.0,
        enrich_peak_fn=enrich_fn,
    )
    selected = select_stratified_events(
        episodes,
        existing_events=curated_events,
        target_total_events=target_events,
        min_gap_hours=min_gap_hours,
        probe_goes_s3=probe_goes_s3,
        select_sat_fn=select_sat_fn,
    )

    by_season: dict[str, int] = {}
    by_regime: dict[str, int] = {}
    for ev in selected:
        disc = ev.get("discovery") or {}
        sn = str(disc.get("season") or "unknown")
        rg = str(disc.get("regime") or ev.get("label") or "unknown")
        by_season[sn] = by_season.get(sn, 0) + 1
        by_regime[rg] = by_regime.get(rg, 0) + 1

    catalog_doc = {
        "generated_utc": c.utcnow().isoformat(),
        "start_date": s_date.isoformat(),
        "end_date": e_date.isoformat(),
        "scanned_days": len(scanned_days),
        "newly_scanned_days_this_run": newly_scanned,
        "candidate_episodes": len(episodes),
        "curated_events_preserved": len(curated_events),
        "discovered_events_selected": len(selected),
        "effective_total_events": len(curated_events) + len(selected),
        "counts_by_season": by_season,
        "counts_by_regime": by_regime,
        "events": selected,
    }
    c.atomic_write_text(out_file, json.dumps(catalog_doc, indent=2) + "\n")
    c.log(
        f"storm-discover done: candidate_episodes={len(episodes)} selected={len(selected)} "
        f"(+ {len(curated_events)} curated = {len(curated_events) + len(selected)} total) "
        f"seasons={by_season} regimes={by_regime} -> {out_file}"
    )
    return catalog_doc


def parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start-date", default=os.environ.get("STORM_DISCOVERY_START_DATE", "2020-10-15"),
                    help="earliest UTC date (YYYY-MM-DD) to scan in MRMS (default: 2020-10-15)")
    ap.add_argument("--end-date", default=os.environ.get("STORM_DISCOVERY_END_DATE", ""),
                    help="latest UTC date (YYYY-MM-DD) to scan (default: yesterday UTC)")
    ap.add_argument("--target-events", type=int,
                    default=int(os.environ.get("STORM_DISCOVERY_TARGET_EVENTS", "100")),
                    help="target combined event count across curated + discovered catalogs (default: 100)")
    ap.add_argument("--min-dbz", type=float,
                    default=float(os.environ.get("STORM_DISCOVERY_MIN_DBZ", "35.0")),
                    help="minimum peak dBZ for convective storm episodes (default: 35.0)")
    ap.add_argument("--coarse-minutes", type=int,
                    default=int(os.environ.get("STORM_DISCOVERY_COARSE_MINUTES", "60")),
                    help="Stage-A scout probe interval in minutes (default: 60)")
    ap.add_argument("--fine-minutes", type=int,
                    default=int(os.environ.get("STORM_DISCOVERY_FINE_MINUTES", "30")),
                    help="Stage-B episode refinement interval in minutes (default: 30)")
    ap.add_argument("--min-gap-hours", type=float, default=6.0,
                    help="minimum separation in hours between selected event windows (default: 6.0)")
    ap.add_argument("--max-days", type=int,
                    default=(int(os.environ["STORM_DISCOVERY_MAX_DAYS"]) if os.environ.get("STORM_DISCOVERY_MAX_DAYS") else None),
                    help="optional cap on newly scanned days in one run (resumes via storm_discovery_scan.json)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("STORM_DISCOVERY_WORKERS", "6")),
                    help="parallel S3 GRIB2 probe threads per day (default: 6)")
    ap.add_argument("--no-stratiform-winter", action="store_true",
                    help="restrict strictly to >= min-dbz convective storms without lower-dBZ winter/stratiform quota")
    ap.add_argument("--no-peak-aux", action="store_true",
                    help="skip peak-time MESH and PrecipFlag regime enrichment probes")
    ap.add_argument("--no-goes-probe", action="store_true",
                    help="assign GOES-16/19 strictly by cutover timestamp without S3 bucket verification")
    ap.add_argument("--include-live-days", action="store_true",
                    help="also scan dates already present under <DATA_DIR>/live/")
    ap.add_argument("--output", default="",
                    help="optional override path for discovered events JSON (default: <DATA_DIR>/historical/discovered_events.json)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_cli(argv)
    s_dt = date.fromisoformat(args.start_date) if args.start_date else None
    e_dt = date.fromisoformat(args.end_date) if args.end_date else None
    out_p = Path(args.output) if args.output else None
    discover_storm_catalog(
        start_date=s_dt,
        end_date=e_dt,
        target_events=args.target_events,
        min_peak_dbz=args.min_dbz,
        coarse_minutes=args.coarse_minutes,
        fine_minutes=args.fine_minutes,
        min_gap_hours=args.min_gap_hours,
        max_days_this_run=args.max_days,
        workers=args.workers,
        include_stratiform_winter=not args.no_stratiform_winter,
        enrich_aux_at_peak=not args.no_peak_aux,
        probe_goes_s3=not args.no_goes_probe,
        include_live_days=args.include_live_days,
        output_path=out_p,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

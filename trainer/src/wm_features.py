"""Shared train/serve surface, GOES ABI, and upstream/motion radar feature builders (`Wave 3` `R12`)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import wm_config as cfg
import advection as adv
from wm_data import (
    BOX_KM,
    HIST_OFFSETS,
    LAT0,
    LON0,
    MIN_PRECIP_WINDOW_60_SLOTS,
    MULTISCALE_BOX_KM,
    NLAT,
    NLON,
    OUT_H,
    OUT_W,
    RADAR_FWD_OFFSETS,
    RADAR_HIST_OFFSETS,
    REFL_MAX_CLIP,
    SITE_LAT,
    SITE_LON,
    SLOT,
    STAGE1_MULTISCALE_TARGETS,
    STAGE1_TARGETS,
    STEP,
    TRAIN_RADAR_LAG10_PROB,
    WET_DBZ_THRESHOLD,
    _radar_box_max_dbz,
    extra_site_box_slices,
    is_site_radar_valid,
    radar_km_per_pixel,
    resized_site_box_slices,
)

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
    """Exact `(r0, r1, c0, c1)` pixel boxes on the aligned `(OUT_H, OUT_W)` GOES/MRMS grid (`#7` / `R8`)."""
    box_slices, _ring_masks = _radar_geometry_masks()
    out = {}
    for k, (rs, cs, _ntot) in box_slices.items():
        r0 = int(rs.start or 0)
        r1 = int(rs.stop or 0)
        c0 = int(cs.start or 0)
        c1 = int(cs.stop or 0)
        out[k] = (max(r0, 0), min(r1, OUT_H), max(c0, 0), min(c1, OUT_W))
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
    memo: dict | None = None,
) -> dict[str, tuple[float, float, float, float]]:
    if not is_site_radar_valid(r) or r is None or "refl" not in r:
        return {}
    cached_inline = r.get("_spatial_stats")
    if isinstance(cached_inline, dict):
        return cached_inline
    ck_raw = r.get("_cache_key")
    memo_key = f"ck:{ck_raw}" if ck_raw is not None else None
    if memo is not None and memo_key is not None and memo_key in memo:
        return memo[memo_key]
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
    if isinstance(r, dict):
        r["_spatial_stats"] = stats
    if memo is not None and memo_key is not None:
        if len(memo) >= 4096:
            memo.clear()
        memo[memo_key] = stats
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


def build_stage1_anchor_helpers(r0: dict | None, adv_fc: dict | None) -> dict[str, float]:
    """Shared multi-scale persistence & semi-Lagrangian advection helper columns (prefixed with `_` so schema_hash is untouched)."""
    r0_ok = is_site_radar_valid(r0) and r0 is not None
    p_prate = (
        max(0.0, float(r0["site_prate_max"]))
        if (r0_ok and r0 is not None and "site_prate_max" in r0 and math.isfinite(float(r0["site_prate_max"])))
        else np.nan
    )
    helpers: dict[str, float] = {
        "_persist_prate_t0": p_prate,
        "_persist_refl_5km_t0": _radar_box_max_dbz(r0, "5km") if r0_ok else np.nan,
        "_persist_refl_25km_t0": _radar_box_max_dbz(r0, "25km") if r0_ok else np.nan,
    }
    adv_avail = isinstance(adv_fc, dict) and bool(adv_fc.get("available"))
    adv_site = (adv_fc.get("site") or {}) if adv_avail and isinstance(adv_fc, dict) else {}
    for lead in (30, 60):
        ar = adv_site.get(f"site_refl_max_{lead}")
        ap = adv_site.get(f"site_prate_max_{lead}")
        helpers[f"_advect_refl_{lead}"] = float(ar) if (ar is not None and math.isfinite(float(ar))) else np.nan
        helpers[f"_advect_prate_{lead}"] = float(ap) if (ap is not None and math.isfinite(float(ap))) else np.nan
        for tag, _hkm in MULTISCALE_BOX_KM:
            ax = adv_site.get(f"site_{tag}_refl_max_{lead}")
            helpers[f"_advect_refl_{tag}_{lead}"] = float(ax) if (ax is not None and math.isfinite(float(ax))) else np.nan
    a5_30 = helpers["_advect_refl_5km_30"]
    a5_60 = helpers["_advect_refl_5km_60"]
    fin_a5 = [v for v in (a5_30, a5_60) if math.isfinite(v)]
    helpers["_advect_refl_5km_max60"] = float(max(fin_a5)) if fin_a5 else np.nan
    return helpers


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
                "_persist_refl_5km_t0",
                "_persist_refl_25km_t0",
                "_radar_lag_min",
                "_legacy_doy_sin",
                "_legacy_doy_cos",
                "_advect_refl_30",
                "_advect_refl_60",
                "_advect_prate_30",
                "_advect_prate_60",
                "_advect_refl_5km_30",
                "_advect_refl_5km_60",
                "_advect_refl_25km_30",
                "_advect_refl_25km_60",
                "_advect_refl_5km_max60",
                *STAGE1_TARGETS,
                *STAGE1_MULTISCALE_TARGETS,
                "y_refl_5km_max60",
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
    extra_boxes = extra_site_box_slices()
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
            extra_box_slices=extra_boxes,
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
        f.update(build_stage1_anchor_helpers(sel["r0"], adv_fc))
        f["_radar_lag_min"] = float(sel["lag_min"]) if sel["lag_min"] is not None else np.nan
        legacy_doy = compute_legacy_doy_features(s["t"])
        f["_legacy_doy_sin"] = legacy_doy["doy_sin"]
        f["_legacy_doy_cos"] = legacy_doy["doy_cos"]
        for lead in (30, 60):
            r = _radar_of(s, lead)
            f[f"y_refl_{lead}"] = max(0.0, float(r["site_refl_max"])) if r is not None else np.nan
            f[f"y_prate_{lead}"] = (
                max(0.0, float(r["site_prate_max"]))
                if (r is not None and "site_prate_max" in r and math.isfinite(float(r["site_prate_max"])))
                else np.nan
            )
            f[f"y_refl_5km_{lead}"] = _radar_box_max_dbz(r, "5km") if r is not None else np.nan
            f[f"y_refl_25km_{lead}"] = _radar_box_max_dbz(r, "25km") if r is not None else np.nan
        fwd_5km = [
            v
            for fwd_lead in RADAR_FWD_OFFSETS
            if math.isfinite(v := _radar_box_max_dbz(_radar_of(s, fwd_lead), "5km"))
        ]
        f["y_refl_5km_max60"] = float(max(fwd_5km)) if len(fwd_5km) >= MIN_PRECIP_WINDOW_60_SLOTS else np.nan
        f["_radar_src"] = str(s.get("radar_src", "mrms"))
        f["group"] = s["group"]
        rows.append(f)
    return pd.DataFrame(rows)


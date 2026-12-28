#!/usr/bin/env python
r"""Hourly live inference + retrospective scoring for the weather-ML models on the GPU host.

Runs entirely on CPU (CUDA is hidden before torch is imported) so LM Studio keeps the RTX 3080.

Each run:
  1. Forecast: latest live GOES-19 4-frame sequence (t-30,-20,-10,t0) + surface obs ->
     Stage 1 LightGBM (site max refl / precip rate at +30/+60 + exceedance probabilities)
     and Stage 2 U-Net (+30/+60 reflectivity maps, +30 precip map). Appended to
     logs\inference_forecasts.jsonl once per unique t0 slot; predicted grids cached in
     cache\live_preds\.
  2. Score: for every forecast whose t0+30 / t0+60 MRMS frame now exists, append scores
     (model vs actual vs persistence) to logs\inference_scores.jsonl, keyed by (t0, horizon).
  3. Anomalies -> logs\inference_anomalies.jsonl (deduplicated).
  4. Rollup -> logs\inference_latest_rollup.json (overall and wet-only >=20 dBZ aggregates).

Active checkpoints are resolved from checkpoints\current.json (falling back to legacy
checkpoints\stage1_lgbm and checkpoints\stage2_unet\best.pt). Feature construction,
schema checks, Stage 1 prediction, radar caching, site box and the U-Net architecture
are imported directly from train_weather.py so inference cannot drift from training.

Usage: python infer_live.py [--backfill-score-recent] [--force]
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the GPU / LM Studio's VRAM

import argparse
import datetime as dt
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_weather as tw  # noqa: E402
import advection as adv  # noqa: E402
try:
    import notify as wm_notify  # noqa: E402
except Exception:  # pragma: no cover - optional helper
    wm_notify = None  # type: ignore[assignment]

ROOT = tw.ROOT
LOGS = tw.LOGS
CKPT = tw.CKPT
LOCK = tw.CACHE / "train.lock"
PREDS = tw.CACHE / "live_preds"
FORECASTS = LOGS / "inference_forecasts.jsonl"
SCORES = LOGS / "inference_scores.jsonl"
ANOMALIES = LOGS / "inference_anomalies.jsonl"
ROLLUP = LOGS / "inference_latest_rollup.json"

SLOT = tw.SLOT
HIST_OFFSETS = tw.HIST_OFFSETS
HORIZONS = (30, 60)
STALE_GOES_MIN = 30
STALE_MRMS_MIN = 35
UNSCORED_GRACE_MIN = 90
LARGE_ERR_DBZ = 15.0
PRED_KEEP_H = 48

_RUN_ANOMALIES: list[dict] = []


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def iso(t: dt.datetime | None) -> str | None:
    return None if t is None else t.replace(microsecond=0).isoformat() + "Z"


def parse_iso(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)


def clean(v):
    """JSON-safe: numpy -> python, NaN/Inf -> None."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return round(f, 4) if math.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, Path):
        return str(v)
    return v


def read_jsonl(p: Path) -> list[dict]:
    out = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def append_jsonl(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(clean(rec), default=str) + "\n")


def write_json_atomic(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(clean(obj), indent=2, default=str), encoding="utf-8")
    tw._os_replace_with_retry(tmp, p)


# ------------------------------------------------------------------ anomalies
_EXISTING_ANOMALIES: set[str] | None = None


def anomaly_key(kind: str, t0: dt.datetime | None = None, horizon: int | None = None, now: dt.datetime | None = None) -> str:
    """Deduplication key: slot-scoped when t0 is given, UTC-hour-bucketed for run-level (t0=None) failures."""
    if t0 is not None:
        t_part = iso(t0) or "-"
    else:
        ts = now or utcnow()
        t_part = f"run_hour:{ts:%Y-%m-%dT%H}"
    return f"{kind}|{t_part}|{horizon if horizon is not None else '-'}"


def anomaly(kind: str, severity: str, details: dict, t0: dt.datetime | None = None, horizon: int | None = None) -> None:
    global _EXISTING_ANOMALIES
    now = utcnow()
    key = anomaly_key(kind, t0=t0, horizon=horizon, now=now)
    if _EXISTING_ANOMALIES is None:
        _EXISTING_ANOMALIES = {k for a in read_jsonl(ANOMALIES) if (k := a.get("key"))}
    if key in _EXISTING_ANOMALIES:
        return
    rec = {"timestamp_utc": iso(now), "t0_utc": iso(t0), "horizon_min": horizon, "severity": severity,
           "kind": kind, "details": clean(details), "key": key}
    append_jsonl(ANOMALIES, rec)
    _EXISTING_ANOMALIES.add(key)
    _RUN_ANOMALIES.append(rec)
    log(f"ANOMALY [{severity}] {kind}: {json.dumps(clean(details), default=str)[:300]}")


# ------------------------------------------------------------------ lock
def training_running() -> tuple[bool, str]:
    if not LOCK.exists():
        return False, ""
    try:
        age_h = (time.time() - LOCK.stat().st_mtime) / 3600
        txt = LOCK.read_text(encoding="ascii", errors="ignore").strip().splitlines()
        pid = int(txt[0].strip()) if txt and txt[0].strip().isdigit() else None
        started_unix: int | None = None
        for ln in txt[1:]:
            s_ln = ln.strip()
            if s_ln.startswith("started_unix=") and s_ln.split("=", 1)[1].isdigit():
                started_unix = int(s_ln.split("=", 1)[1])
                break
    except OSError:
        return True, "lock present"
    alive = True
    pid_verified = False
    reused_note = ""
    if pid is not None:
        try:
            import psutil  # optional
            pid_verified = True
            if not psutil.pid_exists(pid):
                alive = False
            else:
                proc = psutil.Process(pid)
                pname = (proc.name() or "").lower()
                if pname and not any(tok in pname for tok in ("python", "pwsh", "powershell")):
                    alive = False
                elif started_unix is not None:
                    try:
                        p_ctime = float(proc.create_time())
                        if p_ctime > float(started_unix) + 60.0:
                            alive = False
                            reused_note = ", pid_reused_newer_process"
                    except Exception:
                        pass
        except Exception as exc:
            if exc.__class__.__name__ == "NoSuchProcess":
                pid_verified = True
                alive = False
            else:
                pid_verified = False
                alive = True
    if not alive:
        return False, f"stale lock ignored (age {age_h:.1f} h, pid {pid}, alive False{reused_note})"
    if not pid_verified and age_h >= 4:
        return False, f"stale unverified lock ignored (age {age_h:.1f} h, pid {pid})"
    return True, f"train.lock held by PID {pid}, age {age_h * 60:.0f} min"


# ------------------------------------------------------------------ live data index
def live_days(root: Path, now: dt.datetime, back_days: int = 2) -> list[Path]:
    days = []
    for d in range(back_days, -1, -1):
        day = now - dt.timedelta(days=d)
        p = root / "live" / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}"
        if p.is_dir():
            days.append(p)
    return days


def index_live(root: Path, now: dt.datetime):
    goes: dict[dt.datetime, Path] = {}
    mrms: dict[dt.datetime, Path] = {}
    days = live_days(root, now, back_days=3)
    surf_files: list[Path] = []
    local_files: list[Path] = []
    for day in days:
        gd = day / "goes"
        if gd.is_dir():
            for f in gd.glob("*.npz"):
                if f.name.startswith("."):
                    continue
                s = tw.goes_slot(f.name)
                if s is not None:
                    goes[s] = f
        md = day / "mrms"
        if md.is_dir():
            for f in md.glob("*.npz"):
                if f.name.startswith("."):
                    continue
                s = tw.radar_slot(f.name)
                if s is not None:
                    mrms[s] = f
        # Prefer surface_asos_daily.csv per recent live day instead of rglob over 144 snapshots/day
        surf_files.extend(tw.live_day_surface_files(day))
        local_files.extend(sorted(p for p in day.glob("local_station*.jsonl") if not p.name.startswith(".")))
    return goes, mrms, surf_files, local_files, days


def site_box_resized():
    return tw.resized_site_box_slices()


def grid_stats(a: np.ndarray) -> dict:
    rs, cs = site_box_resized()
    box = a[rs, cs]
    box_fin = box[np.isfinite(box)]
    fin = a[np.isfinite(a)]
    return {
        "site_max": float(box_fin.max()) if box_fin.size else None,
        "site_mean": float(box_fin.mean()) if box_fin.size else None,
        "grid_max": float(fin.max()) if fin.size else None,
        "grid_mean": float(fin.mean()) if fin.size else None,
        "grid_frac_ge20": float((fin >= 20).mean()) if fin.size else None,
        "grid_frac_ge35": float((fin >= 35).mean()) if fin.size else None,
    }


def refl_for_compare(r: dict | None) -> np.ndarray:
    """Resized MRMS reflectivity clipped to [0, 85] dBZ while keeping uncovered/missing pixels as NaN."""
    if r is None or not tw.is_site_radar_valid(r):
        return np.full((tw.OUT_H, tw.OUT_W), np.nan, np.float32)
    a = r["refl"].astype(np.float32)
    return np.where(np.isfinite(a), np.clip(a, 0.0, tw.REFL_MAX_CLIP), np.nan)


# ------------------------------------------------------------------ models
class Models:
    def __init__(self, ckpt_root: Path | None = None):
        active = tw.resolve_active_checkpoints(ckpt_root or CKPT)
        s1_dir: Path = active["stage1_dir"]
        s2_best: Path = active["stage2_best"]
        summary_path: Path = active["summary_path"]

        self.errors: list[str] = []
        self.s1_bundle: dict | None = None
        self.s1: dict = {}
        self.feat_cols: list[str] = []
        self.s2 = None
        self.g_mean = self.g_std = None
        self.refl_scale = tw.REFL_SCALE
        self.prate_scale = tw.PRATE_SCALE
        self.meta = {
            "checkpoint_source": active.get("source"),
            "promoted_run_id": active.get("run_id"),
            "promoted_utc": active.get("promoted_utc"),
        }
        try:
            bundle = tw.load_stage1_bundle(s1_dir)
            self.s1_bundle = bundle
            self.s1 = bundle["models"]
            self.feat_cols = bundle["feat_cols"]
            self.meta["stage1_target_mode"] = bundle.get("target_mode")
            self.meta["stage1_schema_hash"] = bundle.get("schema_hash")
            self.meta["stage1_prob_models"] = sorted(bundle.get("prob_models", {}))
            if not self.s1:
                self.errors.append("no Stage 1 LightGBM models found")
        except Exception as e:
            self.errors.append(f"stage1 load failed: {e!r}")
        try:
            import torch
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
            ck = torch.load(s2_best, map_location="cpu", weights_only=False)
            UNet = tw.build_unet()
            m = UNet()
            m.load_state_dict(ck["model"])
            m.eval()
            self.s2 = m
            self.g_mean = np.asarray(ck["g_mean"], np.float32)
            self.g_std = np.asarray(ck["g_std"], np.float32)
            self.refl_scale = float(ck.get("refl_scale", tw.REFL_SCALE))
            self.prate_scale = float(ck.get("prate_scale", tw.PRATE_SCALE))
            self.meta["stage2_run_id"] = ck.get("run_id")
            self.meta["stage2_epoch"] = ck.get("epoch")
            self.meta["stage2_out_channels"] = list(ck.get("out_channels", []))
        except Exception as e:
            self.errors.append(f"stage2 load failed: {e!r}")
        try:
            st = s2_best.stat()
            self.meta["stage2_best_mtime_utc"] = iso(dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).replace(tzinfo=None))
            self.meta["stage2_best_bytes"] = st.st_size
        except OSError:
            pass
        try:
            summ = json.loads(summary_path.read_text(encoding="utf-8"))
            summ_promoted = (summ.get("promotion") or {}).get("promoted")
            matches_active = (
                (active.get("run_id") and summ.get("run_id") == active.get("run_id"))
                or (active.get("source") == "legacy" and summ_promoted is not False)
            )
            if matches_active:
                self.meta["summary_run_id"] = summ.get("run_id")
                self.meta["summary_smoke_test"] = summ.get("smoke_test")
            else:
                self.meta["latest_rejected_run_id"] = summ.get("run_id")
        except Exception:
            pass
        s1_files = sorted(s1_dir.glob("y_*.txt")) if s1_dir.is_dir() else []
        if s1_files:
            self.meta["stage1_mtime_utc"] = iso(dt.datetime.fromtimestamp(max(p.stat().st_mtime for p in s1_files), dt.timezone.utc).replace(tzinfo=None))
        run_tag = self.meta.get("promoted_run_id") or self.meta.get("stage2_run_id") or self.meta.get("summary_run_id") or "legacy"
        self.meta["model_version"] = f"{run_tag}@{self.meta.get('stage2_best_mtime_utc')}"


# ------------------------------------------------------------------ forecast
def build_stage1_row(
    frames,
    surf,
    local,
    t0,
    mrms_t0_native,
    mrms_m30_native=None,
    radar_trend_span_min: float = 30.0,
    *,
    radar_lag_min: int | float | None = None,
    adv_forecast: dict | None = None,
):
    """Thin alias forwarding directly to train_weather.build_feature_row (single shared implementation)."""
    return tw.build_feature_row(
        frames,
        surf,
        local,
        t0,
        mrms_t0_native,
        mrms_m30_native,
        radar_trend_span_min=radar_trend_span_min,
        radar_lag_min=radar_lag_min,
        adv_forecast=adv_forecast,
    )


def forecast_slot(t0, goes, mrms, surf, local, models: Models, reason: str) -> dict | None:
    seq = {o: t0 + dt.timedelta(minutes=o) for o in HIST_OFFSETS}
    missing = [iso(s) for s in seq.values() if s not in goes]
    if missing:
        anomaly("missing_goes_sequence", "warning", {"missing_slots": missing, "reason": reason}, t0)
        return None
    rec: dict = {
        "created_utc": iso(utcnow()),
        "t0_utc": iso(t0),
        "reason": reason,
        "goes_slots": {str(o): iso(s) for o, s in seq.items()},
        "goes_files": {str(o): goes[s].name for o, s in seq.items()},
        "model": models.meta,
        "device": "cpu",
    }
    frames = {o: tw.cached_goes(goes[s]) for o, s in seq.items()}

    # Select causal persistence radar using the shared selector (checks is_site_radar_valid so partial MRMS slots
    # lacking reflectivity automatically fall back to t0-10m or direct_* no-radar mode).
    _mrms_memo: dict[int, dict | None] = {}

    def _get_live_mrms(off_min: int) -> dict | None:
        k = int(off_min)
        if k not in _mrms_memo:
            s = t0 + dt.timedelta(minutes=k)
            _mrms_memo[k] = tw.cached_radar(mrms[s], "mrms") if s in mrms else None
        return _mrms_memo[k]

    sel = tw.select_persistence_radar(_get_live_mrms, prefer_lag_min=0, allow_lag10_fallback=True)
    r0 = sel["r0"]
    r0_off = sel["r0_offset_min"]
    r0_slot = (t0 + dt.timedelta(minutes=int(r0_off))) if r0_off is not None else None
    rm30 = sel["rm30"]
    rm30_off = sel["rm30_offset_min"]
    rm30_slot = (t0 + dt.timedelta(minutes=int(rm30_off))) if rm30_off is not None else None
    trend_span_min = float(sel["trend_span_min"])
    lag_min = int(sel["lag_min"]) if sel["lag_min"] is not None else None

    rec["mrms_t0_available"] = bool(tw.is_site_radar_valid(_get_live_mrms(0)))
    rec["mrms_t0_file_present"] = bool(t0 in mrms)
    rec["mrms_persistence_slot_utc"] = iso(r0_slot)
    rec["mrms_persistence_lag_min"] = lag_min
    rec["mrms_trend_base_slot_utc"] = iso(rm30_slot)
    rec["mrms_trend_span_min"] = int(trend_span_min) if rm30_slot is not None else None
    adv_grids: dict[str, np.ndarray] = {}
    adv_fc_for_s1: dict | None = None
    if r0 is not None:
        r0_refl_val = max(0.0, float(r0["site_refl_max"]))
        r0_prate_raw = float(r0["site_prate_max"]) if "site_prate_max" in r0 else float("nan")
        r0_prate_val = max(0.0, r0_prate_raw) if math.isfinite(r0_prate_raw) else None
        r0_valid_frac = float(r0["site_refl_valid"]) if "site_refl_valid" in r0 else None
        resized_stats = grid_stats(refl_for_compare(r0))
        rec["persistence_as_issued"] = {
            "available": True,
            "slot_utc": iso(r0_slot),
            "lag_min": lag_min,
            "site_refl_max_t0": r0_refl_val,
            "site_refl_valid_t0": r0_valid_frac,
            "site_prate_max_t0": r0_prate_val,
            "resized": resized_stats,
        }
        rec["persistence"] = {
            "site_refl_max_t0": r0_refl_val,
            "site_prate_max_t0": r0_prate_val,
            "resized": resized_stats,
        }
        try:
            r_adv_prev, r_adv_prev_off, adv_dt = adv.select_advection_prev_radar(
                _get_live_mrms, r0_off, tw.is_site_radar_valid
            )
            r_adv_prev_slot = (t0 + dt.timedelta(minutes=int(r_adv_prev_off))) if r_adv_prev_off is not None else None
            km_y, km_x = tw.radar_km_per_pixel()
            adv_fc = adv.forecast_advection_from_radar(
                r0,
                r_adv_prev,
                dt_motion_min=adv_dt,
                lag_min=lag_min or 0,
                horizons=HORIZONS,
                site_box_slices=site_box_resized(),
                km_per_px_y=km_y,
                km_per_px_x=km_x,
                refl_max_clip=tw.REFL_MAX_CLIP,
            )
            adv_fc_for_s1 = adv_fc
            adv_avail = bool(adv_fc.get("available"))
            adv_grids = dict(adv_fc.get("grids") or {}) if adv_avail else {}
            rec["advection_as_issued"] = {
                "available": adv_avail,
                "slot_utc": iso(r0_slot) if adv_avail else None,
                "prev_slot_utc": iso(r_adv_prev_slot) if adv_avail else None,
                "lag_min": lag_min if adv_avail else None,
                "motion": adv_fc.get("motion"),
                "site": adv_fc.get("site") if adv_avail else None,
                "resized": (
                    {
                        f"refl_p{h}": grid_stats(adv_grids[f"refl_p{h}"])
                        for h in HORIZONS
                        if f"refl_p{h}" in adv_grids
                    }
                    if adv_avail
                    else None
                ),
            }
        except Exception as e:
            adv_grids = {}
            adv_fc_for_s1 = {"available": False}
            anomaly("advection_baseline_error", "warning", {"error": repr(e)}, t0)
            rec["advection_as_issued"] = {
                "available": False,
                "slot_utc": None,
                "prev_slot_utc": None,
                "lag_min": None,
                "motion": None,
                "site": None,
                "resized": None,
                "error": repr(e),
            }
    else:
        rec["persistence_as_issued"] = {
            "available": False,
            "slot_utc": None,
            "lag_min": None,
            "site_refl_max_t0": None,
            "site_refl_valid_t0": None,
            "site_prate_max_t0": None,
            "resized": None,
        }
        rec["advection_as_issued"] = {
            "available": False,
            "slot_utc": None,
            "prev_slot_utc": None,
            "lag_min": None,
            "motion": None,
            "site": None,
            "resized": None,
        }

    # ---- Stage 1 (shared row builder + zero-downtime retired-doy shim + strict schema guard)
    s1_out = {}
    s1_prob_out = {}
    if models.s1_bundle is not None and models.s1:
        try:
            import pandas as pd
            row = build_stage1_row(
                frames,
                surf,
                local,
                t0,
                r0,
                rm30,
                radar_trend_span_min=trend_span_min,
                radar_lag_min=lag_min,
                adv_forecast=adv_fc_for_s1,
            )
            row_for_bundle = tw.supply_legacy_stage1_row(models.s1_bundle, row, t0)
            absent_cols = tw.check_stage1_schema(models.s1_bundle, row_for_bundle.keys())
            nan_cols = [
                c for c in models.feat_cols
                if c in row_for_bundle and (row_for_bundle[c] is None or not math.isfinite(float(row_for_bundle[c])))
            ]
            rec["stage1_absent_columns"] = absent_cols
            rec["stage1_nan_columns"] = nan_cols
            rec["stage1_missing_features"] = len(absent_cols) + len(nan_cols)
            if absent_cols:
                anomaly(
                    "feature_schema_mismatch",
                    "error",
                    {
                        "absent_columns": absent_cols[:30],
                        "absent_count": len(absent_cols),
                        "model_version": models.meta.get("model_version"),
                    },
                    t0,
                )
            else:
                df_row = pd.DataFrame([row_for_bundle])
                preds_df, probs_df = tw.predict_stage1_df(models.s1_bundle, df_row)
                for tgt, arr in preds_df.items():
                    if len(arr) and math.isfinite(float(arr[0])):
                        s1_out[tgt] = float(arr[0])
                for pname, arr in probs_df.items():
                    if len(arr) and math.isfinite(float(arr[0])):
                        s1_prob_out[pname] = float(arr[0])
        except Exception as e:
            anomaly("model_error", "error", {"stage": "stage1", "error": repr(e)}, t0)
    else:
        anomaly("model_error", "error", {"stage": "stage1", "error": "Stage 1 bundle not loaded"}, t0)
    rec["stage1"] = s1_out
    if s1_prob_out:
        rec["stage1_prob"] = s1_prob_out

    # ---- Stage 2
    s2_out = {}
    pred_path = None
    if models.s2 is not None:
        try:
            import torch
            x = torch.from_numpy(tw.normalize_goes_stack(frames, models.g_mean, models.g_std)[None])
            tstart = time.time()
            with torch.no_grad():
                p = models.s2(x).float().numpy()[0]
            s2_out["forward_s"] = round(time.time() - tstart, 3)
            refl30_raw = p[0] * models.refl_scale
            refl60_raw = p[1] * models.refl_scale
            prate30_raw = np.expm1(np.clip(p[2], -5.0, 5.0) * math.log1p(models.prate_scale))
            refl30 = np.clip(refl30_raw, 0.0, tw.REFL_MAX_CLIP)
            refl60 = np.clip(refl60_raw, 0.0, tw.REFL_MAX_CLIP)
            prate30 = np.clip(prate30_raw, 0.0, None)
            s2_out["refl_p30"] = grid_stats(refl30)
            s2_out["refl_p60"] = grid_stats(refl60)
            s2_out["prate_p30"] = grid_stats(prate30)
            s2_out["raw_min"] = {"refl_p30": float(np.min(refl30_raw)), "refl_p60": float(np.min(refl60_raw)), "prate_p30": float(np.min(prate30_raw))}
            s2_out["raw_max"] = {"refl_p30": float(np.max(refl30_raw)), "refl_p60": float(np.max(refl60_raw)), "prate_p30": float(np.max(prate30_raw))}
            s2_out["raw_log_prate_min"] = float(np.min(p[2]))
            finite = bool(np.isfinite(p).all())
            s2_out["finite"] = finite
            PREDS.mkdir(parents=True, exist_ok=True)
            pred_path = PREDS / f"{t0:%Y%m%d_%H%M}.npz"
            tmp = pred_path.with_name(f".{pred_path.name}.tmp.{os.getpid()}")
            extra_adv_npz = {
                f"adv_{k}": v.astype(np.float16)
                for k, v in adv_grids.items()
                if isinstance(v, np.ndarray)
            }
            with open(tmp, "wb") as fh:
                np.savez_compressed(
                    fh,
                    refl_p30=refl30.astype(np.float16),
                    refl_p60=refl60.astype(np.float16),
                    prate_p30=prate30.astype(np.float16),
                    t0_utc=iso(t0),
                    model_version=str(models.meta.get("model_version")),
                    **extra_adv_npz,
                )
            tw._os_replace_with_retry(tmp, pred_path)
            s2_out["pred_grid"] = str(pred_path)
        except Exception as e:
            anomaly("model_error", "error", {"stage": "stage2", "error": repr(e)}, t0)
    else:
        anomaly("model_error", "error", {"stage": "stage2", "error": "checkpoint not loaded"}, t0)
    rec["stage2"] = s2_out

    # ---- sanity anomalies
    vals = {}
    for k, v in s1_out.items():
        vals[f"stage1.{k}"] = v
    for ch in ("refl_p30", "refl_p60"):
        if ch in s2_out:
            vals[f"stage2.{ch}.site_max"] = s2_out[ch]["site_max"]
            vals[f"stage2.{ch}.grid_max"] = s2_out["raw_max"][ch]
            vals[f"stage2.{ch}.grid_min"] = s2_out["raw_min"][ch]
    if "prate_p30" in s2_out:
        vals["stage2.prate_p30.grid_max"] = s2_out["raw_max"]["prate_p30"]
        vals["stage2.prate_p30.raw_log_min"] = s2_out["raw_log_prate_min"]
    bad = {k: v for k, v in vals.items() if v is None or not math.isfinite(float(v))}
    if bad or (s2_out and not s2_out.get("finite", True)):
        anomaly("non_finite_output", "error", {"values": bad, "stage2_finite": s2_out.get("finite")}, t0)
    oor = {}
    for k, v in vals.items():
        if v is None or not math.isfinite(float(v)):
            continue
        if k == "stage2.prate_p30.raw_log_min":
            # Stage 2 outputs unconstrained normalized log1p precip (expm1 is bounded >= -1.0 and clipped >= 0.0);
            # flag only genuine negative logit blow-ups rather than normal -0.2 clear-air fluctuations (expm1 ~ -0.67).
            if float(v) < -1.5:
                oor[k] = v
        elif "prate" in k:
            if float(v) < -0.5 or float(v) > 500.0:
                oor[k] = v
        elif float(v) < -40 or float(v) > 85:
            oor[k] = v
    if oor:
        anomaly("out_of_range_prediction", "warning", {"values": oor}, t0)
    return rec


def prune_preds() -> int:
    n = 0
    if PREDS.is_dir():
        cutoff = time.time() - PRED_KEEP_H * 3600
        for p in PREDS.glob("*.npz"):
            if p.name.startswith("."):
                continue
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True); n += 1
    return n


# ------------------------------------------------------------------ scoring
def err_block(pred, actual, persist, advect=None):
    out = {}
    if pred is not None and actual is not None and math.isfinite(pred) and math.isfinite(actual):
        out.update({"pred": pred, "actual": actual, "abs_err": abs(pred - actual), "signed_err": pred - actual})
    else:
        out.update({"pred": pred, "actual": actual, "abs_err": None, "signed_err": None})
    pers_ok = persist is not None and actual is not None and math.isfinite(persist) and math.isfinite(actual)
    out["t0_actual"] = persist if (persist is not None and math.isfinite(persist)) else None
    out["persist_abs_err"] = abs(persist - actual) if pers_ok else None
    out["persist_signed_err"] = (persist - actual) if pers_ok else None
    adv_ok = advect is not None and actual is not None and math.isfinite(advect) and math.isfinite(actual)
    out["advect_pred"] = float(advect) if (advect is not None and math.isfinite(advect)) else None
    out["advect_abs_err"] = abs(float(advect) - float(actual)) if adv_ok else None
    out["advect_signed_err"] = (float(advect) - float(actual)) if adv_ok else None
    return out


def grid_err(pred, actual):
    ok = np.isfinite(pred) & np.isfinite(actual)
    if not ok.any():
        return {"mae": None, "rmse": None, "n_pixels": 0}
    e = pred[ok] - actual[ok]
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))), "n_pixels": int(ok.sum())}


def _resolve_issued_persistence(fc: dict) -> dict:
    """Resolve the persistence state that was actually available when forecast `fc` was issued."""
    if isinstance(fc.get("persistence_as_issued"), dict):
        pai = fc["persistence_as_issued"]
        avail = bool(pai.get("available"))
        slot = parse_iso(pai.get("slot_utc")) if avail else None
        lag = pai.get("lag_min") if avail else None
        refl = pai.get("site_refl_max_t0") if avail else None
        prate = pai.get("site_prate_max_t0") if avail else None
        resized_site_max = ((pai.get("resized") or {}).get("site_max")) if avail else None
    else:
        # Pre-Wave-1.5 legacy forecast record fallback
        legacy_p = fc.get("persistence") or {}
        slot = parse_iso(fc.get("mrms_persistence_slot_utc"))
        lag = fc.get("mrms_persistence_lag_min")
        refl = legacy_p.get("site_refl_max_t0")
        prate = legacy_p.get("site_prate_max_t0")
        resized_site_max = (legacy_p.get("resized") or {}).get("site_max")
        avail = (refl is not None and math.isfinite(float(refl))) or (slot is not None)
        if avail and slot is None and refl is not None:
            slot = parse_iso(fc.get("t0_utc"))
            lag = 0
    return {
        "available": avail,
        "slot": slot,
        "lag_min": int(lag) if lag is not None else None,
        "site_refl_max_t0": float(refl) if (refl is not None and math.isfinite(float(refl))) else None,
        "site_prate_max_t0": float(prate) if (prate is not None and math.isfinite(float(prate))) else None,
        "resized_site_max": float(resized_site_max) if (resized_site_max is not None and math.isfinite(float(resized_site_max))) else None,
    }


def _resolve_issued_advection(fc: dict) -> dict:
    """Resolve the causal semi-Lagrangian advection forecast recorded when `fc` was issued."""
    aai = fc.get("advection_as_issued")
    if not isinstance(aai, dict) or not bool(aai.get("available")):
        return {
            "available": False,
            "slot": None,
            "prev_slot": None,
            "lag_min": None,
            "motion": None,
            "site": {},
            "resized": {},
        }
    raw_site = aai.get("site") if isinstance(aai.get("site"), dict) else {}
    clean_site: dict[str, float | None] = {}
    for k, v in raw_site.items():
        clean_site[k] = float(v) if (v is not None and math.isfinite(float(v))) else None
    return {
        "available": True,
        "slot": parse_iso(aai.get("slot_utc")),
        "prev_slot": parse_iso(aai.get("prev_slot_utc")),
        "lag_min": int(aai["lag_min"]) if aai.get("lag_min") is not None else None,
        "motion": aai.get("motion") if isinstance(aai.get("motion"), dict) else None,
        "site": clean_site,
        "resized": aai.get("resized") if isinstance(aai.get("resized"), dict) else {},
    }


def score_pending(mrms) -> list[dict]:
    forecasts = read_jsonl(FORECASTS)
    scored = {(s.get("t0_utc"), s.get("horizon_min")) for s in read_jsonl(SCORES)}
    now = utcnow()
    new_scores = []
    for fc in forecasts:
        t0 = parse_iso(fc.get("t0_utc"))
        if t0 is None:
            continue
        issued_p = _resolve_issued_persistence(fc)
        issued_adv = _resolve_issued_advection(fc)
        for h in HORIZONS:
            if (fc["t0_utc"], h) in scored:
                continue
            target = t0 + dt.timedelta(minutes=h)
            if target not in mrms:
                if now > target + dt.timedelta(minutes=UNSCORED_GRACE_MIN):
                    anomaly("stale_mrms", "warning", {"problem": "forecast still unscored > 90 min past target time",
                                                      "target_utc": iso(target), "minutes_past_target": round((now - target).total_seconds() / 60)}, t0, h)
                continue
            try:
                rt = tw.cached_radar(mrms[target], "mrms")
                if not tw.is_site_radar_valid(rt):
                    # Partial MRMS slot (reflectivity missing) or radar outage: never score missing radar as 0 dBZ.
                    if now > target + dt.timedelta(minutes=UNSCORED_GRACE_MIN):
                        anomaly(
                            "stale_mrms",
                            "warning",
                            {
                                "problem": "target MRMS slot lacks valid reflectivity coverage (partial or outage)",
                                "target_utc": iso(target),
                                "refl_missing": bool(rt.get("refl_missing", False)),
                                "site_refl_valid": float(rt["site_refl_valid"]) if "site_refl_valid" in rt else None,
                                "minutes_past_target": round((now - target).total_seconds() / 60),
                            },
                            t0,
                            h,
                        )
                    continue
                r_issued = None
                if issued_p["available"] and issued_p["slot"] is not None and issued_p["slot"] in mrms:
                    cand_ri = tw.cached_radar(mrms[issued_p["slot"]], "mrms")
                    if tw.is_site_radar_valid(cand_ri):
                        r_issued = cand_ri
                r_true_t0 = tw.cached_radar(mrms[t0], "mrms") if t0 in mrms else None
            except Exception as e:
                anomaly("model_error", "error", {"stage": "scoring_load", "error": repr(e)}, t0, h)
                continue

            actual = max(0.0, float(rt["site_refl_max"]))
            # Score primary skill strictly against persistence_as_issued & advection_as_issued
            # (never substitute fresher mrms[t0] arriving after forecast issue time).
            persist = issued_p["site_refl_max_t0"]
            if persist is None and issued_p["available"] and r_issued is not None:
                persist = max(0.0, float(r_issued["site_refl_max"]))
            adv_refl = issued_adv["site"].get(f"site_refl_max_{h}") if issued_adv["available"] else None
            adv_prate = issued_adv["site"].get(f"site_prate_max_{h}") if issued_adv["available"] else None
            true_t0_refl = (
                max(0.0, float(r_true_t0["site_refl_max"]))
                if (r_true_t0 is not None and tw.is_site_radar_valid(r_true_t0))
                else None
            )

            srec = {
                "scored_utc": iso(now),
                "t0_utc": fc["t0_utc"],
                "horizon_min": h,
                "target_utc": iso(target),
                "model_version": (fc.get("model") or {}).get("model_version"),
                "forecast_reason": fc.get("reason"),
                "actual_site_refl_max": actual,
                "persistence_site_refl_max_t0": persist,
                "persistence_available_at_issue": issued_p["available"],
                "persistence_slot_utc": iso(issued_p["slot"]),
                "mrms_persistence_lag_min": issued_p["lag_min"],
                "advection_site_refl_max": adv_refl,
                "advection_available_at_issue": issued_adv["available"],
                "advection_motion": issued_adv["motion"],
                "diagnostic_true_t0_site_refl_max": true_t0_refl,
            }
            s1 = fc.get("stage1") or {}
            srec["stage1_refl"] = err_block(s1.get(f"y_refl_{h}"), actual, persist, advect=adv_refl)
            s1p = fc.get("stage1_prob") or {}
            if s1p:
                prob_blk = {}
                for thr_i in (20, 35):
                    pk = f"prob_refl{thr_i}_{h}"
                    pv = s1p.get(pk)
                    if pv is not None and math.isfinite(float(pv)):
                        y_bin = 1.0 if actual >= float(thr_i) else 0.0
                        p_bin = (1.0 if float(persist) >= float(thr_i) else 0.0) if (persist is not None and math.isfinite(float(persist))) else None
                        a_bin = (1.0 if float(adv_refl) >= float(thr_i) else 0.0) if (adv_refl is not None and math.isfinite(float(adv_refl))) else None
                        entry = {
                            "prob": float(pv),
                            "actual_exceeded": bool(y_bin > 0.5),
                            "brier": (float(pv) - y_bin) ** 2,
                            "persist_brier": ((p_bin - y_bin) ** 2) if p_bin is not None else None,
                            "advect_brier": ((a_bin - y_bin) ** 2) if a_bin is not None else None,
                        }
                        prob_blk[pk] = entry
                if prob_blk:
                    srec["stage1_prob"] = prob_blk
            if "site_prate_max" in rt and math.isfinite(float(rt["site_prate_max"])):
                pa = max(0.0, float(rt["site_prate_max"]))
                pp = issued_p["site_prate_max_t0"]
                if pp is None and issued_p["available"] and r_issued is not None and "site_prate_max" in r_issued and math.isfinite(float(r_issued["site_prate_max"])):
                    pp = max(0.0, float(r_issued["site_prate_max"]))
                srec["stage1_prate"] = err_block(s1.get(f"y_prate_{h}"), pa, pp, advect=adv_prate)
                srec["actual_site_prate_max"] = pa
                srec["persistence_site_prate_max_t0"] = pp
                srec["advection_site_prate_max"] = adv_prate

            # Stage 2 maps (both horizons are produced; +30 is the primary one)
            s2 = fc.get("stage2") or {}
            grid_file = s2.get("pred_grid")
            ch = f"refl_p{h}"
            adv_ch = f"adv_refl_p{h}"
            if grid_file and Path(grid_file).exists():
                try:
                    with np.load(grid_file) as z:
                        pg = np.clip(z[ch].astype(np.float32), 0.0, tw.REFL_MAX_CLIP) if ch in z.files else None
                        padv = np.clip(z[adv_ch].astype(np.float32), 0.0, tw.REFL_MAX_CLIP) if adv_ch in z.files else None
                    if padv is None and issued_adv["available"] and r_issued is not None:
                        r_prev_re = None
                        dt_re = None
                        if issued_adv["prev_slot"] is not None and issued_adv["prev_slot"] in mrms and issued_adv["slot"] is not None:
                            cand_prev = tw.cached_radar(mrms[issued_adv["prev_slot"]], "mrms")
                            if tw.is_site_radar_valid(cand_prev):
                                r_prev_re = cand_prev
                                dt_re = (issued_adv["slot"] - issued_adv["prev_slot"]).total_seconds() / 60.0
                        km_y, km_x = tw.radar_km_per_pixel()
                        re_adv = adv.forecast_advection_from_radar(
                            r_issued,
                            r_prev_re,
                            dt_motion_min=dt_re,
                            lag_min=issued_adv["lag_min"] or 0,
                            horizons=(h,),
                            site_box_slices=site_box_resized(),
                            km_per_px_y=km_y,
                            km_per_px_x=km_x,
                            refl_max_clip=tw.REFL_MAX_CLIP,
                        )
                        padv = (re_adv.get("grids") or {}).get(ch)
                    if pg is not None:
                        act_g = refl_for_compare(rt)
                        rs, cs = site_box_resized()
                        act_box = act_g[rs, cs]
                        if np.isfinite(act_box).any():
                            pmax = float(np.nanmax(pg[rs, cs]))
                            amax = float(np.nanmax(act_box))
                            ppersist = refl_for_compare(r_issued) if r_issued is not None else None
                            if ppersist is not None and np.isfinite(ppersist[rs, cs]).any():
                                pers_s2_site = float(np.nanmax(ppersist[rs, cs]))
                            elif issued_p["available"]:
                                pers_s2_site = issued_p["resized_site_max"]
                            else:
                                pers_s2_site = None
                            if padv is not None and np.isfinite(padv[rs, cs]).any():
                                adv_s2_site = float(np.nanmax(padv[rs, cs]))
                            elif issued_adv["available"]:
                                adv_s2_site = issued_adv["site"].get(f"resized_site_refl_max_{h}")
                            else:
                                adv_s2_site = None
                            blk = err_block(pmax, amax, pers_s2_site, advect=adv_s2_site)
                            blk["actual_native_site_max"] = actual
                            eval_act_g = np.where(np.isfinite(ppersist), act_g, np.nan) if ppersist is not None else act_g
                            blk["full_grid"] = grid_err(pg, eval_act_g)
                            blk["full_grid_persistence"] = grid_err(ppersist, eval_act_g) if ppersist is not None else None
                            blk["full_grid_advection"] = grid_err(padv, eval_act_g) if padv is not None else None
                            # site-box pixels only
                            blk["site_box_grid"] = grid_err(pg[rs, cs], act_box)
                            srec["stage2_refl"] = blk
                except Exception as e:
                    srec["stage2_error"] = repr(e)
            elif s2.get(ch):
                srec["stage2_refl"] = {"note": "predicted grid pruned; scalar only", **err_block(s2[ch].get("site_max"), None, persist, advect=adv_refl)}
            append_jsonl(SCORES, srec)
            scored.add((fc["t0_utc"], h))
            new_scores.append(srec)

            # ---- error anomalies (site max dBZ; Stage 1 primary, Stage 2 at +30 and +60)
            checks = [("stage1", srec["stage1_refl"].get("pred"))]
            if "stage2_refl" in srec:
                checks.append(("stage2", srec["stage2_refl"].get("pred")))
            for name, pred in checks:
                if pred is None:
                    continue
                act_cmp = actual if name == "stage1" else srec["stage2_refl"].get("actual", actual)
                if act_cmp is None or not math.isfinite(float(act_cmp)):
                    continue
                if abs(pred - act_cmp) > LARGE_ERR_DBZ:
                    anomaly("large_forecast_error", "warning", {"model": name, "pred": pred, "actual": act_cmp, "abs_err": abs(pred - act_cmp)}, t0, h)
                if pred >= 35 and act_cmp < 10:
                    anomaly("false_alarm_severe", "warning", {"model": name, "pred": pred, "actual": act_cmp}, t0, h)
                if act_cmp >= 35 and pred < 15:
                    anomaly("missed_storm", "error", {"model": name, "pred": pred, "actual": act_cmp}, t0, h)
            log(f"scored t0={fc['t0_utc']} +{h}: actual site {actual:.1f} dBZ | S1 pred {fmt(srec['stage1_refl'].get('pred'))} "
                f"(persist {fmt(persist)})" + (f" | S2 site pred {fmt(srec['stage2_refl'].get('pred'))} grid MAE {fmt(srec['stage2_refl']['full_grid']['mae'])}"
                                               if "stage2_refl" in srec and "full_grid" in srec["stage2_refl"] else ""))
    return new_scores


def fmt(v):
    return "n/a" if v is None else f"{float(v):.2f}"


# ------------------------------------------------------------------ rollup
def _agg(rows, get_pred_err, get_pers_err, get_adv_err=None) -> dict:
    """Aggregate errors with strictly paired model-vs-persistence and model-vs-advection skill."""
    pe_all: list[float] = []
    pp_all: list[float] = []
    pa_all: list[float] = []
    paired_pe: list[float] = []
    paired_pp: list[float] = []
    paired_ma: list[tuple[float, float]] = []
    paired_ap: list[tuple[float, float]] = []
    for r in rows:
        ve = get_pred_err(r)
        vp = get_pers_err(r)
        va = get_adv_err(r) if get_adv_err is not None else None
        e_ok = ve is not None and math.isfinite(float(ve))
        p_ok = vp is not None and math.isfinite(float(vp))
        a_ok = va is not None and math.isfinite(float(va))
        if e_ok:
            pe_all.append(float(ve))
        if p_ok:
            pp_all.append(float(vp))
        if a_ok:
            pa_all.append(float(va))
        if e_ok and p_ok:
            paired_pe.append(float(ve))
            paired_pp.append(float(vp))
        if e_ok and a_ok:
            paired_ma.append((float(ve), float(va)))
        if a_ok and p_ok:
            paired_ap.append((float(va), float(vp)))

    out: dict = {
        "n": len(paired_pe),
        "n_paired": len(paired_pe),
        "model_n": len(pe_all),
        "persistence_n": len(pp_all),
    }
    if paired_pe:
        out["mae"] = float(np.mean(paired_pe))
        out["rmse"] = float(np.sqrt(np.mean(np.square(paired_pe))))
        out["persistence_mae"] = float(np.mean(paired_pp))
        out["persistence_rmse"] = float(np.sqrt(np.mean(np.square(paired_pp))))
        if out["persistence_mae"] > 0:
            out["mae_skill_vs_persistence"] = 1.0 - out["mae"] / out["persistence_mae"]
        if out["persistence_rmse"] > 0:
            out["rmse_skill_vs_persistence"] = 1.0 - out["rmse"] / out["persistence_rmse"]
    if get_adv_err is not None:
        out["advection_n"] = len(pa_all)
        out["n_paired_advection"] = len(paired_ma)
        if paired_ma:
            m_on_a = np.asarray([x[0] for x in paired_ma], dtype=float)
            a_on_m = np.asarray([x[1] for x in paired_ma], dtype=float)
            adv_mae = float(np.mean(a_on_m))
            adv_rmse = float(np.sqrt(np.mean(np.square(a_on_m))))
            mod_adv_mae = float(np.mean(m_on_a))
            mod_adv_rmse = float(np.sqrt(np.mean(np.square(m_on_a))))
            out["advection_mae"] = adv_mae
            out["advection_rmse"] = adv_rmse
            if len(paired_ma) != len(paired_pe):
                out["model_mae_on_advection_paired"] = mod_adv_mae
                out["model_rmse_on_advection_paired"] = mod_adv_rmse
            if adv_mae > 0:
                out["mae_skill_vs_advection"] = 1.0 - mod_adv_mae / adv_mae
            if adv_rmse > 0:
                out["rmse_skill_vs_advection"] = 1.0 - mod_adv_rmse / adv_rmse
        if paired_ap:
            a_on_p = np.asarray([x[0] for x in paired_ap], dtype=float)
            p_on_a = np.asarray([x[1] for x in paired_ap], dtype=float)
            ap_adv_mae = float(np.mean(a_on_p))
            ap_pers_mae = float(np.mean(p_on_a))
            ap_adv_rmse = float(np.sqrt(np.mean(np.square(a_on_p))))
            ap_pers_rmse = float(np.sqrt(np.mean(np.square(p_on_a))))
            if ap_pers_mae > 0:
                out["advection_mae_skill_vs_persistence"] = 1.0 - ap_adv_mae / ap_pers_mae
            if ap_pers_rmse > 0:
                out["advection_rmse_skill_vs_persistence"] = 1.0 - ap_adv_rmse / ap_pers_rmse
    if pe_all:
        out["unpaired_model_mae"] = float(np.mean(pe_all))
        out["unpaired_model_rmse"] = float(np.sqrt(np.mean(np.square(pe_all))))
        if not paired_pe:
            out["mae"] = out["unpaired_model_mae"]
            out["rmse"] = out["unpaired_model_rmse"]
    return out


def _agg_prob(rows: list[dict], prob_key: str) -> dict:
    """Aggregate Brier score with strictly paired persistence, advection, and climatology baselines."""
    all_recs = [(r.get("stage1_prob") or {}).get(prob_key) for r in rows]
    model_recs = [
        x for x in all_recs
        if isinstance(x, dict) and x.get("brier") is not None and math.isfinite(float(x["brier"]))
    ]
    paired_recs = [
        x for x in model_recs
        if x.get("persist_brier") is not None and math.isfinite(float(x["persist_brier"]))
    ]
    adv_paired_recs = [
        x for x in model_recs
        if x.get("advect_brier") is not None and math.isfinite(float(x["advect_brier"]))
    ]
    out: dict = {
        "n": len(paired_recs),
        "n_paired": len(paired_recs),
        "model_n": len(model_recs),
    }
    if not model_recs:
        return out
    use_recs = paired_recs if paired_recs else model_recs
    out["brier"] = float(np.mean([float(x["brier"]) for x in use_recs]))
    probs = [float(x["prob"]) for x in use_recs if x.get("prob") is not None and math.isfinite(float(x["prob"]))]
    if probs:
        out["mean_prob"] = float(np.mean(probs))
    obs = [1.0 if x.get("actual_exceeded") else 0.0 for x in use_recs]
    p_bar = float(np.mean(obs))
    out["observed_freq"] = p_bar
    out["climatology_brier"] = float(p_bar * (1.0 - p_bar))
    if paired_recs:
        out["persistence_brier"] = float(np.mean([float(x["persist_brier"]) for x in paired_recs]))
        if out["persistence_brier"] > 0:
            out["brier_skill_vs_persistence"] = 1.0 - out["brier"] / out["persistence_brier"]
    if adv_paired_recs:
        out["n_paired_advection"] = len(adv_paired_recs)
        out["advection_brier"] = float(np.mean([float(x["advect_brier"]) for x in adv_paired_recs]))
        m_adv_brier = float(np.mean([float(x["brier"]) for x in adv_paired_recs]))
        if out["advection_brier"] > 0:
            out["brier_skill_vs_advection"] = 1.0 - m_adv_brier / out["advection_brier"]
    if len(model_recs) != len(paired_recs):
        out["unpaired_model_brier"] = float(np.mean([float(x["brier"]) for x in model_recs]))
    return out


def _is_wet_score(r: dict) -> bool:
    act = r.get("actual_site_refl_max")
    pers = r.get("persistence_site_refl_max_t0")
    return bool(
        (act is not None and math.isfinite(float(act)) and float(act) >= tw.WET_DBZ_THRESHOLD)
        or (pers is not None and math.isfinite(float(pers)) and float(pers) >= tw.WET_DBZ_THRESHOLD)
    )


def rollup(status: str, latest_forecast: dict | None, extra: dict) -> dict:
    scores = read_jsonl(SCORES)
    forecasts = read_jsonl(FORECASTS)
    anomalies = read_jsonl(ANOMALIES)
    now = utcnow()
    cut = now - dt.timedelta(hours=24)
    recent = lambda rows, key: [r for r in rows if (parse_iso(r.get(key)) or dt.datetime.min) >= cut]
    s24 = recent(scores, "scored_utc")
    a24 = recent(anomalies, "timestamp_utc")

    def horizon_metrics(rh: list[dict], h: int) -> dict:
        return {
            "n": len(rh),
            "stage1_site_refl": _agg(
                rh,
                lambda r: (r.get("stage1_refl") or {}).get("abs_err"),
                lambda r: (r.get("stage1_refl") or {}).get("persist_abs_err"),
                lambda r: (r.get("stage1_refl") or {}).get("advect_abs_err"),
            ),
            "stage1_site_prate": _agg(
                rh,
                lambda r: (r.get("stage1_prate") or {}).get("abs_err"),
                lambda r: (r.get("stage1_prate") or {}).get("persist_abs_err"),
                lambda r: (r.get("stage1_prate") or {}).get("advect_abs_err"),
            ),
            "stage1_prob": {
                f"prob_refl20_{h}": _agg_prob(rh, f"prob_refl20_{h}"),
                f"prob_refl35_{h}": _agg_prob(rh, f"prob_refl35_{h}"),
            },
            "stage2_site_refl": _agg(
                rh,
                lambda r: (r.get("stage2_refl") or {}).get("abs_err"),
                lambda r: (r.get("stage2_refl") or {}).get("persist_abs_err"),
                lambda r: (r.get("stage2_refl") or {}).get("advect_abs_err"),
            ),
            "stage2_full_grid_refl": _agg(
                rh,
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid") or {}).get("mae"),
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid_persistence") or {}).get("mae"),
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid_advection") or {}).get("mae"),
            ),
            "stage2_full_grid_refl_rmse": _agg(
                rh,
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid") or {}).get("rmse"),
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid_persistence") or {}).get("rmse"),
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid_advection") or {}).get("rmse"),
            ),
        }

    def block(rows):
        res = {"scored": len(rows)}
        for h in HORIZONS:
            rh = [r for r in rows if r.get("horizon_min") == h]
            rh_wet = [r for r in rh if _is_wet_score(r)]
            hm = horizon_metrics(rh, h)
            hm["wet_only"] = horizon_metrics(rh_wet, h)
            hm["by_persistence_lag"] = {
                "lag_0m": horizon_metrics([r for r in rh if r.get("mrms_persistence_lag_min") == 0], h),
                "lag_10m": horizon_metrics([r for r in rh if r.get("mrms_persistence_lag_min") == 10], h),
                "no_radar": horizon_metrics([r for r in rh if r.get("mrms_persistence_lag_min") is None], h),
            }
            res[f"h{h}"] = hm
        return res

    scored_keys = {(s.get("t0_utc"), s.get("horizon_min")) for s in scores}
    pending = sum(1 for f in forecasts for h in HORIZONS if (f.get("t0_utc"), h) not in scored_keys)
    if forecasts:
        latest_forecast = max(forecasts, key=lambda f: f.get("t0_utc") or "")
    lf = None
    if latest_forecast:
        lf = {
            k: latest_forecast.get(k)
            for k in (
                "t0_utc",
                "created_utc",
                "reason",
                "stage1",
                "stage1_prob",
                "stage1_absent_columns",
                "stage1_nan_columns",
                "model",
                "persistence",
                "persistence_as_issued",
                "advection_as_issued",
                "mrms_t0_available",
                "mrms_persistence_slot_utc",
                "mrms_persistence_lag_min",
            )
        }
        s2 = latest_forecast.get("stage2") or {}
        lf["stage2"] = {k: s2.get(k) for k in ("refl_p30", "refl_p60", "prate_p30", "forward_s")}
    kinds = {}
    for a in anomalies:
        kinds[a.get("kind")] = kinds.get(a.get("kind"), 0) + 1
    out = {
        "last_run_local": dt.datetime.now().isoformat(timespec="seconds"),
        "last_run_utc": iso(now),
        "status": status,
        **extra,
        "forecasts_total": len(forecasts),
        "forecasts_last_24h": len(recent(forecasts, "created_utc")),
        "pending_unscored_horizon_records": pending,
        "latest_forecast": lf,
        "scores_last_24h": block(s24),
        "scores_all_time": block(scores),
        "anomalies_last_24h": len(a24),
        "anomalies_all_time": len(anomalies),
        "anomaly_counts_by_kind": kinds,
        "recent_anomalies": [{k: a.get(k) for k in ("timestamp_utc", "t0_utc", "horizon_min", "severity", "kind", "details")} for a in anomalies[-5:]][::-1],
        "notes": "stage2_full_grid_refl reports MAE ('_rmse' block reports RMSE) of the resized (232x368) reflectivity map vs MRMS; "
                 "skill is computed strictly over paired finite model & persistence_as_issued / advection_as_issued samples. "
                 "wet_only subsets cases where actual or issued-persistence site reflectivity >= 20 dBZ.",
    }
    write_json_atomic(ROLLUP, out)
    return out


DEGRADED_ANOMALY_KINDS = (
    "stale_goes",
    "stale_mrms",
    "missing_goes_sequence",
    "feature_schema_mismatch",
    "model_error",
    "non_finite_output",
    "advection_baseline_error",
)

ALERT_REPEAT_COOLDOWN_SEC = 6 * 3600


def _record_inference_heartbeat_and_maybe_alert(
    run_status: str,
    status_reasons: list[str],
    hb_details: dict,
    *,
    title: str | None = None,
    message: str | None = None,
    now: dt.datetime | None = None,
) -> bool:
    """Write heartbeat_inference.json and deduplicate alerts for persistent identical failures within a 6 h cooldown."""
    if wm_notify is None:
        return False
    raw_now = now or utcnow()
    ref_now = raw_now.astimezone(dt.timezone.utc).replace(tzinfo=None) if raw_now.tzinfo is not None else raw_now
    hb_dir = wm_notify._logs_dir() if hasattr(wm_notify, "_logs_dir") else LOGS
    hb_path = hb_dir / "heartbeat_inference.json"
    prev_status = None
    prev_reasons: list[str] = []
    prev_sig = None
    prev_alert_dt: dt.datetime | None = None
    if hb_path.is_file():
        try:
            prev_doc = json.loads(hb_path.read_text(encoding="utf-8"))
            prev_status = prev_doc.get("status")
            prev_det = prev_doc.get("details") or {}
            prev_reasons = list(prev_det.get("status_reasons") or prev_det.get("reasons") or [])
            prev_sig = prev_det.get("alert_signature")
            prev_alert_dt = parse_iso(prev_det.get("last_alert_utc"))
        except Exception:
            pass

    err_anoms = [a for a in _RUN_ANOMALIES if a.get("severity") == "error" and a.get("kind") != "missed_storm"]
    should_consider = run_status == "failed" or bool(err_anoms)
    curr_kinds = sorted({str(a.get("kind")) for a in err_anoms})
    alert_sig = f"{run_status}:{','.join(sorted(status_reasons))}:{','.join(curr_kinds)}"

    send_now = False
    last_alert_iso = iso(prev_alert_dt) if prev_alert_dt is not None else None
    if should_consider:
        # Suppress repeat alerts when the same persistent failure signature (including slot-tagged
        # persistent anomalies like feature_schema_mismatch or model_error) recurs within 6 hours,
        # while still alerting immediately if run_status, status_reasons, or anomaly kinds change.
        same_persistent_state = (
            prev_status == run_status
            and (
                prev_sig == alert_sig
                or (not curr_kinds and run_status == "failed" and sorted(prev_reasons) == sorted(status_reasons))
            )
            and prev_alert_dt is not None
            and (ref_now - prev_alert_dt).total_seconds() < ALERT_REPEAT_COOLDOWN_SEC
        )
        if not same_persistent_state:
            send_now = True
            last_alert_iso = iso(ref_now)
    else:
        alert_sig = ""
        last_alert_iso = None

    merged_details = {
        **hb_details,
        "status_reasons": status_reasons,
        "alert_signature": alert_sig,
        "last_alert_utc": last_alert_iso,
        "alert_sent_this_run": send_now,
    }
    wm_notify.record_heartbeat(
        "inference",
        status=run_status,
        exit_code=1 if run_status == "failed" else 0,
        details=merged_details,
    )
    if send_now:
        wm_notify.send_alert(
            component="inference",
            severity="error" if run_status == "failed" else "warning",
            title=title or f"Live inference {run_status}: {', '.join(status_reasons) or 'error anomaly'}",
            message=message or f"status={run_status} reasons={status_reasons} new_error_anomalies={[a.get('kind') for a in err_anoms]}",
            details={"status": run_status, "status_reasons": status_reasons, "anomalies": err_anoms[:5]},
        )
    return send_now


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill-score-recent", action="store_true",
                    help="also forecast 1-2 live slots from 60-90 min ago so retrospective scoring can be verified immediately")
    ap.add_argument("--force", action="store_true", help="run even if train.lock exists")
    args = ap.parse_args()
    t_start = time.time()
    LOGS.mkdir(parents=True, exist_ok=True)

    running, why = training_running()
    if running and not args.force:
        log(f"SKIP: training is running ({why}); exiting 0.")
        return 0
    if why:
        log(why)

    try:
        root = tw.live_data_root()
    except SystemExit as e:
        anomaly("stale_mrms", "error", {"problem": "weather-ml share unreachable", "error": str(e)})
        rollup("failed", None, {"status_reasons": ["share_unreachable"]})
        _record_inference_heartbeat_and_maybe_alert(
            "failed",
            ["share_unreachable"],
            {"reasons": ["share_unreachable"]},
            title="Live inference failed: data root unreachable",
            message=str(e),
        )
        return 1
    now = utcnow()
    goes, mrms, surf_files, local_files, days = index_live(root, now)
    log(f"data root {root}; live days {[str(d.relative_to(root)) for d in days]}; GOES slots {len(goes)}; MRMS slots {len(mrms)}")

    latest_goes = max(goes) if goes else None
    latest_mrms = max(mrms) if mrms else None
    if latest_goes is None or (now - latest_goes) > dt.timedelta(minutes=STALE_GOES_MIN):
        anomaly("stale_goes", "warning", {"latest_goes_slot_utc": iso(latest_goes),
                                          "age_min": round((now - latest_goes).total_seconds() / 60, 1) if latest_goes else None},
                latest_goes)
    if latest_mrms is None or (now - latest_mrms) > dt.timedelta(minutes=STALE_MRMS_MIN):
        anomaly("stale_mrms", "warning", {"latest_mrms_slot_utc": iso(latest_mrms),
                                          "age_min": round((now - latest_mrms).total_seconds() / 60, 1) if latest_mrms else None},
                latest_mrms)

    models = Models()
    for e in models.errors:
        anomaly("model_error", "error", {"error": e, "model": models.meta})
    log(f"models: {models.meta.get('model_version')} ({models.meta.get('checkpoint_source')}) "
        f"stage1={sorted(models.s1)} probs={models.meta.get('stage1_prob_models')} stage2={'ok' if models.s2 is not None else 'MISSING'}")

    surf = tw.load_surface(surf_files)
    local = tw.load_local(local_files)

    existing = {f.get("t0_utc") for f in read_jsonl(FORECASTS)}
    targets: list[tuple[dt.datetime, str]] = []
    if latest_goes is not None:
        targets.append((latest_goes, "latest"))
    else:
        anomaly("missing_goes_sequence", "error", {"problem": "no live GOES frames found"}, None)
    if args.backfill_score_recent:
        cands = sorted(s for s in goes if dt.timedelta(minutes=60) <= (now - s) <= dt.timedelta(minutes=90)
                       and all((s + dt.timedelta(minutes=o)) in goes for o in HIST_OFFSETS)
                       and (s + dt.timedelta(minutes=30)) in mrms)
        # prefer slots whose +60 is also available, spread them out (pick oldest and newest)
        full = [s for s in cands if (s + dt.timedelta(minutes=60)) in mrms] or cands
        pick = []
        if full:
            pick.append(full[0])
            if len(full) > 1:
                pick.append(full[-1])
        for s in pick:
            if s != latest_goes:
                targets.append((s, "backfill_recent"))
        log(f"backfill candidates {len(cands)}; picked {[iso(s) for s in pick]}")

    made = []
    forecast_exceptions = 0
    for t0, reason in targets:
        if iso(t0) in existing:
            log(f"t0 {iso(t0)} ({reason}) already forecast; skipping.")
            continue
        try:
            rec = forecast_slot(t0, goes, mrms, surf, local, models, reason)
        except Exception as e:
            forecast_exceptions += 1
            anomaly("model_error", "error", {"stage": "forecast", "error": repr(e), "traceback": traceback.format_exc()[-1500:]}, t0)
            rec = None
        if rec is not None:
            append_jsonl(FORECASTS, rec)
            existing.add(iso(t0))
            made.append(rec)
            s1 = rec.get("stage1", {})
            s1p = rec.get("stage1_prob", {})
            s2 = rec.get("stage2", {})
            p_info = f" P20(+30)={fmt(s1p.get('prob_refl20_30'))} P35(+30)={fmt(s1p.get('prob_refl35_30'))}" if s1p else ""
            log(f"forecast t0={iso(t0)} ({reason}): S1 refl +30={fmt(s1.get('y_refl_30'))} +60={fmt(s1.get('y_refl_60'))} dBZ, "
                f"prate +30={fmt(s1.get('y_prate_30'))} +60={fmt(s1.get('y_prate_60'))}{p_info} | "
                f"S2 site max +30={fmt((s2.get('refl_p30') or {}).get('site_max'))} +60={fmt((s2.get('refl_p60') or {}).get('site_max'))} dBZ | "
                f"persistence t0 site={fmt((rec.get('persistence_as_issued') or {}).get('site_refl_max_t0'))}")

    new_scores = score_pending(mrms)
    pruned = prune_preds()
    elapsed = round(time.time() - t_start, 2)
    latest_fc = next((m for m in made if m.get("reason") == "latest"), None)

    failed_reasons: list[str] = []
    degraded_reasons: list[str] = []
    if not models.s1 and models.s2 is None:
        failed_reasons.append("no_models_loaded")
    elif models.errors:
        degraded_reasons.append("partial_model_load")
    if latest_goes is None:
        failed_reasons.append("no_live_goes")
    if forecast_exceptions > 0 and not made:
        failed_reasons.append("forecast_exception")
    elif forecast_exceptions > 0:
        degraded_reasons.append("partial_forecast_exception")
    if made:
        empty_fcs = [m for m in made if not m.get("stage1") and not (m.get("stage2") or {}).get("refl_p30")]
        partial_fcs = [m for m in made if bool(m.get("stage1")) != bool((m.get("stage2") or {}).get("refl_p30"))]
        if len(empty_fcs) == len(made):
            failed_reasons.append("all_forecast_stages_failed")
        elif empty_fcs or partial_fcs:
            degraded_reasons.append("partial_stage_output")
    health_anom_kinds = {
        a.get("kind")
        for a in _RUN_ANOMALIES
        if a.get("kind") in DEGRADED_ANOMALY_KINDS
    }
    for hk in sorted(k for k in health_anom_kinds if k):
        if hk not in degraded_reasons:
            degraded_reasons.append(hk)

    if failed_reasons:
        run_status = "failed"
        status_reasons = failed_reasons + [r for r in degraded_reasons if r not in failed_reasons]
        exit_code = 1
    elif degraded_reasons:
        run_status = "degraded"
        status_reasons = degraded_reasons
        exit_code = 0
    else:
        run_status = "ok"
        status_reasons = []
        exit_code = 0

    r = rollup(run_status, latest_fc, {
        "status_reasons": status_reasons,
        "elapsed_s": elapsed,
        "device": "cpu",
        "latest_goes_slot_utc": iso(latest_goes),
        "latest_mrms_slot_utc": iso(latest_mrms),
        "forecasts_added_this_run": [m["t0_utc"] for m in made],
        "scores_added_this_run": len(new_scores),
        "anomalies_added_this_run": len(_RUN_ANOMALIES),
        "model": models.meta,
        "pred_grids_pruned": pruned,
    })
    _record_inference_heartbeat_and_maybe_alert(
        run_status,
        status_reasons,
        {
            "latest_goes_slot_utc": iso(latest_goes),
            "latest_mrms_slot_utc": iso(latest_mrms),
            "forecasts_added": len(made),
            "scores_added": len(new_scores),
            "model_version": models.meta.get("model_version"),
        },
        now=now,
    )
    log(f"done ({run_status}) in {elapsed}s: forecasts+{len(made)} scores+{len(new_scores)} anomalies+{len(_RUN_ANOMALIES)} | "
        f"scored 24h={r['scores_last_24h']['scored']} all={r['scores_all_time']['scored']} | rollup -> {ROLLUP}")
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)

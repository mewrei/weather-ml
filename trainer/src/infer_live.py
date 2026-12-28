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
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(clean(obj), indent=2, default=str), encoding="utf-8")
    os.replace(tmp, p)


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
        pid = int(txt[0]) if txt and txt[0].strip().isdigit() else None
    except OSError:
        return True, "lock present"
    alive = True
    if pid is not None:
        try:
            import psutil  # optional
            alive = psutil.pid_exists(pid)
        except Exception:
            alive = True
    if age_h >= 4 or not alive:
        return False, f"stale lock ignored (age {age_h:.1f} h, pid {pid}, alive {alive})"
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
                s = tw.goes_slot(f.name)
                if s is not None:
                    goes[s] = f
        md = day / "mrms"
        if md.is_dir():
            for f in md.glob("*.npz"):
                s = tw.radar_slot(f.name)
                if s is not None:
                    mrms[s] = f
        # Prefer surface_asos_daily.csv per recent live day instead of rglob over 144 snapshots/day
        surf_files.extend(tw.live_day_surface_files(day))
        local_files.extend(sorted(day.glob("local_station*.jsonl")))
    return goes, mrms, surf_files, local_files, days


def site_box_resized():
    li, lj = tw.site_box_indices()
    r0 = int(math.floor(li.min() * tw.OUT_H / tw.NLAT)); r1 = int(math.ceil((li.max() + 1) * tw.OUT_H / tw.NLAT))
    c0 = int(math.floor(lj.min() * tw.OUT_W / tw.NLON)); c1 = int(math.ceil((lj.max() + 1) * tw.OUT_W / tw.NLON))
    return slice(max(r0, 0), min(r1, tw.OUT_H)), slice(max(c0, 0), min(c1, tw.OUT_W))


def grid_stats(a: np.ndarray) -> dict:
    rs, cs = site_box_resized()
    box = a[rs, cs]
    fin = a[np.isfinite(a)]
    return {
        "site_max": float(np.nanmax(box)) if np.isfinite(box).any() else 0.0,
        "site_mean": float(np.nanmean(box)) if np.isfinite(box).any() else 0.0,
        "grid_max": float(fin.max()) if fin.size else None,
        "grid_mean": float(fin.mean()) if fin.size else None,
        "grid_frac_ge20": float((fin >= 20).mean()) if fin.size else None,
        "grid_frac_ge35": float((fin >= 35).mean()) if fin.size else None,
    }


def refl_for_compare(r: dict) -> np.ndarray:
    """Resized MRMS reflectivity as the Stage 2 target is defined in training (NaN -> 0 dBZ, clip [0, 85])."""
    return np.clip(np.nan_to_num(r["refl"].astype(np.float32), nan=0.0), 0.0, tw.REFL_MAX_CLIP)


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
def build_stage1_row(frames, surf, local, t0, mrms_t0_native, mrms_m30_native=None, radar_trend_span_min: float = 30.0):
    """Thin alias forwarding directly to train_weather.build_feature_row (single shared implementation)."""
    return tw.build_feature_row(
        frames, surf, local, t0, mrms_t0_native, mrms_m30_native, radar_trend_span_min=radar_trend_span_min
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
    # Allow a 10-minute MRMS arrival fallback for persistence when t0 MRMS is slightly behind GOES.
    # Anchor the 30-min trend baseline relative to r0_slot (preferring r0_slot - 30m, else rate-normalized
    # r0_slot - 20m / - 40m) so a 10-min lagged fallback never shrinks a 30-min trend into an unscaled 20-min delta.
    r0_slot = t0 if t0 in mrms else ((t0 - SLOT) if (t0 - SLOT) in mrms else None)
    r0 = tw.cached_radar(mrms[r0_slot], "mrms") if r0_slot is not None else None
    rm30_slot = None
    trend_span_min = 30.0
    if r0_slot is not None:
        for cand_span in (30, 20, 40):
            cand_slot = r0_slot - dt.timedelta(minutes=cand_span)
            if cand_slot in mrms:
                rm30_slot = cand_slot
                trend_span_min = float(cand_span)
                break
    rm30 = tw.cached_radar(mrms[rm30_slot], "mrms") if rm30_slot is not None else None
    rec["mrms_t0_available"] = t0 in mrms
    rec["mrms_persistence_slot_utc"] = iso(r0_slot)
    rec["mrms_persistence_lag_min"] = int((t0 - r0_slot).total_seconds() // 60) if r0_slot is not None else None
    rec["mrms_trend_base_slot_utc"] = iso(rm30_slot)
    rec["mrms_trend_span_min"] = int(trend_span_min) if rm30_slot is not None else None
    if r0 is not None:
        rec["persistence"] = {"site_refl_max_t0": float(r0["site_refl_max"]),
                              "site_prate_max_t0": float(r0["site_prate_max"]) if "site_prate_max" in r0 else None,
                              "resized": grid_stats(refl_for_compare(r0))}

    # ---- Stage 1 (shared row builder + strict schema guard)
    s1_out = {}
    s1_prob_out = {}
    if models.s1_bundle is not None and models.s1:
        try:
            import pandas as pd
            row = build_stage1_row(frames, surf, local, t0, r0, rm30, radar_trend_span_min=trend_span_min)
            absent_cols = tw.check_stage1_schema(models.s1_bundle, row.keys())
            nan_cols = [
                c for c in models.feat_cols
                if c in row and (row[c] is None or not math.isfinite(float(row[c])))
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
                df_row = pd.DataFrame([row])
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
            finite = bool(np.isfinite(p).all())
            s2_out["finite"] = finite
            PREDS.mkdir(parents=True, exist_ok=True)
            pred_path = PREDS / f"{t0:%Y%m%d_%H%M}.npz"
            tmp = pred_path.with_name(f".{pred_path.name}.tmp.{os.getpid()}.npz")
            np.savez_compressed(tmp, refl_p30=refl30.astype(np.float16), refl_p60=refl60.astype(np.float16),
                                prate_p30=prate30.astype(np.float16), t0_utc=iso(t0),
                                model_version=str(models.meta.get("model_version")))
            os.replace(tmp, pred_path)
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
        vals["stage2.prate_p30.grid_min"] = s2_out["raw_min"]["prate_p30"]
    bad = {k: v for k, v in vals.items() if v is None or not math.isfinite(float(v))}
    if bad or (s2_out and not s2_out.get("finite", True)):
        anomaly("non_finite_output", "error", {"values": bad, "stage2_finite": s2_out.get("finite")}, t0)
    oor = {}
    for k, v in vals.items():
        if v is None or not math.isfinite(float(v)):
            continue
        if "prate" in k:
            if float(v) < -0.5:  # allow tiny numerical negatives on raw unclipped precip rate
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
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True); n += 1
    return n


# ------------------------------------------------------------------ scoring
def err_block(pred, actual, persist):
    out = {}
    if pred is not None and actual is not None and math.isfinite(pred) and math.isfinite(actual):
        out.update({"pred": pred, "actual": actual, "abs_err": abs(pred - actual), "signed_err": pred - actual})
    else:
        out.update({"pred": pred, "actual": actual, "abs_err": None, "signed_err": None})
    pers_ok = persist is not None and actual is not None and math.isfinite(persist) and math.isfinite(actual)
    out["t0_actual"] = persist if (persist is not None and math.isfinite(persist)) else None
    out["persist_abs_err"] = abs(persist - actual) if pers_ok else None
    out["persist_signed_err"] = (persist - actual) if pers_ok else None
    return out


def grid_err(pred, actual):
    ok = np.isfinite(pred) & np.isfinite(actual)
    if not ok.any():
        return {"mae": None, "rmse": None, "n_pixels": 0}
    e = pred[ok] - actual[ok]
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))), "n_pixels": int(ok.sum())}


def score_pending(mrms) -> list[dict]:
    forecasts = read_jsonl(FORECASTS)
    scored = {(s.get("t0_utc"), s.get("horizon_min")) for s in read_jsonl(SCORES)}
    now = utcnow()
    new_scores = []
    for fc in forecasts:
        t0 = parse_iso(fc.get("t0_utc"))
        if t0 is None:
            continue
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
                r0 = tw.cached_radar(mrms[t0], "mrms") if t0 in mrms else None
            except Exception as e:
                anomaly("model_error", "error", {"stage": "scoring_load", "error": repr(e)}, t0, h)
                continue
            actual = float(rt["site_refl_max"])
            persist = float(r0["site_refl_max"]) if r0 is not None else (fc.get("persistence") or {}).get("site_refl_max_t0")
            srec = {"scored_utc": iso(now), "t0_utc": fc["t0_utc"], "horizon_min": h, "target_utc": iso(target),
                    "model_version": (fc.get("model") or {}).get("model_version"), "forecast_reason": fc.get("reason"),
                    "actual_site_refl_max": actual, "persistence_site_refl_max_t0": persist}
            s1 = fc.get("stage1") or {}
            srec["stage1_refl"] = err_block(s1.get(f"y_refl_{h}"), actual, persist)
            s1p = fc.get("stage1_prob") or {}
            if s1p:
                prob_blk = {}
                for thr_i in (20, 35):
                    pk = f"prob_refl{thr_i}_{h}"
                    pv = s1p.get(pk)
                    if pv is not None and math.isfinite(float(pv)):
                        y_bin = 1.0 if actual >= float(thr_i) else 0.0
                        p_bin = (1.0 if float(persist) >= float(thr_i) else 0.0) if (persist is not None and math.isfinite(float(persist))) else None
                        entry = {
                            "prob": float(pv),
                            "actual_exceeded": bool(y_bin > 0.5),
                            "brier": (float(pv) - y_bin) ** 2,
                            "persist_brier": ((p_bin - y_bin) ** 2) if p_bin is not None else None,
                        }
                        prob_blk[pk] = entry
                if prob_blk:
                    srec["stage1_prob"] = prob_blk
            if "site_prate_max" in rt:
                pa = float(rt["site_prate_max"])
                pp = float(r0["site_prate_max"]) if (r0 is not None and "site_prate_max" in r0) else (fc.get("persistence") or {}).get("site_prate_max_t0")
                srec["stage1_prate"] = err_block(s1.get(f"y_prate_{h}"), pa, pp)
                srec["actual_site_prate_max"] = pa
                srec["persistence_site_prate_max_t0"] = pp

            # Stage 2 maps (both horizons are produced; +30 is the primary one)
            s2 = fc.get("stage2") or {}
            grid_file = s2.get("pred_grid")
            ch = f"refl_p{h}"
            if grid_file and Path(grid_file).exists():
                try:
                    with np.load(grid_file) as z:
                        pg = np.clip(z[ch].astype(np.float32), 0.0, tw.REFL_MAX_CLIP) if ch in z.files else None
                    if pg is not None:
                        act_g = refl_for_compare(rt)
                        rs, cs = site_box_resized()
                        pmax = float(np.nanmax(pg[rs, cs]))
                        amax = float(np.nanmax(act_g[rs, cs]))
                        ppersist = refl_for_compare(r0) if r0 is not None else None
                        blk = err_block(pmax, amax, float(np.nanmax(ppersist[rs, cs])) if ppersist is not None else None)
                        blk["actual_native_site_max"] = actual
                        blk["full_grid"] = grid_err(pg, act_g)
                        blk["full_grid_persistence"] = grid_err(ppersist, act_g) if ppersist is not None else None
                        # site-box pixels only
                        blk["site_box_grid"] = grid_err(pg[rs, cs], act_g[rs, cs])
                        srec["stage2_refl"] = blk
                except Exception as e:
                    srec["stage2_error"] = repr(e)
            elif s2.get(ch):
                srec["stage2_refl"] = {"note": "predicted grid pruned; scalar only", **err_block(s2[ch].get("site_max"), None, persist)}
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
def _agg(rows, get_pred_err, get_pers_err):
    pe = [get_pred_err(r) for r in rows]; pe = [x for x in pe if x is not None and math.isfinite(float(x))]
    pp = [get_pers_err(r) for r in rows]; pp = [x for x in pp if x is not None and math.isfinite(float(x))]
    out = {"n": len(pe)}
    if pe:
        out["mae"] = float(np.mean(pe)); out["rmse"] = float(np.sqrt(np.mean(np.square(pe))))
    if pp:
        out["persistence_n"] = len(pp); out["persistence_mae"] = float(np.mean(pp)); out["persistence_rmse"] = float(np.sqrt(np.square(pp).mean()))
    if pe and pp and out.get("persistence_mae"):
        out["mae_skill_vs_persistence"] = 1.0 - out["mae"] / out["persistence_mae"]
    return out


def _agg_prob(rows: list[dict], prob_key: str) -> dict:
    recs = [(r.get("stage1_prob") or {}).get(prob_key) for r in rows]
    recs = [x for x in recs if isinstance(x, dict) and x.get("brier") is not None and math.isfinite(float(x["brier"]))]
    out: dict = {"n": len(recs)}
    if not recs:
        return out
    out["brier"] = float(np.mean([float(x["brier"]) for x in recs]))
    out["mean_prob"] = float(np.mean([float(x["prob"]) for x in recs if x.get("prob") is not None]))
    out["observed_freq"] = float(np.mean([1.0 if x.get("actual_exceeded") else 0.0 for x in recs]))
    pb = [float(x["persist_brier"]) for x in recs if x.get("persist_brier") is not None and math.isfinite(float(x["persist_brier"]))]
    if pb:
        out["persistence_brier"] = float(np.mean(pb))
    return out


def _is_wet_score(r: dict) -> bool:
    act = r.get("actual_site_refl_max")
    pers = r.get("persistence_site_refl_max_t0")
    return bool(
        (act is not None and float(act) >= tw.WET_DBZ_THRESHOLD)
        or (pers is not None and float(pers) >= tw.WET_DBZ_THRESHOLD)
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
            "stage1_site_refl": _agg(rh, lambda r: (r.get("stage1_refl") or {}).get("abs_err"), lambda r: (r.get("stage1_refl") or {}).get("persist_abs_err")),
            "stage1_site_prate": _agg(rh, lambda r: (r.get("stage1_prate") or {}).get("abs_err"), lambda r: (r.get("stage1_prate") or {}).get("persist_abs_err")),
            "stage1_prob": {
                f"prob_refl20_{h}": _agg_prob(rh, f"prob_refl20_{h}"),
                f"prob_refl35_{h}": _agg_prob(rh, f"prob_refl35_{h}"),
            },
            "stage2_site_refl": _agg(rh, lambda r: (r.get("stage2_refl") or {}).get("abs_err"), lambda r: (r.get("stage2_refl") or {}).get("persist_abs_err")),
            "stage2_full_grid_refl": _agg(rh, lambda r: ((r.get("stage2_refl") or {}).get("full_grid") or {}).get("mae"),
                                         lambda r: ((r.get("stage2_refl") or {}).get("full_grid_persistence") or {}).get("mae")),
            "stage2_full_grid_refl_rmse": _agg(rh, lambda r: ((r.get("stage2_refl") or {}).get("full_grid") or {}).get("rmse"),
                                              lambda r: ((r.get("stage2_refl") or {}).get("full_grid_persistence") or {}).get("rmse")),
        }

    def block(rows):
        res = {"scored": len(rows)}
        for h in HORIZONS:
            rh = [r for r in rows if r.get("horizon_min") == h]
            rh_wet = [r for r in rh if _is_wet_score(r)]
            hm = horizon_metrics(rh, h)
            hm["wet_only"] = horizon_metrics(rh_wet, h)
            res[f"h{h}"] = hm
        return res

    scored_keys = {(s.get("t0_utc"), s.get("horizon_min")) for s in scores}
    pending = sum(1 for f in forecasts for h in HORIZONS if (f.get("t0_utc"), h) not in scored_keys)
    if forecasts:
        latest_forecast = max(forecasts, key=lambda f: f.get("t0_utc") or "")
    lf = None
    if latest_forecast:
        lf = {k: latest_forecast.get(k) for k in ("t0_utc", "created_utc", "reason", "stage1", "stage1_prob", "stage1_absent_columns", "stage1_nan_columns", "model", "persistence")}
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
                 "persistence = MRMS at t0. wet_only subsets cases where actual or persistence site reflectivity >= 20 dBZ.",
    }
    write_json_atomic(ROLLUP, out)
    return out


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
        rollup("share_unreachable", None, {})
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
    for t0, reason in targets:
        if iso(t0) in existing:
            log(f"t0 {iso(t0)} ({reason}) already forecast; skipping.")
            continue
        try:
            rec = forecast_slot(t0, goes, mrms, surf, local, models, reason)
        except Exception as e:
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
                f"persistence t0 site={fmt((rec.get('persistence') or {}).get('site_refl_max_t0'))}")

    new_scores = score_pending(mrms)
    pruned = prune_preds()
    elapsed = round(time.time() - t_start, 2)
    latest_fc = next((m for m in made if m.get("reason") == "latest"), None)
    r = rollup("ok", latest_fc, {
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
    log(f"done in {elapsed}s: forecasts+{len(made)} scores+{len(new_scores)} anomalies+{len(_RUN_ANOMALIES)} | "
        f"scored 24h={r['scores_last_24h']['scored']} all={r['scores_all_time']['scored']} | rollup -> {ROLLUP}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)

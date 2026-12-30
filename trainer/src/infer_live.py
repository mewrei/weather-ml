#!/usr/bin/env python
r"""10-minute live inference + retrospective verification for the weather-ML models on the GPU host.

Runs entirely on CPU (CUDA is hidden before torch is imported) so LM Studio keeps the RTX 3080.

Each run:
  1. Forecast: newest live GOES-16/19 or SatDump HRIT 4-frame sequence (t-30,-20,-10,t0) as 'realtime'
     plus bounded catch-up of any missed recent 10-minute slots as 'catchup' -> Stage 1 LightGBM
     (50 km, 25 km, and 5 km site max refl / precip rate at +30/+60 + 9 exceedance probabilities) and
     Two-Track Stage 2 U-Net (Online Radar + Advection-Residual best_online.pt when causal radar is
     valid, falling back to Offline Satellite-Only best.pt), recording issue_delay_min and
     effective_lead_min. Appended to logs\inference_forecasts.jsonl once per unique t0 slot; predicted
     grids cached in cache\live_preds\.
  2. Score: for every forecast whose t0+30 / t0+60 MRMS frame now exists with valid coverage,
     append paired scores (model vs actual vs persistence_as_issued vs advection_as_issued,
     plus grid contingency counts and multi-scale Fractions Skill Score) to
     logs\inference_scores.jsonl, keyed by (t0, horizon).
  3. Anomalies -> logs\inference_anomalies.jsonl (deduplicated).
  4. Rollup -> logs\inference_latest_rollup.json (target-time-windowed 24h, all-time across active +
     rotated logs\archive\ shards, and per-model_version aggregates with live CSI/POD/FAR, multi-scale
     FSS, Brier skill vs climatology/persistence/advection, min_n_paired skill suppression, and
     day-block bootstrap 95% confidence intervals).

Active checkpoints are resolved per stage and track from checkpoints\current.json (falling back to
legacy checkpoints\stage1_lgbm and checkpoints\stage2_unet\best.pt). Feature construction,
schema checks, Stage 1 prediction, radar caching, site box and the U-Net architecture
are imported directly from train_weather.py so inference cannot drift from training.

Usage: python infer_live.py [--backfill-score-recent] [--catchup-minutes N] [--max-catchup-slots K] [--force]
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the GPU / LM Studio's VRAM

import argparse
import datetime as dt
import json
import math
import re
import sys
import tempfile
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
STALE_GOES_MIN = max(10, int(os.environ.get("WEATHER_ML_STALE_GOES_MIN", "25")))
STALE_MRMS_MIN = 35
UNSCORED_GRACE_MIN = 90
MIN_PRECIP_WINDOW_60_SLOTS = tw.MIN_PRECIP_WINDOW_60_SLOTS
PRECIP_WINDOW_60_GRACE_MIN = 60
LARGE_ERR_DBZ = 15.0
PRED_KEEP_H = 48
CATCHUP_WINDOW_MIN = 180
MAX_CATCHUP_SLOTS_PER_RUN = 12
MIN_N_PAIRED_FOR_SKILL = 10
MIN_BOOTSTRAP_DAY_BLOCKS = 3
BOOTSTRAP_SAMPLES = 500
BOOTSTRAP_SEED = 20261228
FSS_THRESHOLDS_DBZ = (20, 35)
FSS_SCALES_KM = (4, 20, 50)
MAX_MODEL_VERSIONS_IN_ROLLUP = 8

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


def archived_jsonl_files(p: Path) -> list[Path]:
    """Return sorted `<parent>/archive/<stem>_YYYYMM.jsonl` rotation shards for `p`."""
    arch_dir = p.parent / "archive"
    if not arch_dir.is_dir():
        return []
    pat = re.compile(rf"^{re.escape(p.stem)}_\d{{6}}\.jsonl$")
    try:
        return sorted((f for f in arch_dir.iterdir() if f.is_file() and pat.match(f.name)), key=lambda f: f.name)
    except OSError:
        return []


def iter_jsonl_with_archives(p: Path):
    """Stream JSON objects from chronological `<parent>/archive/<stem>_YYYYMM.jsonl` shards followed by active `p`."""
    for src in (*archived_jsonl_files(p), p):
        if not src.is_file():
            continue
        try:
            with open(src, "r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            yield obj
                    except Exception:
                        pass
        except OSError:
            continue


def read_jsonl_with_archives(p: Path, *, dedup_keys: tuple[str, ...] | None = None) -> list[dict]:
    """Load all archived shards plus active `p`, optionally deduplicating on `dedup_keys` (latest record wins)."""
    if not dedup_keys:
        return list(iter_jsonl_with_archives(p))
    deduped: dict[tuple, dict] = {}
    passthrough: list[dict] = []
    for rec in iter_jsonl_with_archives(p):
        key = tuple(rec.get(k) for k in dedup_keys)
        if any(v is not None for v in key):
            if key in deduped:
                del deduped[key]
            deduped[key] = rec
        else:
            passthrough.append(rec)
    return [*passthrough, *deduped.values()]


def append_jsonl(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(clean(rec), default=str) + "\n")


def write_json_atomic(p: Path, obj) -> None:
    tw.atomic_write_text(p, json.dumps(clean(obj), indent=2, default=str))


INFER_LOG_MAX_BYTES = max(65536, int(os.environ.get("WEATHER_ML_INFER_LOG_MAX_BYTES", str(10 * 1024 * 1024))))
INFER_LOG_KEEP_DAYS = max(1, int(os.environ.get("WEATHER_ML_INFER_LOG_KEEP_DAYS", "30")))


def _record_timestamp_utc(rec: dict) -> dt.datetime | None:
    for k in ("target_utc", "t0_utc", "created_utc", "timestamp_utc"):
        v = rec.get(k)
        if isinstance(v, str) and v:
            parsed = parse_iso(v)
            if parsed is not None:
                return parsed.astimezone(dt.timezone.utc).replace(tzinfo=None) if parsed.tzinfo is not None else parsed
    return None


def rotate_jsonl_if_needed(
    path: Path,
    *,
    now: dt.datetime | None = None,
    max_bytes: int = INFER_LOG_MAX_BYTES,
    keep_days: int = INFER_LOG_KEEP_DAYS,
    min_keep_records: int = 144,
) -> dict:
    """Archive aged JSONL records into `<logs>/archive/<stem>_YYYYMM.jsonl` once `path` exceeds `max_bytes`."""
    if not path.is_file():
        return {"rotated": False, "archived_records": 0, "kept_records": 0}
    try:
        sz = path.stat().st_size
    except OSError:
        return {"rotated": False, "archived_records": 0, "kept_records": 0}
    if sz <= int(max_bytes):
        return {"rotated": False, "bytes": sz, "archived_records": 0, "kept_records": None}

    ref_now = now or utcnow()
    if ref_now.tzinfo is not None:
        ref_now = ref_now.astimezone(dt.timezone.utc).replace(tzinfo=None)
    cutoff = ref_now - dt.timedelta(days=max(1, int(keep_days)))
    raw_lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if len(raw_lines) <= max(1, int(min_keep_records)):
        return {"rotated": False, "bytes": sz, "archived_records": 0, "kept_records": len(raw_lines)}

    parsed_rows: list[tuple[dt.datetime | None, str]] = []
    for ln in raw_lines:
        ts_dt = None
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                ts_dt = _record_timestamp_utc(obj)
        except Exception:
            ts_dt = None
        parsed_rows.append((ts_dt, ln))

    keep_lines: list[str] = []
    arch_by_month: dict[str, list[str]] = {}
    for idx, (ts_dt, ln) in enumerate(parsed_rows):
        remaining = len(parsed_rows) - idx
        if remaining <= int(min_keep_records) or (ts_dt is not None and ts_dt >= cutoff):
            keep_lines.append(ln)
        else:
            ym = f"{ts_dt:%Y%m}" if ts_dt is not None else f"{ref_now:%Y%m}"
            arch_by_month.setdefault(ym, []).append(ln)

    # If size exceeded max_bytes purely with recent lines, archive the oldest half while preserving >= min_keep_records
    if not arch_by_month and len(parsed_rows) > int(min_keep_records) * 2:
        split_idx = min(len(parsed_rows) // 2, len(parsed_rows) - int(min_keep_records))
        keep_lines = [ln for _, ln in parsed_rows[split_idx:]]
        for ts_dt, ln in parsed_rows[:split_idx]:
            ym = f"{ts_dt:%Y%m}" if ts_dt is not None else f"{ref_now:%Y%m}"
            arch_by_month.setdefault(ym, []).append(ln)

    archived_count = sum(len(v) for v in arch_by_month.values())
    if archived_count == 0:
        return {"rotated": False, "bytes": sz, "archived_records": 0, "kept_records": len(keep_lines)}

    arch_dir = path.parent / "archive"
    arch_dir.mkdir(parents=True, exist_ok=True)
    archive_files: list[str] = []
    for ym, lines in sorted(arch_by_month.items()):
        dest = arch_dir / f"{path.stem}_{ym}.jsonl"
        existing_txt = dest.read_text(encoding="utf-8", errors="replace") if dest.is_file() else ""
        existing_set = {ln.strip() for ln in existing_txt.splitlines() if ln.strip()}
        new_lines = [ln for ln in lines if ln.strip() not in existing_set]
        if new_lines:
            if existing_txt and not existing_txt.endswith("\n"):
                existing_txt += "\n"
            tw.atomic_write_text(dest, existing_txt + "\n".join(new_lines) + "\n")
        archive_files.append(dest.name)

    tw.atomic_write_text(path, ("\n".join(keep_lines) + "\n") if keep_lines else "")
    return {
        "rotated": True,
        "bytes_before": sz,
        "bytes_after": path.stat().st_size,
        "archived_records": archived_count,
        "kept_records": len(keep_lines),
        "archive_files": archive_files,
    }


def rotate_inference_logs(now: dt.datetime | None = None) -> dict[str, dict]:
    ref = now or utcnow()
    return {
        "forecasts": rotate_jsonl_if_needed(FORECASTS, now=ref),
        "scores": rotate_jsonl_if_needed(SCORES, now=ref),
        "anomalies": rotate_jsonl_if_needed(ANOMALIES, now=ref),
    }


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
        _EXISTING_ANOMALIES = {k for a in iter_jsonl_with_archives(ANOMALIES) if (k := a.get("key"))}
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
        s2_online_best: Path | None = active.get("stage2_online_best")
        summary_path: Path = active["summary_path"]

        self.errors: list[str] = []
        self.s1_bundle: dict | None = None
        self.s1: dict = {}
        self.feat_cols: list[str] = []
        self.s2 = None
        self.s2_meta: dict | None = None
        self.g_mean = self.g_std = None
        self.refl_scale = tw.REFL_SCALE
        self.prate_scale = tw.PRATE_SCALE
        self.s2_online = None
        self.s2_online_meta: dict | None = None
        self.g_mean_online = self.g_std_online = None
        self.refl_scale_online = tw.REFL_SCALE
        self.prate_scale_online = tw.PRATE_SCALE
        self.meta = {
            "checkpoint_source": active.get("source"),
            "promoted_run_id": active.get("run_id"),
            "promoted_utc": active.get("promoted_utc"),
            "stage1_run_id": active.get("stage1_run_id") or active.get("run_id"),
            "stage2_run_id": active.get("stage2_run_id") or active.get("run_id"),
            "stage2_online_run_id": active.get("stage2_online_run_id"),
            "stage2_experimental": True,
        }
        try:
            bundle = tw.load_stage1_bundle(s1_dir)
            self.s1_bundle = bundle
            self.s1 = bundle["models"]
            self.feat_cols = bundle["feat_cols"]
            if not self.meta.get("stage1_run_id"):
                self.meta["stage1_run_id"] = (bundle.get("meta") or {}).get("run_id")
            self.meta["stage1_target_mode"] = bundle.get("target_mode")
            self.meta["stage1_schema_hash"] = bundle.get("schema_hash")
            self.meta["stage1_multiscale_models"] = sorted(bundle.get("multiscale_models", {}))
            self.meta["stage1_prob_models"] = sorted(bundle.get("prob_models", {}))
            self.meta["stage1_direct_prob_models"] = sorted(bundle.get("direct_prob_models", {}))
            if not self.s1:
                self.errors.append("no Stage 1 LightGBM models found")
        except Exception as e:
            self.errors.append(f"stage1 load failed: {e!r}")
        try:
            import torch
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
            ck = tw.safe_torch_load(s2_best, map_location="cpu")
            m, s2_meta = tw.load_stage2_checkpoint_model(ck, "cpu")
            self.s2 = m
            self.s2_meta = s2_meta
            self.g_mean = np.asarray(ck["g_mean"], np.float32)
            self.g_std = np.asarray(ck["g_std"], np.float32)
            self.refl_scale = float(s2_meta.get("refl_scale", tw.REFL_SCALE))
            self.prate_scale = float(s2_meta.get("prate_scale", tw.PRATE_SCALE))
            self.meta["stage2_run_id"] = active.get("stage2_run_id") or ck.get("run_id")
            self.meta["stage2_epoch"] = ck.get("epoch")
            self.meta["stage2_in_channels"] = s2_meta.get("in_channels")
            self.meta["stage2_out_channels"] = list(s2_meta.get("out_channels", []))
        except Exception as e:
            self.errors.append(f"stage2 load failed: {e!r}")
        try:
            st = s2_best.stat()
            self.meta["stage2_best_mtime_utc"] = iso(dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).replace(tzinfo=None))
            self.meta["stage2_best_bytes"] = st.st_size
        except OSError:
            pass
        if isinstance(s2_online_best, Path) and s2_online_best.is_file():
            try:
                import torch
                torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
                ck_on = tw.safe_torch_load(s2_online_best, map_location="cpu")
                m_on, s2o_meta = tw.load_stage2_checkpoint_model(ck_on, "cpu")
                self.s2_online = m_on
                self.s2_online_meta = s2o_meta
                self.g_mean_online = np.asarray(ck_on["g_mean"], np.float32)
                self.g_std_online = np.asarray(ck_on["g_std"], np.float32)
                self.refl_scale_online = float(s2o_meta.get("refl_scale", tw.REFL_SCALE))
                self.prate_scale_online = float(s2o_meta.get("prate_scale", tw.PRATE_SCALE))
                self.meta["stage2_online_run_id"] = active.get("stage2_online_run_id") or ck_on.get("run_id")
                self.meta["stage2_online_epoch"] = ck_on.get("epoch")
                self.meta["stage2_online_in_channels"] = s2o_meta.get("in_channels")
                self.meta["stage2_online_out_channels"] = list(s2o_meta.get("out_channels", []))
                st_on = s2_online_best.stat()
                self.meta["stage2_online_best_mtime_utc"] = iso(
                    dt.datetime.fromtimestamp(st_on.st_mtime, dt.timezone.utc).replace(tzinfo=None)
                )
                self.meta["stage2_online_best_bytes"] = st_on.st_size
            except Exception as e:
                self.errors.append(f"stage2_online load failed: {e!r}")
        tracks_loaded: list[str] = []
        if self.s2 is not None:
            tracks_loaded.append("offline_satellite")
        if self.s2_online is not None:
            tracks_loaded.append("online_radar_residual")
        self.meta["stage2_tracks_loaded"] = tracks_loaded
        self.meta["stage2_experimental"] = bool(self.s2_online is None)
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
        s1_rid = self.meta.get("stage1_run_id")
        s2_rid = self.meta.get("stage2_run_id")
        s2o_rid = self.meta.get("stage2_online_run_id") if self.s2_online is not None else None
        if s1_rid and s2_rid and s1_rid != s2_rid:
            run_tag = f"s1:{s1_rid}+s2:{s2_rid}"
            if s2o_rid and s2o_rid != s2_rid:
                run_tag += f"+s2on:{s2o_rid}"
        elif s2o_rid and s2_rid and s2o_rid != s2_rid:
            run_tag = f"s1:{s1_rid or s2_rid}+s2:{s2_rid}+s2on:{s2o_rid}"
        else:
            run_tag = self.meta.get("promoted_run_id") or s1_rid or s2_rid or self.meta.get("summary_run_id") or "legacy"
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


def select_forecast_targets(
    goes: dict[dt.datetime, Path],
    existing_t0_isos: set[str],
    now: dt.datetime,
    *,
    catchup_window_min: int = CATCHUP_WINDOW_MIN,
    max_catchup_slots: int = MAX_CATCHUP_SLOTS_PER_RUN,
    cold_start_catchup_min: int | None = None,
) -> list[tuple[dt.datetime, str]]:
    """Select newest slot ('realtime' when within STALE_GOES_MIN, else 'catchup') plus bounded missed 10-min slots."""
    if not goes:
        return []
    latest_goes = max(goes)
    latest_reason = (
        "realtime"
        if (now - latest_goes) <= dt.timedelta(minutes=STALE_GOES_MIN)
        else "catchup"
    )
    targets: list[tuple[dt.datetime, str]] = [(latest_goes, latest_reason)]

    parsed_existing = [parse_iso(ts) for ts in existing_t0_isos if ts]
    valid_existing = [t for t in parsed_existing if t is not None and t < latest_goes]
    win_td = dt.timedelta(minutes=max(0, int(catchup_window_min)))
    window_floor = latest_goes - win_td
    recency_floor = now - win_td
    floor_dt: dt.datetime | None = None
    if valid_existing:
        last_t0 = max(valid_existing)
        if (latest_goes - last_t0) <= win_td and (now - latest_goes) <= win_td:
            floor_dt = max(last_t0, window_floor, recency_floor)
        elif (now - latest_goes) <= win_td:
            floor_dt = max(window_floor, recency_floor)
    elif cold_start_catchup_min is not None and cold_start_catchup_min > 0:
        floor_dt = latest_goes - dt.timedelta(minutes=int(cold_start_catchup_min))

    if floor_dt is not None and max_catchup_slots > 0:
        missed = sorted(
            s
            for s in goes
            if floor_dt < s < latest_goes
            and iso(s) not in existing_t0_isos
            and all((s + dt.timedelta(minutes=o)) in goes for o in HIST_OFFSETS)
        )
        for s in missed[-int(max_catchup_slots):]:
            targets.append((s, "catchup"))
    return targets


def forecast_slot(
    t0,
    goes,
    mrms,
    surf,
    local,
    models: Models,
    reason: str,
    *,
    issued_now: dt.datetime | None = None,
) -> dict | None:
    seq = {o: t0 + dt.timedelta(minutes=o) for o in HIST_OFFSETS}
    missing = [iso(s) for s in seq.values() if s not in goes]
    if missing:
        anomaly("missing_goes_sequence", "warning", {"missing_slots": missing, "reason": reason}, t0)
        return None
    created_dt = issued_now or utcnow()
    issue_delay_min = round((created_dt - t0).total_seconds() / 60.0, 2)
    rec: dict = {
        "created_utc": iso(created_dt),
        "t0_utc": iso(t0),
        "reason": reason,
        "issue_delay_min": issue_delay_min,
        "effective_lead_min": {str(h): round(float(h) - issue_delay_min, 2) for h in HORIZONS},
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
    r_adv_prev: dict | None = None
    if r0 is not None:
        r0_refl_val = max(0.0, float(r0["site_refl_max"]))
        r0_5km_raw = tw._radar_box_max_dbz(r0, "5km")
        r0_5km_val = float(r0_5km_raw) if math.isfinite(r0_5km_raw) else None
        r0_25km_raw = tw._radar_box_max_dbz(r0, "25km")
        r0_25km_val = float(r0_25km_raw) if math.isfinite(r0_25km_raw) else None
        r0_prate_raw = float(r0["site_prate_max"]) if "site_prate_max" in r0 else float("nan")
        r0_prate_val = max(0.0, r0_prate_raw) if math.isfinite(r0_prate_raw) else None
        r0_valid_frac = float(r0["site_refl_valid"]) if "site_refl_valid" in r0 else None
        resized_stats = grid_stats(refl_for_compare(r0))
        rec["persistence_as_issued"] = {
            "available": True,
            "slot_utc": iso(r0_slot),
            "lag_min": lag_min,
            "site_refl_max_t0": r0_refl_val,
            "site_5km_refl_max_t0": r0_5km_val,
            "site_25km_refl_max_t0": r0_25km_val,
            "site_refl_valid_t0": r0_valid_frac,
            "site_prate_max_t0": r0_prate_val,
            "resized": resized_stats,
        }
        rec["persistence"] = {
            "site_refl_max_t0": r0_refl_val,
            "site_5km_refl_max_t0": r0_5km_val,
            "site_25km_refl_max_t0": r0_25km_val,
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
                extra_box_slices=tw.extra_site_box_slices(),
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
            r_adv_prev = None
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
            "site_5km_refl_max_t0": None,
            "site_25km_refl_max_t0": None,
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
    s1_ms_out = {}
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
                row_with_anchors = {**row_for_bundle, **tw.build_stage1_anchor_helpers(r0, adv_fc_for_s1)}
                df_row = pd.DataFrame([row_with_anchors])
                preds_df, probs_df = tw.predict_stage1_df(models.s1_bundle, df_row)
                ms_preds_df = tw.predict_stage1_multiscale_df(models.s1_bundle, df_row)
                for tgt, arr in preds_df.items():
                    if len(arr) and math.isfinite(float(arr[0])):
                        s1_out[tgt] = float(arr[0])
                for tgt, arr in ms_preds_df.items():
                    if len(arr) and math.isfinite(float(arr[0])):
                        s1_ms_out[tgt] = float(arr[0])
                for pname, arr in probs_df.items():
                    if len(arr) and math.isfinite(float(arr[0])):
                        s1_prob_out[pname] = float(arr[0])
        except Exception as e:
            anomaly("model_error", "error", {"stage": "stage1", "error": repr(e)}, t0)
    else:
        anomaly("model_error", "error", {"stage": "stage1", "error": "Stage 1 bundle not loaded"}, t0)
    rec["stage1"] = s1_out
    if s1_ms_out:
        rec["stage1_multiscale"] = s1_ms_out
    if s1_prob_out:
        rec["stage1_prob"] = s1_prob_out

    # ---- Stage 2 (Two-Track U-Net on CPU: Online Radar + Advection-Residual when causal radar r0 is valid,
    #      automatically falling back to Offline Satellite-Only during MRMS/internet outages)
    s2_online_m = getattr(models, "s2_online", None)
    s2_offline_m = getattr(models, "s2", None)
    use_online_s2 = (r0 is not None) and (s2_online_m is not None)
    s2_out: dict = {
        "experimental": not bool(use_online_s2),
    }
    pred_path = None
    if use_online_s2 or s2_offline_m is not None:
        try:
            import torch
            tstart = time.time()
            if use_online_s2 and r0 is not None and s2_online_m is not None:
                x_goes = tw.normalize_goes_stack(
                    frames,
                    getattr(models, "g_mean_online", models.g_mean),
                    getattr(models, "g_std_online", models.g_std),
                )
                refl_scale_used = float(getattr(models, "refl_scale_online", models.refl_scale))
                prate_scale_used = float(getattr(models, "prate_scale_online", models.prate_scale))
                extra_x, anchor_refl = tw.build_stage2_online_tensors(
                    r0,
                    r_adv_prev,
                    adv_fc_for_s1,
                    refl_scale=refl_scale_used,
                    prate_scale=prate_scale_used,
                )
                x = torch.from_numpy(np.concatenate([x_goes, extra_x], axis=0)[None])
                with torch.no_grad():
                    raw_p = s2_online_m(x).float().numpy()[0]
                s2_on_meta = getattr(models, "s2_online_meta", None) or {}
                s2_tmode = str(s2_on_meta.get("target_mode") or "advection_residual")
                p_refl = (raw_p[:2] + anchor_refl) if s2_tmode == "advection_residual" else raw_p[:2]
                s2_track = "online_radar_residual"
                s2_fallback_reason = None
            else:
                assert s2_offline_m is not None
                x = torch.from_numpy(tw.normalize_goes_stack(frames, models.g_mean, models.g_std)[None])
                with torch.no_grad():
                    raw_p = s2_offline_m(x).float().numpy()[0]
                s2_off_meta = getattr(models, "s2_meta", None) or {}
                s2_tmode = str(s2_off_meta.get("target_mode") or "direct")
                p_refl = raw_p[:2]
                refl_scale_used = models.refl_scale
                prate_scale_used = models.prate_scale
                s2_track = "offline_satellite"
                s2_fallback_reason = "no_valid_causal_radar" if (s2_online_m is not None and r0 is None) else None

            s2_out["forward_s"] = round(time.time() - tstart, 3)
            s2_out["track"] = s2_track
            s2_out["target_mode"] = s2_tmode
            if s2_fallback_reason:
                s2_out["fallback_reason"] = s2_fallback_reason
            refl30_raw = p_refl[0] * refl_scale_used
            refl60_raw = p_refl[1] * refl_scale_used
            prate30_raw = np.expm1(np.clip(raw_p[2], -5.0, 5.0) * math.log1p(prate_scale_used))
            refl30 = np.clip(refl30_raw, 0.0, tw.REFL_MAX_CLIP)
            refl60 = np.clip(refl60_raw, 0.0, tw.REFL_MAX_CLIP)
            prate30 = np.clip(prate30_raw, 0.0, None)
            s2_out["refl_p30"] = grid_stats(refl30)
            s2_out["refl_p60"] = grid_stats(refl60)
            s2_out["prate_p30"] = grid_stats(prate30)
            s2_out["raw_min"] = {"refl_p30": float(np.min(refl30_raw)), "refl_p60": float(np.min(refl60_raw)), "prate_p30": float(np.min(prate30_raw))}
            s2_out["raw_max"] = {"refl_p30": float(np.max(refl30_raw)), "refl_p60": float(np.max(refl60_raw)), "prate_p30": float(np.max(prate30_raw))}
            s2_out["raw_log_prate_min"] = float(np.min(raw_p[2]))
            finite = bool(np.isfinite(raw_p).all()) and bool(np.isfinite(p_refl).all())
            s2_out["finite"] = finite

            extra_prob_npz: dict[str, np.ndarray] = {}
            if raw_p.shape[0] >= 7:
                rs, cs = site_box_resized()
                exc_out: dict[str, dict] = {}
                for ei, pname in enumerate(("prob_refl20_p30", "prob_refl35_p30", "prob_refl20_p60", "prob_refl35_p60")):
                    lgt = np.clip(raw_p[3 + ei], -30.0, 30.0)
                    pg = (1.0 / (1.0 + np.exp(-lgt))).astype(np.float32)
                    extra_prob_npz[pname] = pg.astype(np.float16)
                    box_p = pg[rs, cs]
                    box_fin = box_p[np.isfinite(box_p)]
                    fin_p = pg[np.isfinite(pg)]
                    exc_out[pname] = {
                        "site_max": float(box_fin.max()) if box_fin.size else None,
                        "site_mean": float(box_fin.mean()) if box_fin.size else None,
                        "grid_max": float(fin_p.max()) if fin_p.size else None,
                        "grid_mean": float(fin_p.mean()) if fin_p.size else None,
                        "grid_frac_ge50": float((fin_p >= 0.5).mean()) if fin_p.size else None,
                    }
                s2_out["exceedance_probs"] = exc_out

            PREDS.mkdir(parents=True, exist_ok=True)
            pred_path = PREDS / f"{t0:%Y%m%d_%H%M}.npz"
            extra_adv_npz = {
                f"adv_{k}": v.astype(np.float16)
                for k, v in adv_grids.items()
                if isinstance(v, np.ndarray)
            }
            fd, tmp_str = tempfile.mkstemp(prefix=f".{pred_path.name}.tmp.", dir=str(PREDS))
            tmp = Path(tmp_str)
            try:
                with os.fdopen(fd, "wb") as fh:
                    np.savez_compressed(
                        fh,
                        refl_p30=refl30.astype(np.float16),
                        refl_p60=refl60.astype(np.float16),
                        prate_p30=prate30.astype(np.float16),
                        t0_utc=iso(t0),
                        stage2_track=s2_track,
                        model_version=str(models.meta.get("model_version")),
                        **extra_prob_npz,
                        **extra_adv_npz,
                    )
                tw._chmod_umask_readable(tmp)
                tw._os_replace_with_retry(tmp, pred_path)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            s2_out["pred_grid"] = str(pred_path)
        except Exception as e:
            anomaly("model_error", "error", {"stage": "stage2", "error": repr(e)}, t0)
    else:
        if s2_online_m is not None and s2_offline_m is None and r0 is None:
            skip_reason = "stage2_online_loaded_but_no_valid_causal_radar_and_offline_unavailable"
            s2_out["skipped"] = True
            s2_out["skip_reason"] = skip_reason
            anomaly(
                "model_error",
                "error",
                {
                    "stage": "stage2",
                    "error": skip_reason,
                    "stage2_online_loaded": True,
                    "stage2_offline_loaded": False,
                    "causal_radar_r0": False,
                },
                t0,
            )
        else:
            anomaly("model_error", "error", {"stage": "stage2", "error": "checkpoint not loaded"}, t0)
    rec["stage2"] = s2_out

    # ---- sanity anomalies
    vals = {}
    for k, v in s1_out.items():
        vals[f"stage1.{k}"] = v
    for k, v in s1_ms_out.items():
        vals[f"stage1_multiscale.{k}"] = v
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


def _integral_box_sum_2d(arr_f64: np.ndarray, half_w: int) -> np.ndarray:
    """Exact 2D clamped neighborhood box sum via summed-area table in O(H*W) independent of window size."""
    h, w = arr_f64.shape
    if half_w <= 0:
        return arr_f64.copy()
    sat = np.pad(arr_f64, ((1, 0), (1, 0)), mode="constant", constant_values=0.0).cumsum(axis=0).cumsum(axis=1)
    rr = np.arange(h)
    cc = np.arange(w)
    r0 = np.maximum(0, rr - half_w)[:, None]
    r1 = np.minimum(h, rr + half_w + 1)[:, None]
    c0 = np.maximum(0, cc - half_w)[None, :]
    c1 = np.minimum(w, cc + half_w + 1)[None, :]
    return sat[r1, c1] - sat[r0, c1] - sat[r1, c0] + sat[r0, c0]


def _contingency_from_counts(hits: int, misses: int, false_alarms: int) -> dict:
    denom = hits + misses + false_alarms
    return {
        "hits": int(hits),
        "misses": int(misses),
        "false_alarms": int(false_alarms),
        "csi": float(hits / denom) if denom > 0 else None,
        "pod": float(hits / (hits + misses)) if (hits + misses) > 0 else None,
        "far": float(false_alarms / (hits + false_alarms)) if (hits + false_alarms) > 0 else None,
    }


def compute_grid_contingency(
    pred: np.ndarray,
    actual: np.ndarray,
    *,
    thresholds: tuple[int | float, ...] = FSS_THRESHOLDS_DBZ,
) -> dict[str, dict]:
    """Pixel-level contingency counts and CSI/POD/FAR over the common finite pixel domain."""
    ok = np.isfinite(pred) & np.isfinite(actual)
    n_pix = int(ok.sum())
    if n_pix == 0:
        return {}
    pv = pred[ok]
    av = actual[ok]
    out: dict[str, dict] = {}
    for thr in thresholds:
        tf = float(thr)
        po = pv >= tf
        ao = av >= tf
        hits = int(np.sum(po & ao))
        misses = int(np.sum((~po) & ao))
        fa = int(np.sum(po & (~ao)))
        out[f"thr_{int(round(tf))}"] = {
            "threshold_dbz": tf,
            "n_pixels": n_pix,
            **_contingency_from_counts(hits, misses, fa),
        }
    return out


def compute_fss_multi_scale(
    pred: np.ndarray,
    actual: np.ndarray,
    *,
    thresholds: tuple[int | float, ...] = FSS_THRESHOLDS_DBZ,
    scales_km: tuple[int | float, ...] = FSS_SCALES_KM,
    km_per_px: float | None = None,
) -> dict[str, dict[str, dict]]:
    """Multi-scale Fractions Skill Score (Roberts & Lean 2008) over finite coverage using 2D integral images."""
    if pred.ndim != 2 or actual.ndim != 2 or pred.shape != actual.shape:
        return {}
    ok = np.isfinite(pred) & np.isfinite(actual)
    n_pix = int(ok.sum())
    if n_pix == 0:
        return {}
    if km_per_px is None:
        ky, kx = adv.grid_km_per_pixel(
            pred.shape[0], pred.shape[1],
            tw.cfg.LAT_MIN, tw.cfg.LAT_MAX, tw.cfg.LON_MIN, tw.cfg.LON_MAX, tw.SITE_LAT,
        )
        mean_km = max(0.25, 0.5 * (float(ky) + float(kx)))
    else:
        mean_km = max(0.25, float(km_per_px))

    val_f64 = ok.astype(np.float64)
    # Precompute valid-pixel denominator per neighborhood radius once across thresholds
    scale_specs: list[tuple[str, int, int, np.ndarray]] = []
    for skm in scales_km:
        raw_w = max(1, int(round(float(skm) / mean_km)))
        w_px = raw_w if (raw_w % 2 == 1) else (raw_w + 1)
        half_w = w_px // 2
        v_sum = np.maximum(_integral_box_sum_2d(val_f64, half_w), 1.0)
        scale_specs.append((f"scale_{int(round(float(skm)))}km", w_px, half_w, v_sum))

    out: dict[str, dict[str, dict]] = {}
    for thr in thresholds:
        tf = float(thr)
        ind_f = ((pred >= tf) & ok).astype(np.float64)
        ind_o = ((actual >= tf) & ok).astype(np.float64)
        t_dict: dict[str, dict] = {}
        for skey, w_px, half_w, v_sum in scale_specs:
            ff = (_integral_box_sum_2d(ind_f, half_w) / v_sum)[ok]
            fo = (_integral_box_sum_2d(ind_o, half_w) / v_sum)[ok]
            mse = float(np.mean((ff - fo) ** 2))
            mse_ref = float(np.mean(ff ** 2 + fo ** 2))
            t_dict[skey] = {
                "window_px": int(w_px),
                "n_pixels": n_pix,
                "mse": mse,
                "mse_ref": mse_ref,
                "fss": float(1.0 - mse / mse_ref) if mse_ref > 0.0 else None,
            }
        out[f"thr_{int(round(tf))}"] = t_dict
    return out


def grid_err(pred, actual, *, include_spatial_skill: bool = True):
    if pred is None or actual is None:
        return {"mae": None, "rmse": None, "n_pixels": 0}
    ok = np.isfinite(pred) & np.isfinite(actual)
    if not ok.any():
        return {"mae": None, "rmse": None, "n_pixels": 0}
    e = pred[ok] - actual[ok]
    res: dict = {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))), "n_pixels": int(ok.sum())}
    if include_spatial_skill and pred.ndim == 2 and actual.ndim == 2:
        res["contingency"] = compute_grid_contingency(pred, actual)
        res["fss"] = compute_fss_multi_scale(pred, actual)
    return res


def _resolve_issued_persistence(fc: dict) -> dict:
    """Resolve the persistence state that was actually available when forecast `fc` was issued."""
    if isinstance(fc.get("persistence_as_issued"), dict):
        pai = fc["persistence_as_issued"]
        avail = bool(pai.get("available"))
        slot = parse_iso(pai.get("slot_utc")) if avail else None
        lag = pai.get("lag_min") if avail else None
        refl = pai.get("site_refl_max_t0") if avail else None
        refl_5km = pai.get("site_5km_refl_max_t0") if avail else None
        refl_25km = pai.get("site_25km_refl_max_t0") if avail else None
        prate = pai.get("site_prate_max_t0") if avail else None
        resized_site_max = ((pai.get("resized") or {}).get("site_max")) if avail else None
    else:
        # Pre-Wave-1.5 legacy forecast record fallback
        legacy_p = fc.get("persistence") or {}
        slot = parse_iso(fc.get("mrms_persistence_slot_utc"))
        lag = fc.get("mrms_persistence_lag_min")
        refl = legacy_p.get("site_refl_max_t0")
        refl_5km = legacy_p.get("site_5km_refl_max_t0")
        refl_25km = legacy_p.get("site_25km_refl_max_t0")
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
        "site_5km_refl_max_t0": float(refl_5km) if (refl_5km is not None and math.isfinite(float(refl_5km))) else None,
        "site_25km_refl_max_t0": float(refl_25km) if (refl_25km is not None and math.isfinite(float(refl_25km))) else None,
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


def _prob_brier_entry(pv: float, actual_val: float | None, persist_val: float | None, advect_val: float | None, thr_dbz: float) -> dict | None:
    if actual_val is None or not math.isfinite(float(actual_val)):
        return None
    y_bin = 1.0 if float(actual_val) >= float(thr_dbz) else 0.0
    p_bin = (1.0 if float(persist_val) >= float(thr_dbz) else 0.0) if (persist_val is not None and math.isfinite(float(persist_val))) else None
    a_bin = (1.0 if float(advect_val) >= float(thr_dbz) else 0.0) if (advect_val is not None and math.isfinite(float(advect_val))) else None
    return {
        "prob": float(pv),
        "actual_exceeded": bool(y_bin > 0.5),
        "brier": (float(pv) - y_bin) ** 2,
        "persist_brier": ((p_bin - y_bin) ** 2) if p_bin is not None else None,
        "advect_brier": ((a_bin - y_bin) ** 2) if a_bin is not None else None,
    }


def _grid_prob_brier_entry(
    prob_grid: np.ndarray | None,
    act_grid: np.ndarray | None,
    persist_grid: np.ndarray | None,
    adv_grid: np.ndarray | None,
    thr_dbz: float,
    site_slices: tuple[slice, slice] | None = None,
) -> dict | None:
    """Pixel-averaged Brier score for a Stage 2 spatial exceedance probability map paired with persistence & advection."""
    if prob_grid is None or act_grid is None or prob_grid.shape != act_grid.shape:
        return None
    ok = np.isfinite(prob_grid) & np.isfinite(act_grid)
    n_pix = int(ok.sum())
    if n_pix == 0:
        return None
    pv = np.clip(prob_grid[ok].astype(np.float64), 0.0, 1.0)
    yb = (act_grid[ok] >= float(thr_dbz)).astype(np.float64)
    brier = float(np.mean((pv - yb) ** 2))
    obs_freq = float(np.mean(yb))

    persist_brier = None
    if persist_grid is not None and persist_grid.shape == act_grid.shape:
        ok_p = ok & np.isfinite(persist_grid)
        if ok_p.any():
            pb = (persist_grid[ok_p] >= float(thr_dbz)).astype(np.float64)
            yp = (act_grid[ok_p] >= float(thr_dbz)).astype(np.float64)
            persist_brier = float(np.mean((pb - yp) ** 2))

    advect_brier = None
    if adv_grid is not None and adv_grid.shape == act_grid.shape:
        ok_a = ok & np.isfinite(adv_grid)
        if ok_a.any():
            ab = (adv_grid[ok_a] >= float(thr_dbz)).astype(np.float64)
            ya = (act_grid[ok_a] >= float(thr_dbz)).astype(np.float64)
            advect_brier = float(np.mean((ab - ya) ** 2))

    site_exceeded = bool(obs_freq > 0.0)
    site_prob_max = None
    if site_slices is not None:
        rs_s, cs_s = site_slices
        act_box = act_grid[rs_s, cs_s]
        if np.isfinite(act_box).any():
            site_exceeded = bool(float(np.nanmax(act_box)) >= float(thr_dbz))
        p_box = prob_grid[rs_s, cs_s]
        if np.isfinite(p_box).any():
            site_prob_max = float(np.clip(np.nanmax(p_box), 0.0, 1.0))

    return {
        "prob": float(np.mean(pv)),
        "site_prob_max": site_prob_max,
        "observed_freq": obs_freq,
        "actual_exceeded": site_exceeded,
        "n_pixels": n_pix,
        "brier": brier,
        "persist_brier": persist_brier,
        "advect_brier": advect_brier,
    }


def score_pending(mrms) -> list[dict]:
    forecasts = read_jsonl_with_archives(FORECASTS, dedup_keys=("t0_utc",))
    scored = {(s.get("t0_utc"), s.get("horizon_min")) for s in iter_jsonl_with_archives(SCORES)}
    now = utcnow()
    new_scores = []
    for fc in forecasts:
        t0_key = fc.get("t0_utc")
        if not t0_key or all((t0_key, h) in scored for h in HORIZONS):
            continue
        t0 = parse_iso(t0_key)
        if t0 is None:
            continue
        created_dt = parse_iso(fc.get("created_utc"))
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

            s1p = fc.get("stage1_prob") or {}
            pv_p60_raw = s1p.get("prob_precip_site_60") if h == 60 else None
            has_p60_pred = False
            pv_p60 = 0.0
            if pv_p60_raw is not None:
                try:
                    pv_p60 = float(pv_p60_raw)
                    has_p60_pred = math.isfinite(pv_p60)
                except (TypeError, ValueError):
                    has_p60_pred = False
            win_5km_vals: list[float] = []
            if has_p60_pred:
                for off_f in tw.RADAR_FWD_OFFSETS:
                    ts_f = t0 + dt.timedelta(minutes=off_f)
                    if ts_f in mrms:
                        try:
                            rf = rt if off_f == 60 else tw.cached_radar(mrms[ts_f], "mrms")
                            if tw.is_site_radar_valid(rf):
                                vf = tw._radar_box_max_dbz(rf, "5km")
                                if math.isfinite(vf):
                                    win_5km_vals.append(float(vf))
                        except Exception:
                            pass
                if (
                    len(win_5km_vals) < MIN_PRECIP_WINDOW_60_SLOTS
                    and now <= target + dt.timedelta(minutes=PRECIP_WINDOW_60_GRACE_MIN)
                ):
                    # Defer finalizing (t0, 60) within the bounded grace window so MRMS catch-up can fill +10..+50m slots.
                    continue

            actual = max(0.0, float(rt["site_refl_max"]))
            act_5km_raw = tw._radar_box_max_dbz(rt, "5km")
            actual_5km = float(act_5km_raw) if math.isfinite(act_5km_raw) else None
            act_25km_raw = tw._radar_box_max_dbz(rt, "25km")
            actual_25km = float(act_25km_raw) if math.isfinite(act_25km_raw) else None

            # Score primary skill strictly against persistence_as_issued & advection_as_issued
            # (never substitute fresher mrms[t0] arriving after forecast issue time).
            persist = issued_p["site_refl_max_t0"]
            if persist is None and issued_p["available"] and r_issued is not None:
                persist = max(0.0, float(r_issued["site_refl_max"]))
            persist_5km = issued_p["site_5km_refl_max_t0"]
            if persist_5km is None and issued_p["available"] and r_issued is not None:
                p5_raw = tw._radar_box_max_dbz(r_issued, "5km")
                persist_5km = float(p5_raw) if math.isfinite(p5_raw) else None
            persist_25km = issued_p["site_25km_refl_max_t0"]
            if persist_25km is None and issued_p["available"] and r_issued is not None:
                p25_raw = tw._radar_box_max_dbz(r_issued, "25km")
                persist_25km = float(p25_raw) if math.isfinite(p25_raw) else None

            adv_refl = issued_adv["site"].get(f"site_refl_max_{h}") if issued_adv["available"] else None
            adv_5km = issued_adv["site"].get(f"site_5km_refl_max_{h}") if issued_adv["available"] else None
            adv_25km = issued_adv["site"].get(f"site_25km_refl_max_{h}") if issued_adv["available"] else None
            adv_prate = issued_adv["site"].get(f"site_prate_max_{h}") if issued_adv["available"] else None
            true_t0_refl = (
                max(0.0, float(r_true_t0["site_refl_max"]))
                if (r_true_t0 is not None and tw.is_site_radar_valid(r_true_t0))
                else None
            )
            issue_delay_min = (
                round((created_dt - t0).total_seconds() / 60.0, 2)
                if created_dt is not None
                else fc.get("issue_delay_min")
            )
            eff_lead_min = (
                round((target - created_dt).total_seconds() / 60.0, 2)
                if created_dt is not None
                else ((fc.get("effective_lead_min") or {}).get(str(h)) if isinstance(fc.get("effective_lead_min"), dict) else None)
            )

            srec = {
                "scored_utc": iso(now),
                "created_utc": fc.get("created_utc"),
                "t0_utc": fc["t0_utc"],
                "horizon_min": h,
                "target_utc": iso(target),
                "issue_delay_min": issue_delay_min,
                "effective_lead_min": eff_lead_min,
                "model_version": (fc.get("model") or {}).get("model_version"),
                "forecast_reason": fc.get("reason"),
                "actual_site_refl_max": actual,
                "actual_site_5km_refl_max": actual_5km,
                "actual_site_25km_refl_max": actual_25km,
                "persistence_site_refl_max_t0": persist,
                "persistence_site_5km_refl_max_t0": persist_5km,
                "persistence_site_25km_refl_max_t0": persist_25km,
                "persistence_available_at_issue": issued_p["available"],
                "persistence_slot_utc": iso(issued_p["slot"]),
                "mrms_persistence_lag_min": issued_p["lag_min"],
                "advection_site_refl_max": adv_refl,
                "advection_site_5km_refl_max": adv_5km,
                "advection_site_25km_refl_max": adv_25km,
                "advection_available_at_issue": issued_adv["available"],
                "advection_motion": issued_adv["motion"],
                "diagnostic_true_t0_site_refl_max": true_t0_refl,
            }
            s1 = fc.get("stage1") or {}
            s1_ms = fc.get("stage1_multiscale") or {}
            srec["stage1_refl"] = err_block(s1.get(f"y_refl_{h}"), actual, persist, advect=adv_refl)
            if s1_ms:
                srec["stage1_refl_5km"] = err_block(s1_ms.get(f"y_refl_5km_{h}"), actual_5km, persist_5km, advect=adv_5km)
                srec["stage1_refl_25km"] = err_block(s1_ms.get(f"y_refl_25km_{h}"), actual_25km, persist_25km, advect=adv_25km)
            if s1p:
                prob_blk = {}
                for thr_i in (20, 35):
                    pk = f"prob_refl{thr_i}_{h}"
                    pv = s1p.get(pk)
                    if pv is not None and math.isfinite(float(pv)):
                        entry = _prob_brier_entry(float(pv), actual, persist, adv_refl, float(thr_i))
                        if entry is not None:
                            prob_blk[pk] = entry
                    pk25 = f"prob_refl{thr_i}_25km_{h}"
                    pv25 = s1p.get(pk25)
                    if pv25 is not None and math.isfinite(float(pv25)):
                        entry25 = _prob_brier_entry(float(pv25), actual_25km, persist_25km, adv_25km, float(thr_i))
                        if entry25 is not None:
                            prob_blk[pk25] = entry25
                if has_p60_pred:
                    srec["precip_window_60_valid_slots"] = len(win_5km_vals)
                    if len(win_5km_vals) >= MIN_PRECIP_WINDOW_60_SLOTS:
                        act_max60_5km = max(win_5km_vals)
                        adv_5km_cands = [
                            float(v)
                            for v in (
                                issued_adv["site"].get("site_5km_refl_max_30"),
                                issued_adv["site"].get("site_5km_refl_max_60"),
                            )
                            if issued_adv["available"] and v is not None and math.isfinite(float(v))
                        ]
                        adv_max60_5km = max(adv_5km_cands) if adv_5km_cands else None
                        entry_p60 = _prob_brier_entry(pv_p60, act_max60_5km, persist_5km, adv_max60_5km, 20.0)
                        if entry_p60 is not None:
                            prob_blk["prob_precip_site_60"] = entry_p60
                    else:
                        srec["precip_window_60_skipped"] = "insufficient_window_slots"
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

            # Stage 2 maps (both horizons are produced; +30 also includes prate_p30, and both include prob_refl{20,35}_p{h})
            s2 = fc.get("stage2") or {}
            grid_file = s2.get("pred_grid")
            ch = f"refl_p{h}"
            adv_ch = f"adv_refl_p{h}"
            if grid_file and Path(grid_file).exists():
                try:
                    tw._check_safe_npz_file(Path(grid_file))
                    s2_prob_grids: dict[int, np.ndarray] = {}
                    p_prate_g: np.ndarray | None = None
                    adv_prate_g: np.ndarray | None = None
                    with np.load(grid_file, allow_pickle=False) as z:
                        pg = np.clip(z[ch].astype(np.float32), 0.0, tw.REFL_MAX_CLIP) if ch in z.files else None
                        padv = np.clip(z[adv_ch].astype(np.float32), 0.0, tw.REFL_MAX_CLIP) if adv_ch in z.files else None
                        if h == 30:
                            if "prate_p30" in z.files:
                                p_prate_g = np.clip(z["prate_p30"].astype(np.float32), 0.0, None)
                            if "adv_prate_p30" in z.files:
                                adv_prate_g = np.clip(z["adv_prate_p30"].astype(np.float32), 0.0, None)
                        for thr_i in (20, 35):
                            p_key = f"prob_refl{thr_i}_p{h}"
                            if p_key in z.files:
                                s2_prob_grids[thr_i] = np.clip(z[p_key].astype(np.float32), 0.0, 1.0)
                    if (padv is None or (h == 30 and adv_prate_g is None)) and issued_adv["available"] and r_issued is not None:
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
                        re_grids = re_adv.get("grids") or {}
                        if padv is None:
                            padv = re_grids.get(ch)
                        if h == 30 and adv_prate_g is None and "prate_p30" in re_grids:
                            adv_prate_g = np.clip(np.asarray(re_grids["prate_p30"], dtype=np.float32), 0.0, None)
                    act_g = refl_for_compare(rt)
                    rs, cs = site_box_resized()
                    ppersist = refl_for_compare(r_issued) if r_issued is not None else None
                    eval_act_g = np.where(np.isfinite(ppersist), act_g, np.nan) if ppersist is not None else act_g
                    if pg is not None:
                        act_box = act_g[rs, cs]
                        if np.isfinite(act_box).any():
                            pmax = float(np.nanmax(pg[rs, cs]))
                            amax = float(np.nanmax(act_box))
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
                            blk["full_grid"] = grid_err(pg, eval_act_g)
                            blk["full_grid_persistence"] = grid_err(ppersist, eval_act_g) if ppersist is not None else None
                            blk["full_grid_advection"] = grid_err(padv, eval_act_g) if padv is not None else None
                            # site-box pixels only
                            blk["site_box_grid"] = grid_err(pg[rs, cs], act_box, include_spatial_skill=False)
                            srec["stage2_refl"] = blk
                    if h == 30 and p_prate_g is not None and "prate" in rt:
                        act_pr_g = np.asarray(rt["prate"], dtype=np.float32)
                        if act_pr_g.shape == p_prate_g.shape:
                            act_pr_box = act_pr_g[rs, cs]
                            pers_pr_g = (
                                np.asarray(r_issued["prate"], dtype=np.float32)
                                if (r_issued is not None and "prate" in r_issued and np.asarray(r_issued["prate"]).shape == act_pr_g.shape)
                                else None
                            )
                            eval_act_pr_g = np.where(np.isfinite(pers_pr_g), act_pr_g, np.nan) if pers_pr_g is not None else act_pr_g
                            if np.isfinite(act_pr_box).any() or np.isfinite(eval_act_pr_g).any():
                                p_pr_site = float(np.nanmax(p_prate_g[rs, cs])) if np.isfinite(p_prate_g[rs, cs]).any() else None
                                a_pr_site = float(np.nanmax(act_pr_box)) if np.isfinite(act_pr_box).any() else None
                                pers_pr_site = (
                                    float(np.nanmax(pers_pr_g[rs, cs]))
                                    if (pers_pr_g is not None and np.isfinite(pers_pr_g[rs, cs]).any())
                                    else srec.get("persistence_site_prate_max_t0")
                                )
                                adv_pr_site = (
                                    float(np.nanmax(adv_prate_g[rs, cs]))
                                    if (adv_prate_g is not None and adv_prate_g.shape == act_pr_g.shape and np.isfinite(adv_prate_g[rs, cs]).any())
                                    else adv_prate
                                )
                                pr_blk = err_block(p_pr_site, a_pr_site, pers_pr_site, advect=adv_pr_site)
                                pr_blk["full_grid"] = grid_err(p_prate_g, eval_act_pr_g, include_spatial_skill=False)
                                pr_blk["full_grid_persistence"] = (
                                    grid_err(pers_pr_g, eval_act_pr_g, include_spatial_skill=False)
                                    if pers_pr_g is not None
                                    else None
                                )
                                pr_blk["full_grid_advection"] = (
                                    grid_err(adv_prate_g, eval_act_pr_g, include_spatial_skill=False)
                                    if (adv_prate_g is not None and adv_prate_g.shape == eval_act_pr_g.shape)
                                    else None
                                )
                                pr_blk["site_box_grid"] = grid_err(p_prate_g[rs, cs], act_pr_box, include_spatial_skill=False)
                                srec["stage2_prate"] = pr_blk
                    if s2_prob_grids:
                        s2_prob_blk: dict[str, dict] = {}
                        for thr_i, pgrid in sorted(s2_prob_grids.items()):
                            p_key = f"prob_refl{thr_i}_p{h}"
                            g_entry = _grid_prob_brier_entry(
                                pgrid,
                                eval_act_g,
                                ppersist,
                                padv,
                                float(thr_i),
                                site_slices=(rs, cs),
                            )
                            if g_entry is not None:
                                s2_prob_blk[p_key] = g_entry
                        if s2_prob_blk:
                            srec["stage2_prob"] = s2_prob_blk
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
def _score_target_dt(r: dict) -> dt.datetime | None:
    """Resolve target valid timestamp (target_utc, else t0_utc + horizon_min, else scored_utc fallback)."""
    td = parse_iso(r.get("target_utc"))
    if td is not None:
        return td
    t0 = parse_iso(r.get("t0_utc"))
    h = r.get("horizon_min")
    if t0 is not None and h is not None:
        try:
            return t0 + dt.timedelta(minutes=int(h))
        except Exception:
            pass
    return parse_iso(r.get("scored_utc"))


def _day_block_key(r: dict) -> str:
    td = _score_target_dt(r)
    return f"{td:%Y-%m-%d}" if td is not None else "unknown"


def _canonical_reason(reason: str | None) -> str:
    if reason in ("realtime", "latest"):
        return "realtime"
    if reason in ("catchup", "backfill_recent"):
        return "catchup"
    return str(reason or "unknown")


def _day_block_bootstrap_error_ci(
    days: list[str],
    err_m: list[float],
    err_ref: list[float],
    *,
    min_n_paired: int = MIN_N_PAIRED_FOR_SKILL,
    min_day_blocks: int = MIN_BOOTSTRAP_DAY_BLOCKS,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Day-block bootstrap 95% CIs for paired MAE/RMSE differences and skill scores (autocorrelation-safe)."""
    uniq_days = sorted({d for d in days if d and d != "unknown"})
    n_p = len(err_m)
    req_n = max(1, int(min_n_paired))
    if len(uniq_days) < min_day_blocks or n_p < req_n:
        return {
            "available": False,
            "n_day_blocks": len(uniq_days),
            "n_paired": n_p,
            "suppressed_reason": f"requires >={min_day_blocks} UTC day blocks and >={req_n} paired samples",
        }
    day_idx = {d: i for i, d in enumerate(uniq_days)}
    d_cnt = np.zeros(len(uniq_days), dtype=np.float64)
    d_abs_m = np.zeros(len(uniq_days), dtype=np.float64)
    d_sq_m = np.zeros(len(uniq_days), dtype=np.float64)
    d_abs_r = np.zeros(len(uniq_days), dtype=np.float64)
    d_sq_r = np.zeros(len(uniq_days), dtype=np.float64)
    for d, em, er in zip(days, err_m, err_ref):
        if d not in day_idx:
            continue
        i = day_idx[d]
        am, ar = abs(float(em)), abs(float(er))
        d_cnt[i] += 1.0
        d_abs_m[i] += am
        d_sq_m[i] += am * am
        d_abs_r[i] += ar
        d_sq_r[i] += ar * ar

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uniq_days), size=(int(n_boot), len(uniq_days)))
    n_b = np.maximum(d_cnt[picks].sum(axis=1), 1.0)
    mae_m = d_abs_m[picks].sum(axis=1) / n_b
    rmse_m = np.sqrt(d_sq_m[picks].sum(axis=1) / n_b)
    mae_r = d_abs_r[picks].sum(axis=1) / n_b
    rmse_r = np.sqrt(d_sq_r[picks].sum(axis=1) / n_b)

    out: dict = {
        "available": True,
        "n_day_blocks": len(uniq_days),
        "n_paired": n_p,
        "n_boot": int(n_boot),
        "mae_diff_ci95": [float(np.percentile(mae_m - mae_r, 2.5)), float(np.percentile(mae_m - mae_r, 97.5))],
        "rmse_diff_ci95": [float(np.percentile(rmse_m - rmse_r, 2.5)), float(np.percentile(rmse_m - rmse_r, 97.5))],
    }
    ok_mae = mae_r > 1e-12
    if int(ok_mae.sum()) >= max(20, int(0.5 * n_boot)):
        sk_mae = 1.0 - mae_m[ok_mae] / mae_r[ok_mae]
        out["mae_skill_ci95"] = [float(np.percentile(sk_mae, 2.5)), float(np.percentile(sk_mae, 97.5))]
    else:
        out["mae_skill_ci95"] = None
    ok_rmse = rmse_r > 1e-12
    if int(ok_rmse.sum()) >= max(20, int(0.5 * n_boot)):
        sk_rmse = 1.0 - rmse_m[ok_rmse] / rmse_r[ok_rmse]
        out["rmse_skill_ci95"] = [float(np.percentile(sk_rmse, 2.5)), float(np.percentile(sk_rmse, 97.5))]
    else:
        out["rmse_skill_ci95"] = None
    return out


def _day_block_bootstrap_brier_ci(
    days: list[str],
    brier_m: list[float],
    brier_ref: list[float],
    *,
    min_n_paired: int = MIN_N_PAIRED_FOR_SKILL,
    min_day_blocks: int = MIN_BOOTSTRAP_DAY_BLOCKS,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Day-block bootstrap 95% CI for paired Brier difference and Brier Skill Score."""
    uniq_days = sorted({d for d in days if d and d != "unknown"})
    n_p = len(brier_m)
    req_n = max(1, int(min_n_paired))
    if len(uniq_days) < min_day_blocks or n_p < req_n:
        return {
            "available": False,
            "n_day_blocks": len(uniq_days),
            "n_paired": n_p,
            "suppressed_reason": f"requires >={min_day_blocks} UTC day blocks and >={req_n} paired samples",
        }
    day_idx = {d: i for i, d in enumerate(uniq_days)}
    d_cnt = np.zeros(len(uniq_days), dtype=np.float64)
    d_bm = np.zeros(len(uniq_days), dtype=np.float64)
    d_br = np.zeros(len(uniq_days), dtype=np.float64)
    for d, bm, br in zip(days, brier_m, brier_ref):
        if d not in day_idx:
            continue
        i = day_idx[d]
        d_cnt[i] += 1.0
        d_bm[i] += float(bm)
        d_br[i] += float(br)

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uniq_days), size=(int(n_boot), len(uniq_days)))
    n_b = np.maximum(d_cnt[picks].sum(axis=1), 1.0)
    bm_b = d_bm[picks].sum(axis=1) / n_b
    br_b = d_br[picks].sum(axis=1) / n_b
    out: dict = {
        "available": True,
        "n_day_blocks": len(uniq_days),
        "n_paired": n_p,
        "n_boot": int(n_boot),
        "brier_diff_ci95": [float(np.percentile(bm_b - br_b, 2.5)), float(np.percentile(bm_b - br_b, 97.5))],
    }
    ok_r = br_b > 1e-12
    if int(ok_r.sum()) >= max(20, int(0.5 * n_boot)):
        bss = 1.0 - bm_b[ok_r] / br_b[ok_r]
        out["brier_skill_ci95"] = [float(np.percentile(bss, 2.5)), float(np.percentile(bss, 97.5))]
    else:
        out["brier_skill_ci95"] = None
    return out


def _agg(
    rows,
    get_pred_err,
    get_pers_err,
    get_adv_err=None,
    *,
    min_n_paired: int = 0,
    include_bootstrap: bool = False,
) -> dict:
    """Aggregate errors with strictly paired skill, min_n_paired suppression, and optional day-block bootstrap CIs."""
    pe_all: list[float] = []
    pp_all: list[float] = []
    pa_all: list[float] = []
    paired_pe: list[float] = []
    paired_pp: list[float] = []
    paired_mp_days: list[str] = []
    paired_ma: list[tuple[float, float]] = []
    paired_ma_days: list[str] = []
    paired_ap: list[tuple[float, float]] = []
    for r in rows:
        ve = get_pred_err(r)
        vp = get_pers_err(r)
        va = get_adv_err(r) if get_adv_err is not None else None
        e_ok = ve is not None and math.isfinite(float(ve))
        p_ok = vp is not None and math.isfinite(float(vp))
        a_ok = va is not None and math.isfinite(float(va))
        dkey = _day_block_key(r) if include_bootstrap and isinstance(r, dict) else "unknown"
        if e_ok:
            pe_all.append(float(ve))
        if p_ok:
            pp_all.append(float(vp))
        if a_ok:
            pa_all.append(float(va))
        if e_ok and p_ok:
            paired_pe.append(float(ve))
            paired_pp.append(float(vp))
            paired_mp_days.append(dkey)
        if e_ok and a_ok:
            paired_ma.append((float(ve), float(va)))
            paired_ma_days.append(dkey)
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
        if len(paired_pe) < int(min_n_paired):
            out["mae_skill_vs_persistence"] = None
            out["rmse_skill_vs_persistence"] = None
            out["skill_suppressed_min_n"] = int(min_n_paired)
        else:
            if out["persistence_mae"] > 0:
                out["mae_skill_vs_persistence"] = 1.0 - out["mae"] / out["persistence_mae"]
            if out["persistence_rmse"] > 0:
                out["rmse_skill_vs_persistence"] = 1.0 - out["rmse"] / out["persistence_rmse"]
        if include_bootstrap:
            out["bootstrap_vs_persistence"] = _day_block_bootstrap_error_ci(
                paired_mp_days,
                paired_pe,
                paired_pp,
                min_n_paired=max(int(min_n_paired), MIN_N_PAIRED_FOR_SKILL),
            )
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
            if len(paired_ma) < int(min_n_paired):
                out["mae_skill_vs_advection"] = None
                out["rmse_skill_vs_advection"] = None
                out["advection_skill_suppressed_min_n"] = int(min_n_paired)
            else:
                if adv_mae > 0:
                    out["mae_skill_vs_advection"] = 1.0 - mod_adv_mae / adv_mae
                if adv_rmse > 0:
                    out["rmse_skill_vs_advection"] = 1.0 - mod_adv_rmse / adv_rmse
            if include_bootstrap:
                out["bootstrap_vs_advection"] = _day_block_bootstrap_error_ci(
                    paired_ma_days,
                    [x[0] for x in paired_ma],
                    [x[1] for x in paired_ma],
                    min_n_paired=max(int(min_n_paired), MIN_N_PAIRED_FOR_SKILL),
                )
        if paired_ap:
            a_on_p = np.asarray([x[0] for x in paired_ap], dtype=float)
            p_on_a = np.asarray([x[1] for x in paired_ap], dtype=float)
            ap_adv_mae = float(np.mean(a_on_p))
            ap_pers_mae = float(np.mean(p_on_a))
            ap_adv_rmse = float(np.sqrt(np.mean(np.square(a_on_p))))
            ap_pers_rmse = float(np.sqrt(np.mean(np.square(p_on_a))))
            if len(paired_ap) < int(min_n_paired):
                out["advection_mae_skill_vs_persistence"] = None
                out["advection_rmse_skill_vs_persistence"] = None
            else:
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


def _agg_prob(
    rows: list[dict],
    prob_key: str,
    *,
    min_n_paired: int = 0,
    include_bootstrap: bool = False,
    container_key: str = "stage1_prob",
) -> dict:
    """Aggregate Brier score with strictly paired persistence, advection, and climatology skill + day-block CIs."""
    model_pairs: list[tuple[dict, str]] = []
    for r in rows:
        x = (r.get(container_key) or {}).get(prob_key) if isinstance(r, dict) else None
        if isinstance(x, dict) and x.get("brier") is not None and math.isfinite(float(x["brier"])):
            model_pairs.append((x, _day_block_key(r) if include_bootstrap else "unknown"))
    paired_pairs = [
        (x, d) for x, d in model_pairs
        if x.get("persist_brier") is not None and math.isfinite(float(x["persist_brier"]))
    ]
    adv_paired_pairs = [
        (x, d) for x, d in model_pairs
        if x.get("advect_brier") is not None and math.isfinite(float(x["advect_brier"]))
    ]
    out: dict = {
        "n": len(paired_pairs),
        "n_paired": len(paired_pairs),
        "model_n": len(model_pairs),
    }
    if not model_pairs:
        return out
    use_pairs = paired_pairs if paired_pairs else model_pairs
    use_recs = [x for x, _d in use_pairs]
    out["brier"] = float(np.mean([float(x["brier"]) for x in use_recs]))
    probs = [float(x["prob"]) for x in use_recs if x.get("prob") is not None and math.isfinite(float(x["prob"]))]
    if probs:
        out["mean_prob"] = float(np.mean(probs))
    obs = [
        float(x["observed_freq"])
        if (x.get("observed_freq") is not None and math.isfinite(float(x["observed_freq"])))
        else (1.0 if x.get("actual_exceeded") else 0.0)
        for x in use_recs
    ]
    p_bar = float(np.mean(obs))
    out["observed_freq"] = p_bar
    clim_brier = float(p_bar * (1.0 - p_bar))
    out["climatology_brier"] = clim_brier
    if len(use_recs) < int(min_n_paired):
        out["brier_skill_vs_climatology"] = None
        out["skill_suppressed_min_n"] = int(min_n_paired)
    elif clim_brier > 0:
        out["brier_skill_vs_climatology"] = 1.0 - out["brier"] / clim_brier

    if paired_pairs:
        p_recs = [x for x, _d in paired_pairs]
        p_days = [d for _x, d in paired_pairs]
        out["persistence_brier"] = float(np.mean([float(x["persist_brier"]) for x in p_recs]))
        if len(p_recs) < int(min_n_paired):
            out["brier_skill_vs_persistence"] = None
            out["skill_suppressed_min_n"] = int(min_n_paired)
        elif out["persistence_brier"] > 0:
            out["brier_skill_vs_persistence"] = 1.0 - out["brier"] / out["persistence_brier"]
        if include_bootstrap:
            out["bootstrap_vs_persistence"] = _day_block_bootstrap_brier_ci(
                p_days,
                [float(x["brier"]) for x in p_recs],
                [float(x["persist_brier"]) for x in p_recs],
                min_n_paired=max(int(min_n_paired), MIN_N_PAIRED_FOR_SKILL),
            )
    if adv_paired_pairs:
        a_recs = [x for x, _d in adv_paired_pairs]
        a_days = [d for _x, d in adv_paired_pairs]
        out["n_paired_advection"] = len(a_recs)
        out["advection_brier"] = float(np.mean([float(x["advect_brier"]) for x in a_recs]))
        m_adv_brier = float(np.mean([float(x["brier"]) for x in a_recs]))
        if len(a_recs) < int(min_n_paired):
            out["brier_skill_vs_advection"] = None
        elif out["advection_brier"] > 0:
            out["brier_skill_vs_advection"] = 1.0 - m_adv_brier / out["advection_brier"]
        if include_bootstrap:
            out["bootstrap_vs_advection"] = _day_block_bootstrap_brier_ci(
                a_days,
                [float(x["brier"]) for x in a_recs],
                [float(x["advect_brier"]) for x in a_recs],
                min_n_paired=max(int(min_n_paired), MIN_N_PAIRED_FOR_SKILL),
            )
    if len(model_pairs) != len(paired_pairs):
        out["unpaired_model_brier"] = float(np.mean([float(x["brier"]) for x, _d in model_pairs]))
    return out


def _agg_site_categorical(
    rows: list[dict],
    blk_key: str = "stage1_refl",
    *,
    thresholds: tuple[int | float, ...] = FSS_THRESHOLDS_DBZ,
    min_n_paired: int = 0,
) -> dict:
    """Aggregate strictly paired site-level CSI/POD/FAR at 20 and 35 dBZ for model, persistence, and advection."""
    paired_mp: list[tuple[float, float, float]] = []
    paired_ma: list[tuple[float, float, float]] = []
    for r in rows:
        blk = r.get(blk_key) or {}
        pr = blk.get("pred")
        ac = blk.get("actual")
        pe = blk.get("t0_actual")
        ad = blk.get("advect_pred")
        pr_ok = pr is not None and math.isfinite(float(pr))
        ac_ok = ac is not None and math.isfinite(float(ac))
        pe_ok = pe is not None and math.isfinite(float(pe))
        ad_ok = ad is not None and math.isfinite(float(ad))
        if pr_ok and ac_ok and pe_ok:
            paired_mp.append((float(pr), float(pe), float(ac)))
        if pr_ok and ac_ok and ad_ok:
            paired_ma.append((float(pr), float(ad), float(ac)))

    res: dict = {"n_paired": len(paired_mp), "n_paired_advection": len(paired_ma)}
    for thr in thresholds:
        tf = float(thr)
        tkey = f"thr_{int(round(tf))}"
        entry: dict = {"threshold_dbz": tf, "n_paired": len(paired_mp), "n_paired_advection": len(paired_ma)}
        if len(paired_mp) < max(1, int(min_n_paired)):
            entry["model"] = None
            entry["persistence"] = None
            if paired_mp:
                entry["suppressed_min_n"] = int(min_n_paired)
        else:
            p_arr = np.asarray([x[0] for x in paired_mp], dtype=float) >= tf
            pers_arr = np.asarray([x[1] for x in paired_mp], dtype=float) >= tf
            a_arr = np.asarray([x[2] for x in paired_mp], dtype=float) >= tf
            entry["model"] = _contingency_from_counts(
                int(np.sum(p_arr & a_arr)), int(np.sum((~p_arr) & a_arr)), int(np.sum(p_arr & (~a_arr)))
            )
            entry["persistence"] = _contingency_from_counts(
                int(np.sum(pers_arr & a_arr)), int(np.sum((~pers_arr) & a_arr)), int(np.sum(pers_arr & (~a_arr)))
            )
        if len(paired_ma) < max(1, int(min_n_paired)):
            entry["advection"] = None
        else:
            adv_arr = np.asarray([x[1] for x in paired_ma], dtype=float) >= tf
            aa_arr = np.asarray([x[2] for x in paired_ma], dtype=float) >= tf
            entry["advection"] = _contingency_from_counts(
                int(np.sum(adv_arr & aa_arr)), int(np.sum((~adv_arr) & aa_arr)), int(np.sum(adv_arr & (~aa_arr)))
            )
        res[tkey] = entry
    return res


def _agg_grid_spatial_skill(
    rows: list[dict],
    *,
    thresholds: tuple[int | float, ...] = FSS_THRESHOLDS_DBZ,
    scales_km: tuple[int | float, ...] = FSS_SCALES_KM,
    min_n_paired: int = 0,
) -> dict:
    """Pool pixel contingency (CSI/POD/FAR) and multi-scale FSS strictly over paired Stage 2 grid forecasts."""
    paired_mp: list[tuple[dict, dict]] = []
    paired_ma: list[tuple[dict, dict]] = []
    for r in rows:
        s2 = r.get("stage2_refl") or {}
        fg = s2.get("full_grid")
        fp = s2.get("full_grid_persistence")
        fa = s2.get("full_grid_advection")
        if isinstance(fg, dict) and isinstance(fp, dict) and (fg.get("n_pixels") or 0) > 0 and (fp.get("n_pixels") or 0) > 0:
            paired_mp.append((fg, fp))
        if isinstance(fg, dict) and isinstance(fa, dict) and (fg.get("n_pixels") or 0) > 0 and (fa.get("n_pixels") or 0) > 0:
            paired_ma.append((fg, fa))

    out: dict = {"n_paired": len(paired_mp), "n_paired_advection": len(paired_ma), "contingency": {}, "fss": {}}
    req_n = max(1, int(min_n_paired))

    def _pool_cont(pairs: list[tuple[dict, dict]], idx: int, tkey: str) -> dict | None:
        if len(pairs) < req_n:
            return None
        h_tot = m_tot = f_tot = 0
        found = False
        for pair in pairs:
            c = (pair[idx].get("contingency") or {}).get(tkey)
            if isinstance(c, dict):
                found = True
                h_tot += int(c.get("hits", 0))
                m_tot += int(c.get("misses", 0))
                f_tot += int(c.get("false_alarms", 0))
        return _contingency_from_counts(h_tot, m_tot, f_tot) if found else None

    def _pool_fss(pairs: list[tuple[dict, dict]], idx: int, tkey: str, skey: str) -> float | None:
        if len(pairs) < req_n:
            return None
        num = den = 0.0
        found = False
        for pair in pairs:
            f_entry = ((pair[idx].get("fss") or {}).get(tkey) or {}).get(skey)
            if isinstance(f_entry, dict) and f_entry.get("mse") is not None and f_entry.get("mse_ref") is not None:
                found = True
                w = float(max(1, int(f_entry.get("n_pixels", 1))))
                num += float(f_entry["mse"]) * w
                den += float(f_entry["mse_ref"]) * w
        return float(1.0 - num / den) if (found and den > 0.0) else None

    for thr in thresholds:
        tkey = f"thr_{int(round(float(thr)))}"
        out["contingency"][tkey] = {
            "threshold_dbz": float(thr),
            "model": _pool_cont(paired_mp, 0, tkey),
            "persistence": _pool_cont(paired_mp, 1, tkey),
            "advection": _pool_cont(paired_ma, 1, tkey),
        }
        if paired_mp and len(paired_mp) < req_n:
            out["contingency"][tkey]["suppressed_min_n"] = int(min_n_paired)

        fss_t: dict = {}
        for skm in scales_km:
            skey = f"scale_{int(round(float(skm)))}km"
            fss_t[skey] = {
                "model": _pool_fss(paired_mp, 0, tkey, skey),
                "persistence": _pool_fss(paired_mp, 1, tkey, skey),
                "advection": _pool_fss(paired_ma, 1, tkey, skey),
            }
        if paired_mp and len(paired_mp) < req_n:
            fss_t["suppressed_min_n"] = int(min_n_paired)
        out["fss"][tkey] = fss_t
    return out


def _agg_effective_lead(rows: list[dict]) -> dict:
    vals: list[float] = []
    rt_vals: list[float] = []
    delays: list[float] = []
    for r in rows:
        el = r.get("effective_lead_min")
        dl = r.get("issue_delay_min")
        if el is None:
            td = _score_target_dt(r)
            cd = parse_iso(r.get("created_utc"))
            if td is not None and cd is not None:
                el = (td - cd).total_seconds() / 60.0
        if el is not None and math.isfinite(float(el)):
            ef = float(el)
            vals.append(ef)
            if _canonical_reason(r.get("forecast_reason")) == "realtime":
                rt_vals.append(ef)
        if dl is not None and math.isfinite(float(dl)):
            delays.append(float(dl))
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=float)
    res: dict = {
        "n": len(vals),
        "mean_min": float(np.mean(arr)),
        "median_min": float(np.median(arr)),
        "min_min": float(np.min(arr)),
        "p10_min": float(np.percentile(arr, 10)),
        "p90_min": float(np.percentile(arr, 90)),
        "realtime_n": len(rt_vals),
        "realtime_mean_min": float(np.mean(rt_vals)) if rt_vals else None,
        "mean_issue_delay_min": float(np.mean(delays)) if delays else None,
    }
    return res


def _is_wet_score(r: dict) -> bool:
    act = r.get("actual_site_refl_max")
    pers = r.get("persistence_site_refl_max_t0")
    return bool(
        (act is not None and math.isfinite(float(act)) and float(act) >= tw.WET_DBZ_THRESHOLD)
        or (pers is not None and math.isfinite(float(pers)) and float(pers) >= tw.WET_DBZ_THRESHOLD)
    )


def rollup(
    status: str,
    latest_forecast: dict | None,
    extra: dict,
    *,
    min_n_paired_for_skill: int = MIN_N_PAIRED_FOR_SKILL,
    now_override: dt.datetime | None = None,
) -> dict:
    scores = read_jsonl_with_archives(
        SCORES,
        dedup_keys=("t0_utc", "horizon_min", "model_version", "forecast_reason"),
    )
    forecasts = read_jsonl_with_archives(FORECASTS, dedup_keys=("t0_utc",))
    anomalies = read_jsonl_with_archives(ANOMALIES, dedup_keys=("key",))
    now = now_override or utcnow()
    cut = now - dt.timedelta(hours=24)
    recent = lambda rows, key: [r for r in rows if (parse_iso(r.get(key)) or dt.datetime.min) >= cut]
    # Window 24 h score verification by target valid time (target_utc), not scoring run time (scored_utc)
    s24 = [r for r in scores if (_score_target_dt(r) or dt.datetime.min) >= cut]
    a24 = recent(anomalies, "timestamp_utc")

    def horizon_metrics(rh: list[dict], h: int, *, include_bootstrap: bool = True) -> dict:
        prob_map = {
            f"prob_refl20_{h}": _agg_prob(
                rh,
                f"prob_refl20_{h}",
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            f"prob_refl35_{h}": _agg_prob(
                rh,
                f"prob_refl35_{h}",
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            f"prob_refl20_25km_{h}": _agg_prob(
                rh,
                f"prob_refl20_25km_{h}",
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            f"prob_refl35_25km_{h}": _agg_prob(
                rh,
                f"prob_refl35_25km_{h}",
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
        }
        if h == 60:
            prob_map["prob_precip_site_60"] = _agg_prob(
                rh,
                "prob_precip_site_60",
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            )
        s2_prob_map = {
            f"prob_refl20_p{h}": _agg_prob(
                rh,
                f"prob_refl20_p{h}",
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
                container_key="stage2_prob",
            ),
            f"prob_refl35_p{h}": _agg_prob(
                rh,
                f"prob_refl35_p{h}",
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
                container_key="stage2_prob",
            ),
        }
        hm_out: dict = {
            "n": len(rh),
            "effective_lead_min": _agg_effective_lead(rh),
            "stage1_site_refl": _agg(
                rh,
                lambda r: (r.get("stage1_refl") or {}).get("abs_err"),
                lambda r: (r.get("stage1_refl") or {}).get("persist_abs_err"),
                lambda r: (r.get("stage1_refl") or {}).get("advect_abs_err"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            "stage1_site_refl_5km": _agg(
                rh,
                lambda r: (r.get("stage1_refl_5km") or {}).get("abs_err"),
                lambda r: (r.get("stage1_refl_5km") or {}).get("persist_abs_err"),
                lambda r: (r.get("stage1_refl_5km") or {}).get("advect_abs_err"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            "stage1_site_refl_25km": _agg(
                rh,
                lambda r: (r.get("stage1_refl_25km") or {}).get("abs_err"),
                lambda r: (r.get("stage1_refl_25km") or {}).get("persist_abs_err"),
                lambda r: (r.get("stage1_refl_25km") or {}).get("advect_abs_err"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            "stage1_site_categorical": _agg_site_categorical(
                rh,
                "stage1_refl",
                min_n_paired=min_n_paired_for_skill,
            ),
            "stage1_site_25km_categorical": _agg_site_categorical(
                rh,
                "stage1_refl_25km",
                min_n_paired=min_n_paired_for_skill,
            ),
            "stage1_site_prate": _agg(
                rh,
                lambda r: (r.get("stage1_prate") or {}).get("abs_err"),
                lambda r: (r.get("stage1_prate") or {}).get("persist_abs_err"),
                lambda r: (r.get("stage1_prate") or {}).get("advect_abs_err"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            "stage1_prob": prob_map,
            "stage2_site_refl": _agg(
                rh,
                lambda r: (r.get("stage2_refl") or {}).get("abs_err"),
                lambda r: (r.get("stage2_refl") or {}).get("persist_abs_err"),
                lambda r: (r.get("stage2_refl") or {}).get("advect_abs_err"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            "stage2_full_grid_refl": _agg(
                rh,
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid") or {}).get("mae"),
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid_persistence") or {}).get("mae"),
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid_advection") or {}).get("mae"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            "stage2_full_grid_refl_rmse": _agg(
                rh,
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid") or {}).get("rmse"),
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid_persistence") or {}).get("rmse"),
                lambda r: ((r.get("stage2_refl") or {}).get("full_grid_advection") or {}).get("rmse"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            ),
            "stage2_grid_spatial": _agg_grid_spatial_skill(
                rh,
                min_n_paired=min_n_paired_for_skill,
            ),
            "stage2_prob": s2_prob_map,
        }
        if h == 30:
            hm_out["stage2_site_prate"] = _agg(
                rh,
                lambda r: (r.get("stage2_prate") or {}).get("abs_err"),
                lambda r: (r.get("stage2_prate") or {}).get("persist_abs_err"),
                lambda r: (r.get("stage2_prate") or {}).get("advect_abs_err"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            )
            hm_out["stage2_full_grid_prate"] = _agg(
                rh,
                lambda r: ((r.get("stage2_prate") or {}).get("full_grid") or {}).get("mae"),
                lambda r: ((r.get("stage2_prate") or {}).get("full_grid_persistence") or {}).get("mae"),
                lambda r: ((r.get("stage2_prate") or {}).get("full_grid_advection") or {}).get("mae"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            )
            hm_out["stage2_full_grid_prate_rmse"] = _agg(
                rh,
                lambda r: ((r.get("stage2_prate") or {}).get("full_grid") or {}).get("rmse"),
                lambda r: ((r.get("stage2_prate") or {}).get("full_grid_persistence") or {}).get("rmse"),
                lambda r: ((r.get("stage2_prate") or {}).get("full_grid_advection") or {}).get("rmse"),
                min_n_paired=min_n_paired_for_skill,
                include_bootstrap=include_bootstrap,
            )
        return hm_out

    def block(rows, *, window_basis: str | None = None):
        res: dict = {"scored": len(rows)}
        if window_basis:
            res["window_basis"] = window_basis
        for h in HORIZONS:
            rh = [r for r in rows if r.get("horizon_min") == h]
            rh_wet = [r for r in rh if _is_wet_score(r)]
            hm = horizon_metrics(rh, h, include_bootstrap=True)
            hm["wet_only"] = horizon_metrics(rh_wet, h, include_bootstrap=True)
            hm["by_persistence_lag"] = {
                "lag_0m": horizon_metrics([r for r in rh if r.get("mrms_persistence_lag_min") == 0], h, include_bootstrap=False),
                "lag_10m": horizon_metrics([r for r in rh if r.get("mrms_persistence_lag_min") == 10], h, include_bootstrap=False),
                "no_radar": horizon_metrics([r for r in rh if r.get("mrms_persistence_lag_min") is None], h, include_bootstrap=False),
            }
            hm["by_forecast_reason"] = {
                "realtime": horizon_metrics([r for r in rh if _canonical_reason(r.get("forecast_reason")) == "realtime"], h, include_bootstrap=False),
                "catchup": horizon_metrics([r for r in rh if _canonical_reason(r.get("forecast_reason")) == "catchup"], h, include_bootstrap=False),
            }
            res[f"h{h}"] = hm
        return res

    # Group scores per model_version (most recently seen versions first) so checkpoint upgrades never blur together
    mv_last_ts: dict[str, dt.datetime] = {}
    mv_rows: dict[str, list[dict]] = {}
    for r in scores:
        mv = str(r.get("model_version") or "unknown")
        mv_rows.setdefault(mv, []).append(r)
        ts = _score_target_dt(r) or dt.datetime.min
        if mv not in mv_last_ts or ts > mv_last_ts[mv]:
            mv_last_ts[mv] = ts
    ordered_mvs = sorted(mv_rows, key=lambda k: (mv_last_ts.get(k, dt.datetime.min), k), reverse=True)
    scores_by_mv = {
        mv: block(mv_rows[mv])
        for mv in ordered_mvs[:MAX_MODEL_VERSIONS_IN_ROLLUP]
    }
    active_mv = ((extra.get("model") or {}).get("model_version")) if isinstance(extra.get("model"), dict) else None
    active_mv_scores = block(mv_rows.get(active_mv, [])) if active_mv else None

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
                "issue_delay_min",
                "effective_lead_min",
                "stage1",
                "stage1_multiscale",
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
        lf["stage2"] = {
            "experimental": bool(s2.get("experimental", True)),
            "track": s2.get("track"),
            "target_mode": s2.get("target_mode"),
            "fallback_reason": s2.get("fallback_reason"),
            "exceedance_probs": s2.get("exceedance_probs"),
            **{k: s2.get(k) for k in ("refl_p30", "refl_p60", "prate_p30", "forward_s")},
        }
    kinds = {}
    for a in anomalies:
        kinds[a.get("kind")] = kinds.get(a.get("kind"), 0) + 1
    model_meta = extra.get("model") if isinstance(extra.get("model"), dict) else {}
    s2_exp_top = bool(model_meta.get("stage2_experimental", True))
    out = {
        "last_run_local": dt.datetime.now().isoformat(timespec="seconds"),
        "last_run_utc": iso(now),
        "status": status,
        "stage2_experimental": s2_exp_top,
        "primary_metric_spec": tw.PRIMARY_SUCCESS_METRIC,
        "min_n_paired_for_skill": int(min_n_paired_for_skill),
        **extra,
        "forecasts_total": len(forecasts),
        "forecasts_last_24h": len(recent(forecasts, "created_utc")),
        "pending_unscored_horizon_records": pending,
        "latest_forecast": lf,
        "scores_last_24h": block(s24, window_basis="target_utc"),
        "scores_all_time": block(scores),
        "active_model_version": active_mv,
        "active_model_scores": active_mv_scores,
        "scores_by_model_version": scores_by_mv,
        "anomalies_last_24h": len(a24),
        "anomalies_all_time": len(anomalies),
        "anomaly_counts_by_kind": kinds,
        "recent_anomalies": [{k: a.get(k) for k in ("timestamp_utc", "t0_utc", "horizon_min", "severity", "kind", "details")} for a in anomalies[-5:]][::-1],
        "notes": "scores_last_24h windows by target_utc; skill ratios and CSI/FSS are suppressed below min_n_paired_for_skill "
                 "and accompanied by UTC day-block bootstrap 95% CIs once >= 3 day blocks accumulate. "
                 "stage2_full_grid_refl reports MAE ('_rmse' reports RMSE) and stage2_grid_spatial reports pooled CSI/POD/FAR "
                 "and multi-scale FSS (4, 20, 50 km) over paired finite coverage.",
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
    ap.add_argument("--catchup-minutes", type=int, default=None,
                    help="optional cold-start catch-up window in minutes when no prior forecast watermark exists")
    ap.add_argument("--max-catchup-slots", type=int, default=MAX_CATCHUP_SLOTS_PER_RUN,
                    help=f"maximum missed 10-minute slots to catch up per run (default: {MAX_CATCHUP_SLOTS_PER_RUN})")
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
    s2_tracks_str = "+".join(models.meta.get("stage2_tracks_loaded") or []) or "MISSING"
    log(f"models: {models.meta.get('model_version')} ({models.meta.get('checkpoint_source')}) "
        f"stage1={sorted(models.s1)} probs={models.meta.get('stage1_prob_models')} stage2={s2_tracks_str}")

    surf = tw.load_surface(surf_files)
    local = tw.load_local(local_files)

    existing = {f.get("t0_utc") for f in iter_jsonl_with_archives(FORECASTS) if f.get("t0_utc")}
    targets: list[tuple[dt.datetime, str]] = []
    if latest_goes is not None:
        targets = select_forecast_targets(
            goes,
            existing,
            now,
            max_catchup_slots=max(0, int(args.max_catchup_slots)),
            cold_start_catchup_min=args.catchup_minutes,
        )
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
        scheduled_slots = {t for t, _ in targets}
        for s in pick:
            if s not in scheduled_slots:
                targets.append((s, "backfill_recent"))
                scheduled_slots.add(s)
        log(f"backfill candidates {len(cands)}; picked {[iso(s) for s in pick]}")

    made = []
    forecast_exceptions = 0
    for t0, reason in targets:
        if iso(t0) in existing:
            log(f"t0 {iso(t0)} ({reason}) already forecast; skipping.")
            continue
        try:
            rec = forecast_slot(t0, goes, mrms, surf, local, models, reason, issued_now=utcnow())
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
            log(f"forecast t0={iso(t0)} ({reason}, delay={rec.get('issue_delay_min')}m): "
                f"S1 refl +30={fmt(s1.get('y_refl_30'))} +60={fmt(s1.get('y_refl_60'))} dBZ, "
                f"prate +30={fmt(s1.get('y_prate_30'))} +60={fmt(s1.get('y_prate_60'))}{p_info} | "
                f"S2[{s2.get('track', 'offline')}] site max +30={fmt((s2.get('refl_p30') or {}).get('site_max'))} +60={fmt((s2.get('refl_p60') or {}).get('site_max'))} dBZ | "
                f"persistence t0 site={fmt((rec.get('persistence_as_issued') or {}).get('site_refl_max_t0'))}")

    new_scores = score_pending(mrms)
    pruned = prune_preds()
    elapsed = round(time.time() - t_start, 2)
    latest_fc = next((m for m in made if m.get("reason") in ("realtime", "latest")), made[0] if made else None)
    reason_counts: dict[str, int] = {}
    for m in made:
        rk = _canonical_reason(m.get("reason"))
        reason_counts[rk] = reason_counts.get(rk, 0) + 1

    failed_reasons: list[str] = []
    degraded_reasons: list[str] = []
    if not models.s1 and models.s2 is None and models.s2_online is None:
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

    log_rot = rotate_inference_logs(now=now)
    r = rollup(run_status, latest_fc, {
        "status_reasons": status_reasons,
        "elapsed_s": elapsed,
        "device": "cpu",
        "latest_goes_slot_utc": iso(latest_goes),
        "latest_mrms_slot_utc": iso(latest_mrms),
        "forecasts_added_this_run": [m["t0_utc"] for m in made],
        "forecasts_by_reason_this_run": reason_counts,
        "scores_added_this_run": len(new_scores),
        "anomalies_added_this_run": len(_RUN_ANOMALIES),
        "model": models.meta,
        "pred_grids_pruned": pruned,
        "log_rotation": log_rot,
    })
    _record_inference_heartbeat_and_maybe_alert(
        run_status,
        status_reasons,
        {
            "latest_goes_slot_utc": iso(latest_goes),
            "latest_mrms_slot_utc": iso(latest_mrms),
            "forecasts_added": len(made),
            "forecasts_by_reason": reason_counts,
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

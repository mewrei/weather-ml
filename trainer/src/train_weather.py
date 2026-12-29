#!/usr/bin/env python
r"""Daily weather-ML trainer entrypoint & backwards-compatible re-export hub (`Wave 3` `R12`).

Implementation is modularized across:
  - `wm_data`: constants, atomic I/O, data discovery, GOES (`schema_version=2` + `DQF`) & radar caches, stratified splits
  - `wm_features`: shared train/serve ASOS, local MQTT, GOES ABI, and upstream/motion radar features
  - `wm_stage1`: Stage 1 LightGBM residual/direct regressors, calibrated exceedance classifiers, and regime/radar-source evaluation
  - `wm_stage2`: Stage 2 Two-Track 2D U-Net (offline satellite + online radar residual) & multi-scale FSS loss
  - `wm_promote`: primary scorecard, paired group bootstrap gating, decoupled atomic promotion, and retrain trigger

`infer_live.py` and existing tests import shared feature/model/checkpoint symbols from `train_weather`,
so all public and internal symbols remain re-exported here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import wm_config as cfg  # noqa: E402, F401
import advection as adv  # noqa: E402, F401
import goes_align  # noqa: E402, F401

from wm_data import (  # noqa: F401
    ACTIVE_SUMMARY,
    BANDS,
    BENCHMARK_FILE,
    BENCHMARK_GROWTH_MAX_GROUPS,
    BENCHMARK_GROWTH_MAX_PER_RUN,
    BENCHMARK_GROWTH_MIN_REMAINING,
    BOX_KM,
    CACHE,
    CKPT,
    CONFIRMATION_FILE,
    CURRENT_PTR,
    DQF_MISSING_SENTINEL,
    FRAME_CACHE,
    GOES_CACHE_PREFIX,
    GOES_MAX_VALID_DQF,
    GOES_RE,
    Group,
    HIST_OFFSETS,
    LAT0,
    LEADS,
    LOGS,
    LON0,
    LazyGoesFrameStore,
    LazyRadarFrameStore,
    MIN_PRECIP_WINDOW_60_SLOTS,
    MIN_SITE_REFL_VALID,
    MULTISCALE_BOX_KM,
    NEXRAD_CACHE,
    NLAT,
    NLON,
    OUT_CH,
    OUT_H,
    OUT_W,
    PRATE_SCALE,
    PRIMARY_SUCCESS_METRIC,
    RADAR_CACHE_PREFIX,
    RADAR_FWD_OFFSETS,
    RADAR_HIST_OFFSETS,
    RADAR_RE,
    REFL_MAX_CLIP,
    REFL_SCALE,
    RETRAIN_SKIP_EXIT_CODE,
    ROOT,
    SITE_LAT,
    SITE_LON,
    SLOT,
    STAGE1_MULTISCALE_TARGETS,
    STAGE1_PROB_SPECS,
    STAGE1_TARGETS,
    STAGE2_ALL_OUT_CH,
    STAGE2_EXCEED_CH,
    STAGE2_OFFLINE_CIN,
    STAGE2_ONLINE_CIN,
    STAGE2_ONLINE_EXTRA_CH,
    STEP,
    TRAIN_RADAR_LAG10_PROB,
    UINT16_FILL_DEFAULT,
    WET_DBZ_THRESHOLD,
    _CACHE_TAG_BAD,
    _GOES_CFG_HASH,
    _RADAR_CFG_HASH,
    _SITE_IDX_CACHE,
    _SIZE_SUFFIX_RE,
    _active_frame_cache,
    _active_group_storm_stats,
    _best_effort_atomic_copy,
    _build_goes_cache,
    _check_safe_npz_file,
    _collect_train_val_groups,
    _group_storm_stats,
    _is_completely_quiet_sample,
    _os_replace_with_retry,
    _pick_quantile_groups,
    _pool_1d_reduce,
    _radar_box_max_dbz,
    _resize,
    _resolve_ckpt_rel,
    _safe_cache_component,
    _source_stat,
    _unlink_superseded_cache_siblings,
    active_training_groups,
    atomic_copy,
    atomic_lgb_save,
    atomic_torch_save,
    atomic_write_json,
    atomic_write_text,
    benchmark_bootstrap_warning,
    build_samples,
    cache_path_tag,
    cached_goes,
    cached_radar,
    clean_benchmark_groups,
    compute_goes_norm_stats,
    data_root,
    discover,
    downsample_quiet_train_samples,
    ensure_goes_cached,
    ensure_radar_cached,
    extra_site_box_slices,
    goes_cache_key_for,
    goes_slot,
    incumbent_checkpoints_present,
    is_site_radar_valid,
    live_data_root,
    live_day_surface_files,
    log,
    normalize_goes_stack,
    pool_radar_to_grid,
    prune_benchmark_in_sample,
    prune_stale_frame_cache,
    radar_cache_key_for,
    radar_km_per_pixel,
    radar_slot,
    resample_goes_to_target_grid,
    resized_box_slices_km,
    resized_site_box_slices,
    resolve_active_checkpoints,
    resolve_confirmation_groups,
    safe_torch_load,
    select_benchmark_growth,
    select_fresh_benchmark,
    set_seed,
    site_box_indices,
    site_box_indices_km,
    slot_floor,
    split_samples,
    touch_train_lock,
    unpack_goes_npz,
    verify_radar_grid_axes,
)
from wm_features import (  # noqa: F401
    GOES_BOX_NAMES,
    LEGACY_COMPAT_STAGE1_COLUMNS,
    LOCAL_TREND_RAW,
    LOCAL_VAR_MAP,
    MIN_REGION_REFL_VALID,
    RADAR_RING_SPECS,
    RADAR_UPSTREAM_BOX_NAMES,
    STAGE1_DIRECT_FEATURE_COLUMNS,
    STAGE1_FEATURE_COLUMNS,
    SURF_TREND_VARS,
    SURF_VARS,
    _RADAR_GEOM_CACHE,
    _build_canonical_stage1_columns,
    _extract_radar_spatial_stats,
    _radar_geometry_masks,
    _region_refl_stats,
    build_feature_row,
    build_stage1_anchor_helpers,
    compute_legacy_doy_features,
    featurize_samples,
    goes_features,
    goes_pixel_boxes,
    load_local,
    load_surface,
    prepare_df_for_stage1_bundle,
    select_persistence_radar,
    stage1_schema_hash,
    supply_legacy_stage1_row,
    surface_features,
)
from wm_stage1 import (  # noqa: F401
    _advect_series_for_target,
    _fit_oof_platt_calibrator,
    _persist_series_for_target,
    _predict_stage1_reg_map,
    _stage1_anchor_series,
    apply_platt_calibration,
    best_prob_threshold,
    check_stage1_schema,
    csi,
    evaluate_by_radar_source,
    evaluate_by_regime,
    evaluate_stage1_split,
    full_refl_eval,
    load_group_regimes,
    load_stage1_bundle,
    predict_stage1_df,
    predict_stage1_multiscale_df,
    prob_metrics,
    reg_metrics,
    train_stage1_models,
    wet_mask,
)
from wm_stage2 import (  # noqa: F401
    Stage2Dataset,
    Stage2OnlineDataset,
    _ensure_cpu_torch_threads,
    _integral_box_sum_2d,
    _sample_persistence_refl_grid,
    _stage2_fss_scales_px,
    build_stage2_online_tensors,
    build_unet,
    evaluate_stage2_model,
    filter_online_stage2_samples,
    load_stage2_checkpoint_model,
    stage2_advection_baselines,
    stage2_multitask_loss,
    stage2_persistence_baselines,
    train_two_track_stage2,
)
from wm_promote import (  # noqa: F401
    PROMOTION_BOOTSTRAP_MIN_GROUPS,
    PROMOTION_BOOTSTRAP_SAMPLES,
    PROMOTION_BOOTSTRAP_SEED,
    STAGE1_COMPOSITE_REFL_SPECS,
    STAGE1_PRIMARY_BSS_TOLERANCE,
    STAGE2_BOOTSTRAP_MAX_RMSE,
    STAGE2_BOOTSTRAP_PERSIST_FACTOR,
    STAGE2_BOOTSTRAP_PERSIST_MARGIN,
    _available_s1_refl_targets,
    _ckpt_rel_str,
    _composite_s1_advection_rmse,
    _composite_s1_persistence_rmse,
    _composite_s1_rmse,
    _composite_s1_wet_rmse,
    _extract_s1_storm_csi,
    _extract_s2_wet_and_csi,
    _finite,
    _stage1_paired_group_bootstrap,
    _stage2_paired_group_bootstrap,
    _stage2_rmse_for_groups,
    build_merged_active_summary,
    build_primary_scorecard,
    check_retrain_needed,
    decide_promotion,
    incumbent_in_sample_eval_groups,
    paired_group_bootstrap_rmse_ci,
    promote_staged_run,
    prune_run_dirs,
    stage1_baseline_and_primary_reasons,
    stage1_primary_stall_note,
    stage2_initial_baseline_reasons,
    stage2_online_baseline_reasons,
)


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
    ap.add_argument("--radar-ram-frames", type=int, default=None,
                    help=f"override bounded radar RAM LRU frame cap (default: {cfg.RADAR_RAM_CACHE_FRAMES}; 0 = pure SSD)")
    ap.add_argument("--quiet-stride", type=int, default=None,
                    help="optional stride >=1 to downsample completely quiet clear-air training samples (val/benchmark untouched)")
    ap.add_argument("--check-retrain-needed", action="store_true",
                    help=f"fast pre-LM-Studio-unload trigger check (exits 0 if retrain needed, {RETRAIN_SKIP_EXIT_CODE} if not)")
    ap.add_argument("--eval-confirmation", action="store_true",
                    help="also score the rarely-used quarterly confirmation holdout set (never used for promotion gating)")
    args = ap.parse_args()

    root = data_root()
    if args.check_retrain_needed:
        info = check_retrain_needed(root, CKPT)
        log(f"retrain_check: {json.dumps(info, sort_keys=True)}")
        if info["needed"]:
            return 0
        try:
            import notify as wm_notify
            wm_notify.record_heartbeat(
                "training",
                status="ok",
                exit_code=0,
                details={"skipped_not_needed": True, **info},
            )
        except Exception:
            pass
        return RETRAIN_SKIP_EXIT_CODE

    smoke = args.smoke_test
    set_seed(args.seed)
    t_start = time.time()
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if smoke else "")
    run_dir = CKPT / "runs" / run_id
    s1_dir = run_dir / "stage1_lgbm"
    s2_dir = run_dir / "stage2_unet"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    active_before = resolve_active_checkpoints(CKPT)
    log(
        f"data root: {root}  run_id={run_id}  smoke={smoke}  seed={args.seed}  "
        f"incumbent={active_before.get('run_id') or active_before.get('source')} "
        f"(s1={active_before.get('stage1_run_id')}, s2={active_before.get('stage2_run_id')})"
    )

    groups = discover(root)
    samples, counts = build_samples(groups, smoke)
    if not samples:
        raise SystemExit("no paired GOES/radar samples found")
    if smoke:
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

    radar_paths = sorted({(p, s["radar_src"]) for s in samples for p in s["radar"].values() if p is not None})
    t0 = time.time()
    radar_arr = LazyRadarFrameStore(radar_paths, max_ram_frames=args.radar_ram_frames)
    radar_arr.warm_ssd(workers=8)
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
    used_split_groups = {s["group"] for s in (*train_s, *val_s, *bench_s)}
    confirm_s = [s for s in samples if s["group"] not in used_split_groups]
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
    log(split_note + f" | train={len(train_s)} val={len(val_s)} benchmark={len(bench_s)} confirmation={len(confirm_s)}")

    active_samples = [*train_s, *val_s, *bench_s, *(confirm_s if args.eval_confirmation else [])]
    active_radar_keys = sorted({(p, s["radar_src"]) for s in active_samples for p in s["radar"].values() if p is not None})
    if len(active_radar_keys) < len(radar_arr):
        radar_arr = LazyRadarFrameStore(
            active_radar_keys,
            max_ram_frames=args.radar_ram_frames,
            cache_map={k: radar_arr._cache_map[k] for k in active_radar_keys if k in radar_arr._cache_map},
        )
    goes_paths = sorted({p for s in active_samples for p in s["goes"].values()})
    goes_arr = LazyGoesFrameStore(goes_paths, max_ram_frames=args.goes_ram_frames)
    goes_arr.warm_ssd(workers=8)
    log(
        f"prepared {len(goes_arr)} GOES (SSD-backed LRU cap={goes_arr.max_ram_frames}) "
        f"+ {len(radar_arr)} radar frames (SSD-backed LRU cap={radar_arr.max_ram_frames}) in {time.time() - t0:.1f}s"
    )
    touch_train_lock()

    active_group_names = {s["group"] for s in active_samples}
    active_live_day_tuples: set[tuple[str, str, str]] = set()
    for s in active_samples:
        if str(s.get("group", "")).startswith("live_") and isinstance(s.get("t"), dt.datetime):
            d0 = s["t"].date()
            for delta_d in (-1, 0, 1):
                dd = d0 + dt.timedelta(days=delta_d)
                active_live_day_tuples.add((f"{dd:%Y}", f"{dd:%m}", f"{dd:%d}"))

    def _scope_live_files(files: list[Path]) -> list[Path]:
        if not active_live_day_tuples or not files:
            return files
        scoped = [
            f for f in files
            if len(f.parts) >= 4 and (f.parts[-4], f.parts[-3], f.parts[-2]) in active_live_day_tuples
        ]
        return scoped if scoped else files

    surf_cache: dict[str, tuple] = {}
    shared_live_data: tuple | None = None
    for g in groups:
        if g.name not in active_group_names:
            continue
        if g.kind == "live":
            if shared_live_data is None:
                shared_live_data = (
                    load_surface(_scope_live_files(g.surface_files)),
                    load_local(_scope_live_files(g.local_files)),
                )
            surf_cache[g.name] = shared_live_data
        else:
            surf_cache[g.name] = (load_surface(g.surface_files), load_local(g.local_files))

    def radar_of(s, lead):
        p = s["radar"].get(lead)
        if p is None:
            return None
        r = radar_arr.get((p, s["radar_src"]))
        return r if is_site_radar_valid(r) else None

    # Stage 1: LightGBM
    stage1, cand_s1_bundle, _df_tr, df_va, df_bm, va_s1_eval, bm_s1_eval = train_stage1_models(
        train_s=train_s,
        val_s=val_s,
        bench_s=bench_s,
        goes_arr=goes_arr,
        radar_arr=radar_arr,
        surf_cache=surf_cache,
        s1_dir=s1_dir,
        root=root,
        run_id=run_id,
        seed=args.seed,
        smoke=smoke,
    )

    # Stage 2: Two-Track U-Net
    s2_res = train_two_track_stage2(
        train_s=train_s,
        val_s=val_s,
        bench_s=bench_s,
        confirm_s=confirm_s,
        eval_confirmation=bool(args.eval_confirmation),
        goes_arr=goes_arr,
        radar_arr=radar_arr,
        radar_of=radar_of,
        s2_dir=s2_dir,
        run_dir=run_dir,
        s1_dir=s1_dir,
        run_id=run_id,
        seed=args.seed,
        smoke=smoke,
        epochs_arg=args.epochs,
        workers=args.workers,
    )
    stage2 = s2_res["stage2"]
    device = s2_res["device"]
    val_metrics = s2_res["val_metrics"]
    bench_metrics = s2_res["bench_metrics"]
    val_online_metrics = s2_res["val_online_metrics"]
    bench_online_metrics = s2_res["bench_online_metrics"]
    val_online_s = s2_res["val_online_s"]
    bench_online_s = s2_res["bench_online_s"]
    online_track_trained = s2_res["online_track_trained"]
    best_path = s2_res["best_path"]
    best_online_path = s2_res["best_online_path"]

    confirmation_eval = None
    if args.eval_confirmation and confirm_s and s2_res["conf_s2_pack"] is not None:
        df_conf = featurize_samples(confirm_s, goes_arr, radar_arr, surf_cache)
        conf_s1 = evaluate_stage1_split(cand_s1_bundle, df_conf)
        cp = s2_res["conf_s2_pack"]
        confirmation_eval = {
            "groups": sorted({s["group"] for s in confirm_s}),
            "samples": len(confirm_s),
            "stage1": conf_s1,
            "stage2": cp["stage2"],
            "stage2_online": cp["stage2_online"],
            "stage2_persistence": cp["stage2_persistence"],
            "stage2_advection": cp["stage2_advection"],
            "stage2_online_persistence": cp.get("stage2_online_persistence"),
            "stage2_online_advection": cp.get("stage2_online_advection"),
            "primary_scorecard": build_primary_scorecard(
                conf_s1,
                s2_metrics=cp["stage2"],
                s2_online_metrics=cp["stage2_online"],
                s2_persist=cp["stage2_persistence"],
                s2_advect=cp["stage2_advection"],
                s2_online_persist=cp.get("stage2_online_persistence"),
                s2_online_advect=cp.get("stage2_online_advection"),
            ),
        }

    # Promotion gate
    split_info = {
        "kind": split_kind,
        "note": split_note,
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "benchmark_samples": len(bench_s),
        "confirmation_samples": len(confirm_s),
        "train_groups": sorted({s["group"] for s in train_s}),
        "val_groups": sorted({s["group"] for s in val_s}),
        "benchmark_groups": sorted({s["group"] for s in bench_s}),
        "confirmation_groups": sorted({s["group"] for s in confirm_s}),
        "quiet_downsampling": quiet_ds_info,
    }
    boot_warn = benchmark_bootstrap_warning(
        split_info["benchmark_groups"] or split_info["val_groups"],
        active_training_groups(CKPT),
        min_groups=PROMOTION_BOOTSTRAP_MIN_GROUPS,
    )
    if boot_warn:
        split_info["benchmark_bootstrap_warning"] = boot_warn
        log(f"WARNING: {boot_warn}")
    eval_split_name = "benchmark" if bench_s else "val"
    eval_samples = bench_s if bench_s else val_s
    eval_df = df_bm if len(bench_s) else df_va
    eval_cand_s2 = bench_metrics if bench_s else val_metrics
    eval_online_s = (bench_online_s if bench_s else val_online_s) if online_track_trained else None
    eval_cand_s2_on = (
        (bench_online_metrics if bench_s else val_online_metrics)
        if (online_track_trained and (bench_online_s if bench_s else val_online_s))
        else None
    )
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
        cand_s2_online_metrics=eval_cand_s2_on,
        eval_online_samples=eval_online_s,
    )
    promotion["eval_split"] = eval_split_name

    online_trk_info = stage2.get("online_track") or {}
    primary_scorecard = {
        "eval_split": eval_split_name,
        "benchmark": build_primary_scorecard(
            bm_s1_eval,
            s2_metrics=bench_metrics,
            s2_online_metrics=bench_online_metrics if (online_track_trained and bench_online_s) else None,
            s2_persist=stage2.get("benchmark_persistence"),
            s2_advect=stage2.get("benchmark_advection"),
            s2_online_persist=online_trk_info.get("benchmark_persistence"),
            s2_online_advect=online_trk_info.get("benchmark_advection"),
        ) if bench_s else None,
        "val": build_primary_scorecard(
            va_s1_eval,
            s2_metrics=val_metrics,
            s2_online_metrics=val_online_metrics if (online_track_trained and val_online_s) else None,
            s2_persist=stage2,
            s2_advect=stage2,
            s2_online_persist=online_trk_info.get("val_persistence"),
            s2_online_advect=online_trk_info.get("val_advection"),
        ) if val_s else None,
    }

    goes_store_telemetry = {
        "unique_frames": len(goes_arr),
        "max_ram_frames": goes_arr.max_ram_frames,
        "resident_frames_peak": goes_arr.resident_frames,
        "lru_hits": goes_arr.hits,
        "lru_misses": goes_arr.misses,
    }
    radar_store_telemetry = {
        "unique_frames": len(radar_arr),
        "max_ram_frames": radar_arr.max_ram_frames,
        "resident_frames_peak": radar_arr.resident_frames,
        "lru_hits": radar_arr.hits,
        "lru_misses": radar_arr.misses,
    }
    goes_arr.clear_ram()
    radar_arr.clear_ram()

    cache_cleanup = None
    if not smoke:
        protected_cache_files = (
            goes_arr.active_cache_filenames()
            | radar_arr.active_cache_filenames()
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

    stall_note = stage1_primary_stall_note(stage1, promotion)
    if stall_note:
        promotion["stage1_stall_warning"] = stall_note
        log(f"WARNING: {stall_note}")
    if boot_warn:
        promotion["benchmark_bootstrap_warning"] = boot_warn

    will_promote = bool(promotion.get("promoted"))
    s1_will_promote = bool(promotion.get("stage1_promoted", will_promote))
    s2_will_promote = bool(promotion.get("stage2_promoted", will_promote))
    s2o_will_promote = bool(promotion.get("stage2_online_promoted", False))
    if will_promote:
        expected_active = {
            "run_id": run_id,
            "source": "current.json",
            "stage1_run_id": run_id if s1_will_promote else (active_before.get("stage1_run_id") or active_before.get("run_id")),
            "stage2_run_id": run_id if s2_will_promote else (active_before.get("stage2_run_id") or active_before.get("run_id")),
            "stage2_online_run_id": (
                run_id if s2o_will_promote else active_before.get("stage2_online_run_id")
            ),
            "stage1_dir": str(s1_dir) if s1_will_promote else str(active_before.get("stage1_dir")),
            "stage2_best": str(best_path) if s2_will_promote else str(active_before.get("stage2_best")),
            "stage2_online_best": (
                str(best_online_path)
                if s2o_will_promote
                else (str(active_before["stage2_online_best"]) if active_before.get("stage2_online_best") else None)
            ),
        }
    else:
        expected_active = {
            "run_id": active_before.get("run_id"),
            "source": active_before.get("source"),
            "stage1_run_id": active_before.get("stage1_run_id") or active_before.get("run_id"),
            "stage2_run_id": active_before.get("stage2_run_id") or active_before.get("run_id"),
            "stage2_online_run_id": active_before.get("stage2_online_run_id"),
            "stage1_dir": str(active_before.get("stage1_dir")),
            "stage2_best": str(active_before.get("stage2_best")),
            "stage2_online_best": (
                str(active_before["stage2_online_best"]) if active_before.get("stage2_online_best") else None
            ),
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
        "radar_frame_store": radar_store_telemetry,
        "primary_scorecard": primary_scorecard,
        "stage1_lgbm": stage1,
        "stage2_unet": stage2,
        "promotion": promotion,
        "active_checkpoints": expected_active,
        "best_checkpoints": {
            "stage1": [str(p) for p in sorted(s1_dir.glob("y_*.txt"))],
            "stage2": str(best_path),
            "stage2_online": str(best_online_path) if online_track_trained else None,
        },
        "frame_cache_pruned": cache_cleanup,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    if confirmation_eval is not None:
        summary["confirmation_evaluation"] = confirmation_eval
    atomic_write_json(run_dir / "summary.json", summary, default=float)

    if will_promote:
        ptr_written = promote_staged_run(
            run_id,
            run_dir,
            active_before.get("run_id"),
            promote_stage1=s1_will_promote,
            promote_stage2=s2_will_promote,
            promote_stage2_online=s2o_will_promote,
            active_before=active_before,
            split_info=split_info,
            summary_obj=summary,
            ckpt_root=CKPT,
        )
        promotion["pointer"] = ptr_written
        atomic_write_json(run_dir / "summary.json", summary, default=float)
        log(
            f"PROMOTED run {run_id} (stage1={s1_will_promote}, stage2={s2_will_promote}, stage2_online={s2o_will_promote}) "
            f"-> {CURRENT_PTR} & {ACTIVE_SUMMARY.name} ({promotion.get('reason')})"
        )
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
                details={
                    "run_id": run_id,
                    "promoted": will_promote,
                    "stage1_promoted": s1_will_promote,
                    "stage2_promoted": s2_will_promote,
                    "stage2_online_promoted": s2o_will_promote,
                    "reason": reason_str,
                    "stage1_stall_warning": promotion.get("stage1_stall_warning"),
                    "benchmark_bootstrap_warning": promotion.get("benchmark_bootstrap_warning"),
                    "elapsed_s": summary["elapsed_s"],
                },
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
        if exc.code not in (None, 0, RETRAIN_SKIP_EXIT_CODE):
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

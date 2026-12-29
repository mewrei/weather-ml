"""Primary scorecard, paired group bootstrap gating, atomic checkpoint promotion, and run-dir pruning (`Wave 3` `R12`)."""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

import wm_config as cfg
from wm_data import (
    CKPT,
    HIST_OFFSETS,
    PRATE_SCALE,
    PRIMARY_SUCCESS_METRIC,
    REFL_SCALE,
    STAGE1_PROB_SPECS,
    STAGE1_TARGETS,
    STAGE2_OFFLINE_CIN,
    WET_DBZ_THRESHOLD,
    _best_effort_atomic_copy,
    atomic_write_json,
    cached_radar,
    discover,
    is_site_radar_valid,
    log,
    resolve_active_checkpoints,
    safe_torch_load,
)
from wm_features import prepare_df_for_stage1_bundle
from wm_stage1 import (
    check_stage1_schema,
    evaluate_stage1_split,
    load_stage1_bundle,
    predict_stage1_df,
    predict_stage1_multiscale_df,
)
from wm_stage2 import (
    evaluate_stage2_model,
    filter_online_stage2_samples,
    load_stage2_checkpoint_model,
    stage2_advection_baselines,
    stage2_persistence_baselines,
)

def build_primary_scorecard(
    s1_eval: dict,
    *,
    s2_metrics: dict | None = None,
    s2_online_metrics: dict | None = None,
    s2_persist: dict | None = None,
    s2_advect: dict | None = None,
    s2_online_persist: dict | None = None,
    s2_online_advect: dict | None = None,
) -> dict:
    """Build the locked-in Wave 2b (R5) primary scorecard centered on 25 km exceedance BSS vs advection."""
    exc = (s1_eval or {}).get("exceedance") or {}
    ms = (s1_eval or {}).get("multiscale_targets") or {}
    tgts = (s1_eval or {}).get("targets") or {}

    tiers = (
        ("25km_35dbz", ("prob_refl35_25km_30", "prob_refl35_25km_60")),
        ("25km_20dbz_fallback", ("prob_refl20_25km_30", "prob_refl20_25km_60")),
        ("50km_35dbz_fallback", ("prob_refl35_30", "prob_refl35_60")),
        ("50km_20dbz_fallback", ("prob_refl20_30", "prob_refl20_60")),
    )
    active_tier = "unavailable"
    chosen_keys: tuple[str, ...] = ()
    for tname, pkeys in tiers:
        if any(((exc.get(k) or {}).get("positives") or 0) > 0 for k in pkeys):
            active_tier = tname
            chosen_keys = pkeys
            break
    if not chosen_keys:
        for tname, pkeys in tiers:
            if any(k in exc for k in pkeys):
                active_tier = tname
                chosen_keys = pkeys
                break

    bss_adv_vals = [
        float(v)
        for k in chosen_keys
        if (v := (exc.get(k) or {}).get("brier_skill_vs_advection")) is not None and math.isfinite(float(v))
    ]
    bss_pers_vals = [
        float(v)
        for k in chosen_keys
        if (v := (exc.get(k) or {}).get("brier_skill_vs_persistence")) is not None and math.isfinite(float(v))
    ]
    brier_vals = [
        float(v)
        for k in chosen_keys
        if (v := (exc.get(k) or {}).get("brier")) is not None and math.isfinite(float(v))
    ]
    precip60 = exc.get("prob_precip_site_60") or {}
    ms25_30 = ms.get("y_refl_25km_30") or tgts.get("y_refl_30") or {}
    ms25_60 = ms.get("y_refl_25km_60") or tgts.get("y_refl_60") or {}
    ms5_30 = ms.get("y_refl_5km_30") or {}

    s2_p30 = (s2_metrics or {}).get("refl_p30") or {}
    s2_on_p30 = (s2_online_metrics or {}).get("refl_p30") or {}
    s2_pers_p30 = (s2_persist or {}).get("persistence_baseline_refl_p30") or {}
    s2_adv_p30 = (s2_advect or {}).get("advection_baseline_refl_p30") or {}
    s2_on_pers_src = s2_online_persist if s2_online_persist is not None else s2_persist
    s2_on_adv_src = s2_online_advect if s2_online_advect is not None else s2_advect
    s2_on_pers_p30 = (s2_on_pers_src or {}).get("persistence_baseline_refl_p30") or {}
    s2_on_adv_p30 = (s2_on_adv_src or {}).get("advection_baseline_refl_p30") or {}

    return {
        "spec": PRIMARY_SUCCESS_METRIC,
        "active_tier": active_tier,
        "active_probability_keys": list(chosen_keys),
        "primary_bss_vs_advection": float(np.mean(bss_adv_vals)) if bss_adv_vals else None,
        "primary_bss_vs_persistence": float(np.mean(bss_pers_vals)) if bss_pers_vals else None,
        "primary_mean_brier": float(np.mean(brier_vals)) if brier_vals else None,
        "prob_precip_site_60": {
            "brier": precip60.get("brier"),
            "bss_vs_advection": precip60.get("brier_skill_vs_advection"),
            "bss_vs_persistence": precip60.get("brier_skill_vs_persistence"),
            "csi": precip60.get("csi"),
        },
        "site_25km_p30": {
            "rmse": ms25_30.get("rmse"),
            "wet_only_rmse": (ms25_30.get("wet_only") or {}).get("rmse"),
            "csi20": (ms25_30.get("csi20") or {}).get("csi"),
            "csi35": (ms25_30.get("csi35") or {}).get("csi"),
            "advection_rmse": (ms25_30.get("advection_baseline") or {}).get("rmse"),
            "persistence_rmse": (ms25_30.get("persistence_baseline") or {}).get("rmse"),
        },
        "site_25km_p60": {
            "rmse": ms25_60.get("rmse"),
            "wet_only_rmse": (ms25_60.get("wet_only") or {}).get("rmse"),
            "csi20": (ms25_60.get("csi20") or {}).get("csi"),
            "csi35": (ms25_60.get("csi35") or {}).get("csi"),
            "advection_rmse": (ms25_60.get("advection_baseline") or {}).get("rmse"),
            "persistence_rmse": (ms25_60.get("persistence_baseline") or {}).get("rmse"),
        },
        "site_5km_p30": {
            "rmse": ms5_30.get("rmse"),
            "wet_only_rmse": (ms5_30.get("wet_only") or {}).get("rmse"),
            "csi20": (ms5_30.get("csi20") or {}).get("csi"),
            "csi35": (ms5_30.get("csi35") or {}).get("csi"),
            "advection_rmse": (ms5_30.get("advection_baseline") or {}).get("rmse"),
            "persistence_rmse": (ms5_30.get("persistence_baseline") or {}).get("rmse"),
        },
        "stage2_experimental": {
            "track": "offline_satellite",
            "experimental": True,
            "refl_p30_rmse": s2_p30.get("rmse"),
            "refl_p30_wet_rmse": (s2_p30.get("wet_only") or {}).get("rmse"),
            "refl_p30_csi35": (s2_p30.get("csi35") or {}).get("csi"),
            "fss_20km_20dbz": (s2_p30.get("fss") or {}).get("fss_20km_20dbz"),
            "fss_20km_35dbz": (s2_p30.get("fss") or {}).get("fss_20km_35dbz"),
            "persistence_refl_p30_rmse": s2_pers_p30.get("rmse"),
            "advection_refl_p30_rmse": s2_adv_p30.get("rmse"),
            "advection_refl_p30_csi35": (s2_adv_p30.get("csi35") or {}).get("csi"),
        },
        "stage2_online": (
            {
                "track": "online_radar_residual",
                "experimental": False,
                "refl_p30_rmse": s2_on_p30.get("rmse"),
                "refl_p30_wet_rmse": (s2_on_p30.get("wet_only") or {}).get("rmse"),
                "refl_p30_csi20": (s2_on_p30.get("csi20") or {}).get("csi"),
                "refl_p30_csi35": (s2_on_p30.get("csi35") or {}).get("csi"),
                "fss_20km_20dbz": (s2_on_p30.get("fss") or {}).get("fss_20km_20dbz"),
                "fss_20km_35dbz": (s2_on_p30.get("fss") or {}).get("fss_20km_35dbz"),
                "persistence_refl_p30_rmse": s2_on_pers_p30.get("rmse"),
                "advection_refl_p30_rmse": s2_on_adv_p30.get("rmse"),
                "advection_refl_p30_csi35": (s2_on_adv_p30.get("csi35") or {}).get("csi"),
            }
            if s2_online_metrics is not None
            else None
        ),
    }


STAGE1_COMPOSITE_REFL_SPECS: tuple[tuple[str, str], ...] = (
    ("targets", "y_refl_30"),
    ("targets", "y_refl_60"),
    ("multiscale_targets", "y_refl_25km_30"),
    ("multiscale_targets", "y_refl_25km_60"),
)


def _available_s1_refl_targets(eval_dict: dict) -> set[str]:
    found: set[str] = set()
    if not isinstance(eval_dict, dict):
        return found
    for bucket, tgt in STAGE1_COMPOSITE_REFL_SPECS:
        v = ((eval_dict.get(bucket) or {}).get(tgt) or {}).get("rmse")
        if v is not None and math.isfinite(float(v)):
            found.add(tgt)
    return found


def _composite_s1_rmse(eval_dict: dict, *, target_filter: set[str] | None = None) -> float | None:
    vals = []
    for bucket, tgt in STAGE1_COMPOSITE_REFL_SPECS:
        if target_filter is not None and tgt not in target_filter:
            continue
        v = ((eval_dict.get(bucket) or {}).get(tgt) or {}).get("rmse")
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def _composite_s1_wet_rmse(eval_dict: dict, min_wet: int = 5, *, target_filter: set[str] | None = None) -> float | None:
    vals = []
    for bucket, tgt in STAGE1_COMPOSITE_REFL_SPECS:
        if target_filter is not None and tgt not in target_filter:
            continue
        wo = (((eval_dict.get(bucket) or {}).get(tgt) or {}).get("wet_only")) or {}
        if int(wo.get("n") or 0) >= min_wet and wo.get("rmse") is not None and math.isfinite(float(wo["rmse"])):
            vals.append(float(wo["rmse"]))
    return float(np.mean(vals)) if vals else None


def _extract_s1_storm_csi(eval_dict: dict, min_positives: int = 3) -> tuple[str | None, float | None]:
    t30 = (eval_dict.get("targets", {}) or {}).get("y_refl_30") or {}
    for key in ("csi35", "csi20"):
        blk = t30.get(key) or {}
        obs_pos = int(blk.get("hits") or 0) + int(blk.get("misses") or 0)
        val = blk.get("csi")
        if obs_pos >= min_positives and val is not None and math.isfinite(float(val)):
            return key, float(val)
    return None, None


def _composite_s1_persistence_rmse(eval_dict: dict, *, target_filter: set[str] | None = None) -> float | None:
    vals = []
    for bucket, tgt in STAGE1_COMPOSITE_REFL_SPECS:
        if target_filter is not None and tgt not in target_filter:
            continue
        pb = (((eval_dict.get(bucket) or {}).get(tgt) or {}).get("persistence_baseline")) or {}
        v = pb.get("rmse")
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def _composite_s1_advection_rmse(eval_dict: dict, *, target_filter: set[str] | None = None) -> float | None:
    vals = []
    for bucket, tgt in STAGE1_COMPOSITE_REFL_SPECS:
        if target_filter is not None and tgt not in target_filter:
            continue
        ab = (((eval_dict.get(bucket) or {}).get(tgt) or {}).get("advection_baseline")) or {}
        v = ab.get("rmse")
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


PROMOTION_BOOTSTRAP_MIN_GROUPS = 4
PROMOTION_BOOTSTRAP_SAMPLES = 500
PROMOTION_BOOTSTRAP_SEED = 20261228

# Wave 2b (R6): tighten Stage 2 bootstrap bounds (was 12.0 / 1.35*persist + 4.5, which passed 6.239 vs 5.361 in Step 0)
STAGE2_BOOTSTRAP_MAX_RMSE = 10.5
STAGE2_BOOTSTRAP_PERSIST_FACTOR = 1.05
STAGE2_BOOTSTRAP_PERSIST_MARGIN = 0.50


def paired_group_bootstrap_rmse_ci(
    group_weights: dict[str, float],
    group_sq_cand: dict[str, float],
    group_sq_ref: dict[str, float],
    *,
    min_groups: int = PROMOTION_BOOTSTRAP_MIN_GROUPS,
    n_boot: int = PROMOTION_BOOTSTRAP_SAMPLES,
    seed: int = PROMOTION_BOOTSTRAP_SEED,
) -> dict:
    """Paired event/day block-bootstrap 95% CI on `(RMSE_cand - RMSE_ref)` (`R6`)."""
    common = sorted(
        g
        for g, w in group_weights.items()
        if w > 0 and g in group_sq_cand and g in group_sq_ref
    )
    n_g = len(common)
    if n_g < max(2, int(min_groups)):
        return {
            "available": False,
            "n_groups": n_g,
            "suppressed_reason": f"requires >={min_groups} paired evaluation event/day groups",
        }
    w_arr = np.asarray([float(group_weights[g]) for g in common], dtype=np.float64)
    sc_arr = np.asarray([float(group_sq_cand[g]) for g in common], dtype=np.float64)
    sr_arr = np.asarray([float(group_sq_ref[g]) for g in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_g, size=(int(n_boot), n_g))
    w_b = np.maximum(w_arr[picks].sum(axis=1), 1.0)
    rc_b = np.sqrt(sc_arr[picks].sum(axis=1) / w_b)
    rr_b = np.sqrt(sr_arr[picks].sum(axis=1) / w_b)
    diff_b = rc_b - rr_b
    w_tot = max(float(w_arr.sum()), 1.0)
    return {
        "available": True,
        "n_groups": n_g,
        "groups": common,
        "n_boot": int(n_boot),
        "point_cand_rmse": float(np.sqrt(sc_arr.sum() / w_tot)),
        "point_ref_rmse": float(np.sqrt(sr_arr.sum() / w_tot)),
        "rmse_diff_mean": float(np.mean(diff_b)),
        "rmse_diff_ci95": [float(np.percentile(diff_b, 2.5)), float(np.percentile(diff_b, 97.5))],
    }


def _stage1_paired_group_bootstrap(
    cand_bundle: dict,
    inc_bundle: dict,
    eval_df,
    inc_eval_df,
    *,
    min_groups: int = PROMOTION_BOOTSTRAP_MIN_GROUPS,
) -> dict:
    if len(eval_df) == 0 or "group" not in eval_df.columns:
        return {"available": False, "n_groups": 0, "suppressed_reason": "missing_group_column"}
    c_preds_base, _ = predict_stage1_df(cand_bundle, eval_df)
    i_preds_base, _ = predict_stage1_df(inc_bundle, inc_eval_df)
    c_preds = {**c_preds_base, **predict_stage1_multiscale_df(cand_bundle, eval_df)}
    i_preds = {**i_preds_base, **predict_stage1_multiscale_df(inc_bundle, inc_eval_df)}
    g_col = eval_df["group"].astype(str).to_numpy()
    g_w: dict[str, float] = {}
    g_sc: dict[str, float] = {}
    g_sr: dict[str, float] = {}
    for _bucket, tgt in STAGE1_COMPOSITE_REFL_SPECS:
        if tgt not in eval_df.columns or tgt not in c_preds or tgt not in i_preds:
            continue
        yv = eval_df[tgt].to_numpy(dtype=float)
        cp = np.asarray(c_preds[tgt], dtype=float)
        ip = np.asarray(i_preds[tgt], dtype=float)
        ok = np.isfinite(yv) & np.isfinite(cp) & np.isfinite(ip)
        if not ok.any():
            continue
        ec2 = (cp[ok] - yv[ok]) ** 2
        er2 = (ip[ok] - yv[ok]) ** 2
        for gname, sc_v, sr_v in zip(g_col[ok], ec2, er2):
            g_w[gname] = g_w.get(gname, 0.0) + 1.0
            g_sc[gname] = g_sc.get(gname, 0.0) + float(sc_v)
            g_sr[gname] = g_sr.get(gname, 0.0) + float(sr_v)
    return paired_group_bootstrap_rmse_ci(g_w, g_sc, g_sr, min_groups=min_groups)


def _stage2_paired_group_bootstrap(
    cand_s2_metrics: dict,
    inc_s2_metrics: dict,
    *,
    min_groups: int = PROMOTION_BOOTSTRAP_MIN_GROUPS,
) -> dict:
    cg = (cand_s2_metrics or {}).get("by_group_refl_p30") or {}
    ig = (inc_s2_metrics or {}).get("by_group_refl_p30") or {}
    if not cg or not ig:
        return {"available": False, "n_groups": 0, "suppressed_reason": "missing_by_group_refl_p30"}
    g_w: dict[str, float] = {}
    g_sc: dict[str, float] = {}
    g_sr: dict[str, float] = {}
    for gname, crec in cg.items():
        irec = ig.get(gname)
        if not isinstance(crec, dict) or not isinstance(irec, dict):
            continue
        nc = float(crec.get("n_pixels") or 0.0)
        ni = float(irec.get("n_pixels") or 0.0)
        if nc > 0 and abs(nc - ni) < 1e-3:
            g_w[gname] = nc
            g_sc[gname] = float(crec.get("sum_sq_err") or 0.0)
            g_sr[gname] = float(irec.get("sum_sq_err") or 0.0)
    return paired_group_bootstrap_rmse_ci(g_w, g_sc, g_sr, min_groups=min_groups)


def _extract_s2_wet_and_csi(s2_metrics: dict, min_wet_px: int = 50, min_pos_px: int = 20) -> tuple[float | None, str | None, float | None]:
    p30 = (s2_metrics or {}).get("refl_p30") or {}
    wo = p30.get("wet_only") or {}
    wet_rmse = (
        float(wo["rmse"])
        if (int(wo.get("n_pixels") or 0) >= min_wet_px and wo.get("rmse") is not None and math.isfinite(float(wo["rmse"])))
        else None
    )
    for key in ("csi35", "csi20"):
        blk = p30.get(key) or {}
        obs_pos = int(blk.get("hits") or 0) + int(blk.get("misses") or 0)
        val = blk.get("csi")
        if obs_pos >= min_pos_px and val is not None and math.isfinite(float(val)):
            return wet_rmse, key, float(val)
    return wet_rmse, None, None


STAGE1_PRIMARY_BSS_TOLERANCE = 0.02


def _finite(x) -> bool:
    return x is not None and math.isfinite(float(x))


def stage1_baseline_and_primary_reasons(
    *,
    cand_rmse,
    persist_rmse,
    advect_rmse,
    cand_primary_bss,
    inc_primary_bss,
    primary_tolerance: float = STAGE1_PRIMARY_BSS_TOLERANCE,
) -> list[str]:
    """Stage 1 rejection reasons that must hold regardless of bootstrap availability.

    The candidate must strictly beat both semi-Lagrangian advection and persistence on composite RMSE, must have a
    Primary Success Metric (BSS vs advection) > 0, and must not be worse than the incumbent's by more than
    `primary_tolerance`. Missing baselines or metrics reject (use --force-promote to override).
    """
    reasons: list[str] = []
    if not _finite(cand_rmse):
        return ["missing_stage1_candidate_rmse_require_force_promote"]
    for name, ref in (("advection", advect_rmse), ("persistence", persist_rmse)):
        if not _finite(ref):
            reasons.append(f"missing_stage1_{name}_baseline_require_force_promote")
        elif float(cand_rmse) >= float(ref):
            reasons.append(f"stage1_refl_rmse {float(cand_rmse):.3f} does not beat {name} {float(ref):.3f}")
    if not _finite(cand_primary_bss):
        reasons.append("missing_stage1_primary_bss_vs_advection_require_force_promote")
    else:
        if float(cand_primary_bss) <= 0.0:
            reasons.append(f"stage1_primary_bss_vs_advection {float(cand_primary_bss):+.4f} <= 0")
        if _finite(inc_primary_bss) and float(cand_primary_bss) < float(inc_primary_bss) - float(primary_tolerance):
            reasons.append(
                f"stage1_primary_bss_vs_advection {float(cand_primary_bss):+.4f} < incumbent "
                f"{float(inc_primary_bss):+.4f} - {float(primary_tolerance):.3f}"
            )
    return reasons


def stage2_initial_baseline_reasons(cand_rmse, persist_rmse, advect_rmse) -> list[str]:
    """Stage 2 baseline bound used when there is no incumbent (same limit as the out-of-sample baseline check)."""
    if not _finite(cand_rmse):
        return ["missing_stage2_candidate_rmse_require_force_promote"]
    ref_bars = [float(x) for x in (persist_rmse, advect_rmse) if _finite(x)]
    if not ref_bars:
        return ["missing_stage2_baselines_require_force_promote"]
    limit = min(STAGE2_BOOTSTRAP_MAX_RMSE, max(ref_bars) * STAGE2_BOOTSTRAP_PERSIST_FACTOR + STAGE2_BOOTSTRAP_PERSIST_MARGIN)
    if float(cand_rmse) > limit:
        return [
            f"stage2_refl_p30_rmse {float(cand_rmse):.3f} > baseline_limit {limit:.3f} "
            f"(advection {advect_rmse}, persistence {persist_rmse})"
        ]
    return []


def stage2_online_baseline_reasons(cand_rmse, persist_rmse, advect_rmse) -> list[str]:
    """Track B must be at least as good as both advection and persistence, with no added margin.

    Fail closed when the candidate RMSE or either baseline is missing or NaN. Track A keeps
    the looser satellite-only bootstrap ceiling in `stage2_initial_baseline_reasons`.
    """
    reasons: list[str] = []
    if not _finite(cand_rmse):
        reasons.append("missing_stage2_online_candidate_rmse_require_force_promote")
    missing: list[str] = []
    if not _finite(persist_rmse):
        missing.append("persistence")
    if not _finite(advect_rmse):
        missing.append("advection")
    if missing:
        reasons.append("missing_stage2_online_baseline_require_force_promote:" + ",".join(missing))
        return reasons
    if reasons:
        return reasons
    cand = float(cand_rmse)
    persist = float(persist_rmse)
    advect = float(advect_rmse)
    limit = min(persist, advect)
    if cand > persist:
        reasons.append(f"stage2_online_refl_p30_rmse {cand:.3f} > persistence {persist:.3f}")
    if cand > advect:
        reasons.append(f"stage2_online_refl_p30_rmse {cand:.3f} > advection {advect:.3f}")
    if cand > limit and not reasons:
        reasons.append(
            f"stage2_online_refl_p30_rmse {cand:.3f} > min(advection, persistence) {limit:.3f}"
        )
    return reasons


def stage1_primary_stall_note(stage1_info: dict, promotion: dict) -> str | None:
    """Explain a fail-closed Stage 1 stall when the primary-metric classifiers were skipped (so no BSS exists)."""
    reasons = [str(r) for r in (promotion.get("stage1_rejection_reasons") or [])]
    if promotion.get("stage1_promoted") or not any("missing_stage1_primary_bss" in r for r in reasons):
        return None
    clfs = (stage1_info or {}).get("exceedance_classifiers") or {}
    keys = [*PRIMARY_SUCCESS_METRIC["probability_keys"], *PRIMARY_SUCCESS_METRIC["fallback_probability_keys"]]
    skipped = {k: (clfs.get(k) or {}).get("skipped") for k in keys if (clfs.get(k) or {}).get("skipped")}
    detail = "; ".join(f"{k}: {v}" for k, v in skipped.items()) if skipped else "no primary-metric probabilities on the benchmark"
    return (
        "stage1_cannot_promote_without_primary_bss (exceedance classifiers unavailable: "
        f"{detail}); Stage 1 stays on the incumbent until enough wet/dry training samples exist or --force-promote is used"
    )


def incumbent_in_sample_eval_groups(
    active_info: dict,
    eval_groups: list[str] | set[str] | None,
    eval_split: str = "benchmark",
) -> set[str]:
    """Eval groups that an active checkpoint trained or early-stopped on."""
    if not eval_groups or active_info.get("source") != "current.json":
        return set()
    eval_set = {str(g) for g in eval_groups}
    leaked: set[str] = set()
    prefixes = ["stage1", "stage2"]
    if active_info.get("stage2_online_best") or active_info.get("stage2_online_has_split_provenance"):
        prefixes.append("stage2_online")
    for prefix in prefixes:
        has_prov = bool(active_info.get(f"{prefix}_has_split_provenance", active_info.get("has_split_provenance")))
        if not has_prov:
            continue
        s_tr = set(active_info.get(f"{prefix}_train_groups") or active_info.get("train_groups") or [])
        s_va = set(active_info.get(f"{prefix}_val_groups") or active_info.get("val_groups") or [])
        s_used = (s_tr | s_va) if eval_split == "benchmark" else s_tr
        leaked |= eval_set & {str(g) for g in s_used}
    return leaked


def _stage2_rmse_for_groups(metrics: dict | None, groups: set[str] | list[str]) -> float | None:
    """Pixel-weighted Stage 2 +30 min RMSE over the named evaluation groups."""
    by_g = (metrics or {}).get("by_group_refl_p30") or {}
    n_pix = 0.0
    sse = 0.0
    for g in groups:
        rec = by_g.get(g) or by_g.get(str(g))
        if not isinstance(rec, dict):
            continue
        n = float(rec.get("n_pixels") or 0.0)
        if n <= 0:
            continue
        n_pix += n
        sse += float(rec.get("sum_sq_err") or 0.0)
    if n_pix <= 0:
        return None
    return float(math.sqrt(sse / n_pix))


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
    cand_s2_online_metrics: dict | None = None,
    eval_online_samples: list[dict] | None = None,
) -> dict:
    """Compare staged candidate Stage 1, Offline Stage 2, and Online Stage 2 independently against incumbents & baselines."""
    if smoke:
        return {
            "promoted": False,
            "stage1_promoted": False,
            "stage2_promoted": False,
            "stage2_online_promoted": False,
            "all_stages_promoted": False,
            "reason": "smoke_test_never_promotes",
        }
    if no_promote:
        return {
            "promoted": False,
            "stage1_promoted": False,
            "stage2_promoted": False,
            "stage2_online_promoted": False,
            "all_stages_promoted": False,
            "reason": "no_promote_flag",
        }
    if not cand_s1_bundle.get("models"):
        return {
            "promoted": False,
            "stage1_promoted": False,
            "stage2_promoted": False,
            "stage2_online_promoted": False,
            "all_stages_promoted": False,
            "reason": "sanity_failed_no_stage1_models",
        }
    if not cand_s2_metrics.get("finite", True):
        return {
            "promoted": False,
            "stage1_promoted": False,
            "stage2_promoted": False,
            "stage2_online_promoted": False,
            "all_stages_promoted": False,
            "reason": "sanity_failed_stage2_non_finite",
        }
    if cand_s2_online_metrics is not None and not cand_s2_online_metrics.get("finite", True):
        return {
            "promoted": False,
            "stage1_promoted": False,
            "stage2_promoted": False,
            "stage2_online_promoted": False,
            "all_stages_promoted": False,
            "reason": "sanity_failed_stage2_online_non_finite",
        }

    leaked_eval = incumbent_in_sample_eval_groups(
        active_info,
        eval_groups or [s.get("group") for s in eval_samples],
        eval_split,
    )
    excluded_leaked_eval_groups = sorted(leaked_eval)
    if leaked_eval:
        eval_samples = [s for s in eval_samples if str(s.get("group")) not in leaked_eval]
        if eval_online_samples is not None:
            eval_online_samples = [s for s in eval_online_samples if str(s.get("group")) not in leaked_eval]
        if eval_df is not None and len(eval_df) and "group" in getattr(eval_df, "columns", []):
            eval_df = eval_df.loc[~eval_df["group"].astype(str).isin(leaked_eval)].copy()
        clean_groups = {str(s.get("group")) for s in eval_samples}
        clean_s2_rmse = _stage2_rmse_for_groups(cand_s2_metrics, clean_groups)
        if clean_s2_rmse is not None:
            cand_s2_metrics = dict(cand_s2_metrics)
            p30 = dict(cand_s2_metrics.get("refl_p30") or {})
            p30["rmse"] = clean_s2_rmse
            cand_s2_metrics["refl_p30"] = p30
        if cand_s2_online_metrics is not None:
            clean_s2o_rmse = _stage2_rmse_for_groups(cand_s2_online_metrics, clean_groups)
            if clean_s2o_rmse is not None:
                cand_s2_online_metrics = dict(cand_s2_online_metrics)
                p30_on = dict(cand_s2_online_metrics.get("refl_p30") or {})
                p30_on["rmse"] = clean_s2o_rmse
                cand_s2_online_metrics["refl_p30"] = p30_on
        if eval_groups:
            eval_groups = [g for g in eval_groups if str(g) not in leaked_eval]

    def _eval_radar_of(s: dict, lead: int) -> dict | None:
        p = s["radar"].get(lead)
        if p is None:
            return None
        r = radar_arr.get((p, s["radar_src"])) if radar_arr is not None else cached_radar(p, s["radar_src"])
        return r if is_site_radar_valid(r) else None

    cand_s1_eval = evaluate_stage1_split(cand_s1_bundle, eval_df) if len(eval_df) else {}
    cand_s1_rmse = _composite_s1_rmse(cand_s1_eval)
    cand_s1_wet_rmse = _composite_s1_wet_rmse(cand_s1_eval)
    cand_s1_csi_key, cand_s1_csi = _extract_s1_storm_csi(cand_s1_eval)
    persist_s1_rmse = _composite_s1_persistence_rmse(cand_s1_eval)
    advect_s1_rmse = _composite_s1_advection_rmse(cand_s1_eval)

    cand_s2_p30 = cand_s2_metrics.get("refl_p30") or {}
    cand_s2_rmse = cand_s2_p30.get("rmse")
    cand_s2_csi35 = (cand_s2_p30.get("csi35") or {}).get("csi")
    cand_s2_wet_rmse, cand_s2_csi_key, cand_s2_csi = _extract_s2_wet_and_csi(cand_s2_metrics)
    s2_pers_eval = stage2_persistence_baselines(eval_samples, _eval_radar_of) if eval_samples else {}
    persist_s2_rmse = (s2_pers_eval.get("persistence_baseline_refl_p30") or {}).get("rmse")
    s2_adv_eval = stage2_advection_baselines(eval_samples, _eval_radar_of) if eval_samples else {}
    advect_s2_p30 = s2_adv_eval.get("advection_baseline_refl_p30") or {}
    advect_s2_rmse = advect_s2_p30.get("rmse")
    advect_s2_csi35 = (advect_s2_p30.get("csi35") or {}).get("csi")

    cand_s2o_p30 = (cand_s2_online_metrics or {}).get("refl_p30") or {}
    cand_s2o_rmse = cand_s2o_p30.get("rmse")
    has_online_cand = (
        cand_s2_online_metrics is not None
        and cand_s2o_rmse is not None
        and math.isfinite(float(cand_s2o_rmse))
    )
    cand_s2o_csi35 = (cand_s2o_p30.get("csi35") or {}).get("csi") if has_online_cand else None
    cand_s2o_wet_rmse, cand_s2o_csi_key, cand_s2o_csi = (
        _extract_s2_wet_and_csi(cand_s2_online_metrics) if has_online_cand and cand_s2_online_metrics else (None, None, None)
    )
    online_eval_s = (
        eval_online_samples
        if eval_online_samples is not None
        else (filter_online_stage2_samples(eval_samples, radar_arr) if (has_online_cand and eval_samples) else [])
    )
    s2o_pers_eval = (
        stage2_persistence_baselines(online_eval_s, _eval_radar_of, allow_lag10_fallback=True)
        if (has_online_cand and online_eval_s)
        else {}
    )
    persist_s2o_rmse = (s2o_pers_eval.get("persistence_baseline_refl_p30") or {}).get("rmse")
    s2o_adv_eval = (
        stage2_advection_baselines(online_eval_s, _eval_radar_of, allow_lag10_fallback=True)
        if (has_online_cand and online_eval_s)
        else {}
    )
    advect_s2o_p30 = s2o_adv_eval.get("advection_baseline_refl_p30") or {}
    advect_s2o_rmse = advect_s2o_p30.get("rmse")
    advect_s2o_csi35 = (advect_s2o_p30.get("csi35") or {}).get("csi")

    base_metrics = {
        "persistence_stage1_refl_rmse": persist_s1_rmse,
        "advection_stage1_refl_rmse": advect_s1_rmse,
        "candidate_stage1_refl_rmse": cand_s1_rmse,
        "candidate_stage1_wet_refl_rmse": cand_s1_wet_rmse,
        "persistence_stage2_refl_p30_rmse": persist_s2_rmse,
        "advection_stage2_refl_p30_rmse": advect_s2_rmse,
        "advection_stage2_refl_p30_csi35": advect_s2_csi35,
        "candidate_stage2_refl_p30_rmse": cand_s2_rmse,
        "candidate_stage2_wet_refl_p30_rmse": cand_s2_wet_rmse,
        "candidate_stage2_refl_p30_csi35": cand_s2_csi35,
        "persistence_stage2_online_refl_p30_rmse": persist_s2o_rmse if has_online_cand else None,
        "advection_stage2_online_refl_p30_rmse": advect_s2o_rmse if has_online_cand else None,
        "advection_stage2_online_refl_p30_csi35": advect_s2o_csi35 if has_online_cand else None,
        "candidate_stage2_online_refl_p30_rmse": cand_s2o_rmse if has_online_cand else None,
        "candidate_stage2_online_wet_refl_p30_rmse": cand_s2o_wet_rmse,
        "candidate_stage2_online_refl_p30_csi35": cand_s2o_csi35,
    }

    if force_promote:
        return {
            "promoted": True,
            "stage1_promoted": True,
            "stage2_promoted": True,
            "stage2_online_promoted": bool(has_online_cand),
            "all_stages_promoted": True,
            "reason": "force_promote",
            **base_metrics,
        }

    if eval_samples and (
        cand_s1_rmse is None
        or not math.isfinite(float(cand_s1_rmse))
        or cand_s2_rmse is None
        or not math.isfinite(float(cand_s2_rmse))
    ):
        return {
            "promoted": False,
            "stage1_promoted": False,
            "stage2_promoted": False,
            "stage2_online_promoted": False,
            "all_stages_promoted": False,
            "reason": "sanity_failed_missing_candidate_metrics",
            **base_metrics,
        }

    inc_s1_dir: Path = active_info["stage1_dir"]
    inc_s2_best: Path = active_info["stage2_best"]
    if not inc_s1_dir.is_dir() or not inc_s2_best.is_file():
        # No incumbent to compare with, but the candidate must still beat the baselines and satisfy the
        # Primary Success Metric. With nothing to retain, both required stages must pass for either to promote.
        init_s1_reasons = stage1_baseline_and_primary_reasons(
            cand_rmse=cand_s1_rmse,
            persist_rmse=persist_s1_rmse,
            advect_rmse=advect_s1_rmse,
            cand_primary_bss=(build_primary_scorecard(cand_s1_eval).get("primary_bss_vs_advection") if cand_s1_eval else None),
            inc_primary_bss=None,
        )
        init_s2_reasons = stage2_initial_baseline_reasons(cand_s2_rmse, persist_s2_rmse, advect_s2_rmse)
        init_s2o_reasons = (
            stage2_online_baseline_reasons(cand_s2o_rmse, persist_s2o_rmse, advect_s2o_rmse)
            if has_online_cand
            else []
        )
        init_ok = not init_s1_reasons and not init_s2_reasons
        init_s2o_ok = bool(has_online_cand and not init_s2o_reasons)
        return {
            "promoted": init_ok,
            "stage1_promoted": init_ok,
            "stage2_promoted": init_ok,
            "stage2_online_promoted": bool(init_ok and init_s2o_ok),
            "all_stages_promoted": bool(init_ok and (init_s2o_ok if has_online_cand else True)),
            "stage1_gate_passed": not init_s1_reasons,
            "stage2_gate_passed": not init_s2_reasons,
            "stage2_online_gate_passed": init_s2o_ok if has_online_cand else None,
            "stage1_rejection_reasons": init_s1_reasons,
            "stage2_rejection_reasons": init_s2_reasons,
            "stage2_online_rejection_reasons": init_s2o_reasons if has_online_cand else [],
            "reason": (
                (
                    "initial_promotion_no_incumbent"
                    + (
                        f" (stage2_online_held: {'; '.join(init_s2o_reasons)})"
                        if has_online_cand and not init_s2o_ok
                        else ""
                    )
                )
                if init_ok
                else "rejected_initial_no_incumbent: " + "; ".join([*init_s1_reasons, *init_s2_reasons, *init_s2o_reasons])
            ),
            **base_metrics,
        }

    if not eval_samples:
        return {
            "promoted": False,
            "stage1_promoted": False,
            "stage2_promoted": False,
            "stage2_online_promoted": False,
            "all_stages_promoted": False,
            "reason": "no_holdout_samples_require_force_promote",
            **base_metrics,
        }

    # Per-stage out-of-sample split provenance checks
    eval_group_set = set(eval_groups or {s["group"] for s in eval_samples})

    def _stage_bootstrap_reason(prefix: str) -> str | None:
        s_tr = set(active_info.get(f"{prefix}_train_groups") or active_info.get("train_groups") or [])
        s_va = set(active_info.get(f"{prefix}_val_groups") or active_info.get("val_groups") or [])
        s_used = (s_tr | s_va) if eval_split == "benchmark" else s_tr
        leaked = sorted(eval_group_set & s_used)
        has_prov = bool(active_info.get(f"{prefix}_has_split_provenance", active_info.get("has_split_provenance")))
        if active_info.get("source") != "current.json" or not has_prov:
            return "legacy_incumbent_without_split_provenance"
        if leaked:
            return f"incumbent_in_sample_on_eval_groups:{','.join(leaked)}"
        return None

    s1_boot_reason = _stage_bootstrap_reason("stage1")
    s2_boot_reason = _stage_bootstrap_reason("stage2")

    # Evaluate incumbent Stage 1 & Stage 2 on the identical evaluation split (logged even during bootstrap)
    inc_bundle = None
    inc_eval_df = eval_df
    inc_s1_eval: dict = {}
    inc_s1_rmse = None
    inc_s1_wet_rmse = None
    inc_s1_loadable = False
    inc_s2_ev: dict = {}
    inc_s2_rmse = None
    inc_s2_wet_rmse = None
    inc_s2_csi_key = None
    inc_s2_csi = None
    inc_s2_loadable = False
    inc_s2o_ev: dict = {}
    inc_s2o_rmse = None
    inc_s2o_wet_rmse = None
    inc_s2o_csi_key = None
    inc_s2o_csi = None
    compat_notes: list[str] = []
    s1_compat_notes: list[str] = []
    s2_compat_notes: list[str] = []
    s2o_compat_notes: list[str] = []

    cand_vs_inc_s1_rmse = cand_s1_rmse
    cand_vs_inc_s1_wet_rmse = cand_s1_wet_rmse
    try:
        inc_bundle = load_stage1_bundle(inc_s1_dir)
        inc_s1_loadable = bool(inc_bundle.get("models"))
        inc_eval_df = prepare_df_for_stage1_bundle(inc_bundle, eval_df)
        absent = check_stage1_schema(inc_bundle, inc_eval_df.columns)
        if absent:
            note = f"incumbent_stage1_schema_incompatible:{len(absent)}"
            compat_notes.append(note)
            s1_compat_notes.append(note)
        elif inc_s1_loadable:
            if inc_eval_df is not eval_df:
                compat_notes.append("incumbent_stage1_evaluated_with_retired_doy_compat")
            inc_s1_eval = evaluate_stage1_split(inc_bundle, inc_eval_df)
            common_s1_tgts = _available_s1_refl_targets(cand_s1_eval) & _available_s1_refl_targets(inc_s1_eval)
            if common_s1_tgts:
                inc_s1_rmse = _composite_s1_rmse(inc_s1_eval, target_filter=common_s1_tgts)
                inc_s1_wet_rmse = _composite_s1_wet_rmse(inc_s1_eval, target_filter=common_s1_tgts)
                cand_vs_inc_s1_rmse = _composite_s1_rmse(cand_s1_eval, target_filter=common_s1_tgts)
                cand_vs_inc_s1_wet_rmse = _composite_s1_wet_rmse(cand_s1_eval, target_filter=common_s1_tgts)
            else:
                inc_s1_rmse = _composite_s1_rmse(inc_s1_eval)
                inc_s1_wet_rmse = _composite_s1_wet_rmse(inc_s1_eval)
    except Exception as exc:
        note = f"incumbent_stage1_error:{type(exc).__name__}"
        compat_notes.append(note)
        s1_compat_notes.append(note)

    try:
        ck = safe_torch_load(inc_s2_best, map_location=device)
        inc_m, inc_meta = load_stage2_checkpoint_model(ck, device)
        inc_g_mean = np.asarray(ck["g_mean"], np.float32)
        inc_g_std = np.asarray(ck["g_std"], np.float32)
        inc_refl_scale = float(inc_meta.get("refl_scale", REFL_SCALE))
        inc_prate_scale = float(inc_meta.get("prate_scale", PRATE_SCALE))
        inc_s2_ev, _ = evaluate_stage2_model(
            inc_m, eval_samples, goes_arr, radar_arr, inc_g_mean, inc_g_std,
            device=device, workers=workers, refl_scale=inc_refl_scale, prate_scale=inc_prate_scale,
            online_track=(inc_meta["in_channels"] > STAGE2_OFFLINE_CIN),
            target_mode=inc_meta["target_mode"],
        )
        if not inc_s2_ev.get("finite", True):
            note = "incumbent_stage2_non_finite"
            compat_notes.append(note)
            s2_compat_notes.append(note)
        else:
            inc_s2_loadable = True
            inc_s2_rmse = (inc_s2_ev.get("refl_p30") or {}).get("rmse")
            inc_s2_wet_rmse, inc_s2_csi_key, inc_s2_csi = _extract_s2_wet_and_csi(inc_s2_ev)
        del inc_m
    except Exception as exc:
        note = f"incumbent_stage2_error:{type(exc).__name__}"
        compat_notes.append(note)
        s2_compat_notes.append(note)

    inc_s2_on_best = active_info.get("stage2_online_best")
    has_inc_s2_online = isinstance(inc_s2_on_best, Path) and inc_s2_on_best.is_file()
    if has_online_cand and has_inc_s2_online and online_eval_s:
        try:
            ck_on = safe_torch_load(inc_s2_on_best, map_location=device)
            inc_m_on, inc_meta_on = load_stage2_checkpoint_model(ck_on, device)
            inc_on_mean = np.asarray(ck_on["g_mean"], np.float32)
            inc_on_std = np.asarray(ck_on["g_std"], np.float32)
            inc_s2o_ev, _ = evaluate_stage2_model(
                inc_m_on,
                online_eval_s,
                goes_arr,
                radar_arr,
                inc_on_mean,
                inc_on_std,
                device=device,
                workers=workers,
                refl_scale=float(inc_meta_on.get("refl_scale", REFL_SCALE)),
                prate_scale=float(inc_meta_on.get("prate_scale", PRATE_SCALE)),
                online_track=True,
                target_mode=inc_meta_on["target_mode"],
            )
            if not inc_s2o_ev.get("finite", True):
                note = "incumbent_stage2_online_non_finite"
                compat_notes.append(note)
                s2o_compat_notes.append(note)
            else:
                inc_s2o_rmse = (inc_s2o_ev.get("refl_p30") or {}).get("rmse")
                inc_s2o_wet_rmse, inc_s2o_csi_key, inc_s2o_csi = _extract_s2_wet_and_csi(inc_s2o_ev)
            del inc_m_on
        except Exception as exc:
            note = f"incumbent_stage2_online_error:{type(exc).__name__}"
            compat_notes.append(note)
            s2o_compat_notes.append(note)

    # ---- Independent Stage 1 Gate
    s1_reasons: list[str] = []
    s1_boot_ci: dict = {"available": False, "n_groups": len(eval_group_set)}
    if s1_boot_reason is not None:
        if persist_s1_rmse is None or not math.isfinite(float(persist_s1_rmse)):
            s1_reasons.append("missing_stage1_persistence_baseline_require_force_promote")
        elif float(cand_s1_rmse) > float(persist_s1_rmse) * 1.03 + 0.05:
            s1_reasons.append(f"stage1_refl_rmse {cand_s1_rmse:.3f} > persistence {persist_s1_rmse:.3f}")
        elif (
            inc_s1_rmse is not None
            and cand_vs_inc_s1_rmse is not None
            and math.isfinite(float(inc_s1_rmse))
            and float(cand_vs_inc_s1_rmse) > float(inc_s1_rmse) * 1.03 + 0.05
        ):
            s1_reasons.append(f"stage1_refl_rmse {cand_vs_inc_s1_rmse:.3f} > incumbent {inc_s1_rmse:.3f}")
    else:
        if inc_s1_rmse is None or inc_bundle is None or cand_vs_inc_s1_rmse is None:
            s1_reasons.append(f"incumbent_stage1_unavailable:{','.join(s1_compat_notes) or 'missing_metric'}")
        else:
            s1_boot_ci = _stage1_paired_group_bootstrap(cand_s1_bundle, inc_bundle, eval_df, inc_eval_df)
            if s1_boot_ci.get("available"):
                hi95 = float(s1_boot_ci["rmse_diff_ci95"][1])
                if hi95 > 0.0:
                    s1_reasons.append(
                        f"stage1_block_bootstrap_upper_ci95 {hi95:+.3f} > 0.000 "
                        f"(cand {cand_vs_inc_s1_rmse:.3f} vs incumbent {inc_s1_rmse:.3f})"
                    )
            elif float(cand_vs_inc_s1_rmse) > float(inc_s1_rmse) + 0.02:
                s1_reasons.append(f"stage1_refl_rmse {cand_vs_inc_s1_rmse:.3f} > incumbent {inc_s1_rmse:.3f}")
            if (
                cand_vs_inc_s1_wet_rmse is not None
                and inc_s1_wet_rmse is not None
                and float(cand_vs_inc_s1_wet_rmse) > float(inc_s1_wet_rmse) + 0.15
            ):
                s1_reasons.append(f"stage1_wet_refl_rmse {cand_vs_inc_s1_wet_rmse:.3f} > incumbent {inc_s1_wet_rmse:.3f} + 0.150")
            if cand_s1_csi_key is not None and cand_s1_csi is not None:
                inc_blk = ((inc_s1_eval.get("targets") or {}).get("y_refl_30") or {}).get(cand_s1_csi_key) or {}
                inc_csi_v = inc_blk.get("csi")
                if inc_csi_v is not None and math.isfinite(float(inc_csi_v)) and float(cand_s1_csi) < float(inc_csi_v) - 0.02:
                    s1_reasons.append(f"stage1_{cand_s1_csi_key} {cand_s1_csi:.3f} < incumbent {float(inc_csi_v):.3f} - 0.020")

    # Unconditional Stage 1 requirements (apply on both the bootstrap and out-of-sample paths, and even when the
    # paired block bootstrap cannot run): beat advection and persistence, and satisfy the Primary Success Metric.
    cand_primary_bss = build_primary_scorecard(cand_s1_eval).get("primary_bss_vs_advection") if cand_s1_eval else None
    inc_primary_bss = build_primary_scorecard(inc_s1_eval).get("primary_bss_vs_advection") if inc_s1_eval else None
    s1_reasons.extend(
        stage1_baseline_and_primary_reasons(
            cand_rmse=cand_s1_rmse,
            persist_rmse=persist_s1_rmse,
            advect_rmse=advect_s1_rmse,
            cand_primary_bss=cand_primary_bss,
            inc_primary_bss=inc_primary_bss,
        )
    )

    # ---- Independent Offline Stage 2 Gate (Track A: tightened vs persistence/advection + incumbent + wet-only + CSI35)
    s2_reasons: list[str] = []
    s2_boot_ci: dict = {"available": False, "n_groups": len(eval_group_set)}
    s2_boot_limit = STAGE2_BOOTSTRAP_MAX_RMSE
    if persist_s2_rmse is not None and math.isfinite(float(persist_s2_rmse)):
        s2_boot_limit = min(
            STAGE2_BOOTSTRAP_MAX_RMSE,
            float(persist_s2_rmse) * STAGE2_BOOTSTRAP_PERSIST_FACTOR + STAGE2_BOOTSTRAP_PERSIST_MARGIN,
        )
    if s2_boot_reason is not None:
        if persist_s2_rmse is None or not math.isfinite(float(persist_s2_rmse)):
            s2_reasons.append("missing_stage2_persistence_baseline_require_force_promote")
        elif float(cand_s2_rmse) > float(s2_boot_limit):
            s2_reasons.append(
                f"stage2_refl_p30_rmse {cand_s2_rmse:.3f} > bootstrap_limit {s2_boot_limit:.3f} "
                f"(persistence {persist_s2_rmse:.3f}, ceiling {STAGE2_BOOTSTRAP_MAX_RMSE:.1f})"
            )
        elif inc_s2_rmse is not None and math.isfinite(float(inc_s2_rmse)) and float(cand_s2_rmse) > float(inc_s2_rmse) + 0.05:
            s2_reasons.append(f"stage2_refl_p30_rmse {cand_s2_rmse:.3f} > incumbent {inc_s2_rmse:.3f} + 0.050")
    else:
        if inc_s2_rmse is None:
            s2_reasons.append(f"incumbent_stage2_unavailable:{','.join(s2_compat_notes) or 'missing_metric'}")
        else:
            s2_boot_ci = _stage2_paired_group_bootstrap(cand_s2_metrics, inc_s2_ev)
            if s2_boot_ci.get("available"):
                hi95_s2 = float(s2_boot_ci["rmse_diff_ci95"][1])
                if hi95_s2 > 0.0:
                    s2_reasons.append(
                        f"stage2_block_bootstrap_upper_ci95 {hi95_s2:+.3f} > 0.000 "
                        f"(cand {cand_s2_rmse:.3f} vs incumbent {inc_s2_rmse:.3f})"
                    )
            elif float(cand_s2_rmse) > float(inc_s2_rmse) + 0.02:
                s2_reasons.append(f"stage2_refl_p30_rmse {cand_s2_rmse:.3f} > incumbent {inc_s2_rmse:.3f}")
            ref_bars = [
                float(x)
                for x in (persist_s2_rmse, advect_s2_rmse)
                if x is not None and math.isfinite(float(x))
            ]
            if ref_bars:
                s2_base_limit = min(STAGE2_BOOTSTRAP_MAX_RMSE, max(ref_bars) * STAGE2_BOOTSTRAP_PERSIST_FACTOR + STAGE2_BOOTSTRAP_PERSIST_MARGIN)
                if float(cand_s2_rmse) > s2_base_limit:
                    s2_reasons.append(
                        f"stage2_refl_p30_rmse {cand_s2_rmse:.3f} > baseline_limit {s2_base_limit:.3f} "
                        f"(advection {advect_s2_rmse}, persistence {persist_s2_rmse})"
                    )
            if (
                cand_s2_wet_rmse is not None
                and inc_s2_wet_rmse is not None
                and float(cand_s2_wet_rmse) > float(inc_s2_wet_rmse) + 0.15
            ):
                s2_reasons.append(f"stage2_wet_refl_p30_rmse {cand_s2_wet_rmse:.3f} > incumbent {inc_s2_wet_rmse:.3f} + 0.150")
            if cand_s2_csi_key is not None and cand_s2_csi is not None:
                inc_s2_blk = ((inc_s2_ev.get("refl_p30") or {}).get(cand_s2_csi_key)) or {}
                inc_s2_csi_v = inc_s2_blk.get("csi")
                if inc_s2_csi_v is not None and math.isfinite(float(inc_s2_csi_v)) and float(cand_s2_csi) < float(inc_s2_csi_v) - 0.01:
                    s2_reasons.append(f"stage2_{cand_s2_csi_key} {cand_s2_csi:.3f} < incumbent {float(inc_s2_csi_v):.3f} - 0.010")

    # ---- Independent Online Stage 2 Gate (Track B: radar + advection-residual)
    # Track B is an advection-residual model, so it must be <= both advection and persistence
    # RMSE (no added margin) on bootstrap and steady-state paths, and still beat any Track B incumbent.
    s2o_reasons: list[str] = []
    s2o_boot_ci: dict = {"available": False, "n_groups": len(eval_group_set)}
    s2o_boot_reason: str | None = None
    if has_online_cand and cand_s2_online_metrics is not None:
        if not has_inc_s2_online:
            s2o_boot_reason = "initial_stage2_online_bootstrap"
        else:
            s2o_boot_reason = _stage_bootstrap_reason("stage2_online")

        s2o_reasons.extend(
            stage2_online_baseline_reasons(cand_s2o_rmse, persist_s2o_rmse, advect_s2o_rmse)
        )

        if s2o_boot_reason is not None:
            if inc_s2o_rmse is not None and math.isfinite(float(inc_s2o_rmse)) and float(cand_s2o_rmse) > float(inc_s2o_rmse) + 0.05:
                s2o_reasons.append(f"stage2_online_refl_p30_rmse {cand_s2o_rmse:.3f} > incumbent {inc_s2o_rmse:.3f} + 0.050")
        else:
            if inc_s2o_rmse is None:
                s2o_reasons.append(f"incumbent_stage2_online_unavailable:{','.join(s2o_compat_notes) or 'missing_metric'}")
            else:
                s2o_boot_ci = _stage2_paired_group_bootstrap(cand_s2_online_metrics, inc_s2o_ev)
                if s2o_boot_ci.get("available"):
                    hi95_s2o = float(s2o_boot_ci["rmse_diff_ci95"][1])
                    if hi95_s2o > 0.0:
                        s2o_reasons.append(
                            f"stage2_online_block_bootstrap_upper_ci95 {hi95_s2o:+.3f} > 0.000 "
                            f"(cand {cand_s2o_rmse:.3f} vs incumbent {inc_s2o_rmse:.3f})"
                        )
                elif float(cand_s2o_rmse) > float(inc_s2o_rmse) + 0.02:
                    s2o_reasons.append(f"stage2_online_refl_p30_rmse {cand_s2o_rmse:.3f} > incumbent {inc_s2o_rmse:.3f}")
                if (
                    cand_s2o_wet_rmse is not None
                    and inc_s2o_wet_rmse is not None
                    and float(cand_s2o_wet_rmse) > float(inc_s2o_wet_rmse) + 0.15
                ):
                    s2o_reasons.append(
                        f"stage2_online_wet_refl_p30_rmse {cand_s2o_wet_rmse:.3f} > incumbent {inc_s2o_wet_rmse:.3f} + 0.150"
                    )
                if cand_s2o_csi_key is not None and cand_s2o_csi is not None:
                    inc_s2o_blk = ((inc_s2o_ev.get("refl_p30") or {}).get(cand_s2o_csi_key)) or {}
                    inc_s2o_csi_v = inc_s2o_blk.get("csi")
                    if inc_s2o_csi_v is not None and math.isfinite(float(inc_s2o_csi_v)) and float(cand_s2o_csi) < float(inc_s2o_csi_v) - 0.01:
                        s2o_reasons.append(
                            f"stage2_online_{cand_s2o_csi_key} {cand_s2o_csi:.3f} < incumbent {float(inc_s2o_csi_v):.3f} - 0.010"
                        )

    s1_gate_ok = len(s1_reasons) == 0
    s2_gate_ok = len(s2_reasons) == 0
    s2o_gate_ok = bool(has_online_cand and len(s2o_reasons) == 0)

    # Decoupled promotion: a winning stage promotes on its own whenever non-promoted required stages have loadable incumbents
    if s1_gate_ok and s2_gate_ok:
        stage1_promoted = True
        stage2_promoted = True
    elif s1_gate_ok and not s2_gate_ok:
        if inc_s2_loadable:
            stage1_promoted = True
            stage2_promoted = False
        else:
            stage1_promoted = False
            stage2_promoted = False
            compat_notes.append("stage1_passed_but_blocked_by_unloadable_incumbent_stage2")
    elif s2_gate_ok and not s1_gate_ok:
        if inc_s1_loadable:
            stage1_promoted = False
            stage2_promoted = True
        else:
            stage1_promoted = False
            stage2_promoted = False
            compat_notes.append("stage2_passed_but_blocked_by_unloadable_incumbent_stage1")
    else:
        stage1_promoted = False
        stage2_promoted = False

    can_hold_core_incumbents = active_info.get("source") == "current.json"
    stage2_online_promoted = bool(
        s2o_gate_ok
        and (stage1_promoted or inc_s1_loadable)
        and (stage2_promoted or inc_s2_loadable)
        and (stage1_promoted or stage2_promoted or can_hold_core_incumbents)
    )
    if s2o_gate_ok and not stage2_online_promoted and not can_hold_core_incumbents:
        compat_notes.append("stage2_online_passed_but_blocked_until_current_json_exists")

    promoted = bool(stage1_promoted or stage2_promoted or stage2_online_promoted)
    all_stages_promoted = bool(
        stage1_promoted
        and stage2_promoted
        and (stage2_online_promoted if has_online_cand else True)
    )
    any_bootstrap = (s1_boot_reason is not None) or (s2_boot_reason is not None)
    b_trig = s1_boot_reason or s2_boot_reason

    if stage1_promoted and stage2_promoted:
        reason = f"bootstrap_promoted:{b_trig}" if any_bootstrap else "passed_promotion_gate"
        if has_online_cand and not stage2_online_promoted and s2o_reasons:
            reason += f" (stage2_online_held_incumbent: {'; '.join(s2o_reasons)})"
    elif stage1_promoted and not stage2_promoted:
        prefix = f"bootstrap_promoted_stage1_only:{b_trig}" if any_bootstrap else "partial_promotion:stage1_only"
        if stage2_online_promoted:
            prefix += "+stage2_online"
        reason = f"{prefix} (stage2_held_incumbent: {'; '.join(s2_reasons)})"
    elif stage2_promoted and not stage1_promoted:
        prefix = f"bootstrap_promoted_stage2_only:{b_trig}" if any_bootstrap else "partial_promotion:stage2_only"
        if stage2_online_promoted:
            prefix += "+stage2_online"
        reason = f"{prefix} (stage1_held_incumbent: {'; '.join(s1_reasons)})"
    elif stage2_online_promoted:
        prefix = (
            f"bootstrap_promoted_stage2_online_only:{s2o_boot_reason}"
            if s2o_boot_reason is not None
            else "partial_promotion:stage2_online_only"
        )
        held_reasons = [*s1_reasons, *s2_reasons]
        reason = f"{prefix} (held_incumbents: {'; '.join(held_reasons)})"
    else:
        all_reasons = [*s1_reasons, *s2_reasons, *(s2o_reasons if has_online_cand else [])]
        if any_bootstrap:
            reason = f"rejected_bootstrap({b_trig}): " + "; ".join(all_reasons)
        elif any("_unavailable:" in r for r in all_reasons):
            why = ",".join(compat_notes) or "missing_incumbent_metric"
            reason = f"incumbent_comparison_unavailable_require_force_promote:{why}"
        else:
            reason = "rejected_regression: " + "; ".join(all_reasons)

    if any_bootstrap:
        compat_notes = [*compat_notes, f"incumbent_comparison_bypassed:{b_trig}"]

    return {
        "promoted": promoted,
        "stage1_promoted": stage1_promoted,
        "stage2_promoted": stage2_promoted,
        "stage2_online_promoted": stage2_online_promoted,
        "all_stages_promoted": all_stages_promoted,
        "stage1_gate_passed": s1_gate_ok,
        "stage2_gate_passed": s2_gate_ok,
        "stage2_online_gate_passed": s2o_gate_ok if has_online_cand else None,
        "stage1_rejection_reasons": s1_reasons,
        "stage2_rejection_reasons": s2_reasons,
        "stage2_online_rejection_reasons": s2o_reasons if has_online_cand else [],
        "reason": reason,
        "bootstrap_mode": any_bootstrap,
        "bootstrap_trigger": b_trig,
        "stage1_bootstrap_trigger": s1_boot_reason,
        "stage2_bootstrap_trigger": s2_boot_reason,
        "stage2_online_bootstrap_trigger": s2o_boot_reason,
        "incumbent_run_id": active_info.get("run_id"),
        "incumbent_stage1_run_id": active_info.get("stage1_run_id") or active_info.get("run_id"),
        "incumbent_stage2_run_id": active_info.get("stage2_run_id") or active_info.get("run_id"),
        "incumbent_stage2_online_run_id": active_info.get("stage2_online_run_id"),
        "incumbent_stage1_refl_rmse": inc_s1_rmse,
        "incumbent_stage1_wet_refl_rmse": inc_s1_wet_rmse,
        "incumbent_stage2_refl_p30_rmse": inc_s2_rmse,
        "incumbent_stage2_wet_refl_p30_rmse": inc_s2_wet_rmse,
        "incumbent_stage2_online_refl_p30_rmse": inc_s2o_rmse,
        "incumbent_stage2_online_wet_refl_p30_rmse": inc_s2o_wet_rmse,
        "stage2_bootstrap_rmse_limit": round(float(s2_boot_limit), 4),
        "stage1_block_bootstrap": s1_boot_ci,
        "stage2_block_bootstrap": s2_boot_ci,
        "stage2_online_block_bootstrap": s2o_boot_ci,
        "excluded_leaked_eval_groups": excluded_leaked_eval_groups,
        **base_metrics,
        "notes": compat_notes,
    }


def _ckpt_rel_str(base: Path, p: Path) -> str:
    try:
        return p.resolve().relative_to(base.resolve()).as_posix()
    except Exception:
        try:
            return p.relative_to(base).as_posix()
        except Exception:
            return str(p)


def _load_json_dict_safe(p: Path | None) -> dict | None:
    if not isinstance(p, Path) or not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _load_component_summary_for_merge(
    base: Path,
    comp_run_id: str | None,
    fallback_summary: dict | None,
) -> dict | None:
    if comp_run_id:
        doc = _load_json_dict_safe(base / "runs" / str(comp_run_id) / "summary.json")
        if doc is not None:
            return doc
    if fallback_summary is not None:
        return fallback_summary
    return _load_json_dict_safe(base / "legacy_pre_promotion_backup" / "latest_summary.json")


def build_merged_active_summary(
    candidate_summary: dict,
    *,
    ckpt_root: Path | None = None,
    promote_stage1: bool = True,
    promote_stage2: bool = True,
    promote_stage2_online: bool = False,
    s1_rid: str | None = None,
    s2_rid: str | None = None,
    s2o_rid: str | None = None,
    s2o_active: bool | None = None,
    prev_active_summary: dict | None = None,
    pointer: dict | None = None,
) -> dict:
    """Assemble `checkpoints/active_summary.json` so held incumbent stages keep their own metrics on partial promotion."""
    base = ckpt_root or CKPT
    merged = copy.deepcopy(candidate_summary)
    if pointer is not None and isinstance(merged.get("promotion"), dict):
        merged["promotion"] = {**merged["promotion"], "pointer": copy.deepcopy(pointer)}
    merged["active_component_run_ids"] = {
        "stage1": s1_rid,
        "stage2": s2_rid,
        "stage2_online": s2o_rid,
    }

    if not promote_stage1:
        inc_s1_doc = _load_component_summary_for_merge(base, s1_rid, prev_active_summary)
        if isinstance(inc_s1_doc, dict):
            if "stage1_lgbm" in inc_s1_doc:
                merged["stage1_lgbm"] = copy.deepcopy(inc_s1_doc["stage1_lgbm"])
            inc_bc = inc_s1_doc.get("best_checkpoints")
            if isinstance(merged.get("best_checkpoints"), dict) and isinstance(inc_bc, dict) and "stage1" in inc_bc:
                merged["best_checkpoints"]["stage1"] = copy.deepcopy(inc_bc["stage1"])
            inc_sc = inc_s1_doc.get("primary_scorecard")
            if isinstance(merged.get("primary_scorecard"), dict) and isinstance(inc_sc, dict):
                for sc_key in (
                    "spec",
                    "active_tier",
                    "active_probability_keys",
                    "primary_bss_vs_advection",
                    "primary_bss_vs_persistence",
                    "primary_mean_brier",
                    "prob_precip_site_60",
                    "site_25km_p30",
                    "site_25km_p60",
                    "site_5km_p30",
                ):
                    if sc_key in inc_sc:
                        merged["primary_scorecard"][sc_key] = copy.deepcopy(inc_sc[sc_key])

    has_s2_section = isinstance(candidate_summary.get("stage2_unet"), dict) or not promote_stage2
    cand_s2 = copy.deepcopy(candidate_summary.get("stage2_unet") or {})
    merged_s2 = copy.deepcopy(cand_s2)
    if not promote_stage2:
        inc_s2_doc = _load_component_summary_for_merge(base, s2_rid, prev_active_summary)
        if isinstance(inc_s2_doc, dict) and isinstance(inc_s2_doc.get("stage2_unet"), dict):
            merged_s2 = copy.deepcopy(inc_s2_doc["stage2_unet"])
            has_s2_section = True
            inc_bc = inc_s2_doc.get("best_checkpoints")
            if isinstance(merged.get("best_checkpoints"), dict):
                if isinstance(inc_bc, dict) and "stage2" in inc_bc:
                    merged["best_checkpoints"]["stage2"] = copy.deepcopy(inc_bc["stage2"])
                elif "best_checkpoint" in merged_s2:
                    merged["best_checkpoints"]["stage2"] = merged_s2.get("best_checkpoint")
            inc_sc = inc_s2_doc.get("primary_scorecard")
            if isinstance(merged.get("primary_scorecard"), dict) and isinstance(inc_sc, dict) and "stage2_experimental" in inc_sc:
                merged["primary_scorecard"]["stage2_experimental"] = copy.deepcopy(inc_sc["stage2_experimental"])

    online_is_active = (
        bool(s2o_active)
        if s2o_active is not None
        else bool(s2o_rid or (pointer or {}).get("stage2_online_best"))
    )
    if promote_stage2_online and online_is_active:
        for k in ("online_track", "online_params", "best_online_epoch", "best_online_checkpoint"):
            if k in cand_s2:
                merged_s2[k] = copy.deepcopy(cand_s2[k])
        if merged_s2:
            merged_s2["experimental"] = not bool((merged_s2.get("online_track") or {}).get("trained"))
        cand_sc = candidate_summary.get("primary_scorecard")
        if isinstance(merged.get("primary_scorecard"), dict) and isinstance(cand_sc, dict):
            merged["primary_scorecard"]["stage2_online"] = copy.deepcopy(cand_sc.get("stage2_online"))
        cand_bc = candidate_summary.get("best_checkpoints")
        if isinstance(merged.get("best_checkpoints"), dict) and isinstance(cand_bc, dict):
            merged["best_checkpoints"]["stage2_online"] = copy.deepcopy(cand_bc.get("stage2_online"))
    elif online_is_active:
        inc_s2o_doc = _load_component_summary_for_merge(base, s2o_rid, prev_active_summary)
        if isinstance(inc_s2o_doc, dict) and isinstance(inc_s2o_doc.get("stage2_unet"), dict):
            inc_s2o = inc_s2o_doc["stage2_unet"]
            for k in ("online_track", "online_params", "best_online_epoch", "best_online_checkpoint"):
                if k in inc_s2o:
                    merged_s2[k] = copy.deepcopy(inc_s2o[k])
            if merged_s2:
                merged_s2["experimental"] = not bool((merged_s2.get("online_track") or {}).get("trained"))
            inc_sc = inc_s2o_doc.get("primary_scorecard")
            if isinstance(merged.get("primary_scorecard"), dict) and isinstance(inc_sc, dict):
                merged["primary_scorecard"]["stage2_online"] = copy.deepcopy(inc_sc.get("stage2_online"))
            inc_bc = inc_s2o_doc.get("best_checkpoints")
            if isinstance(merged.get("best_checkpoints"), dict):
                if isinstance(inc_bc, dict) and "stage2_online" in inc_bc:
                    merged["best_checkpoints"]["stage2_online"] = copy.deepcopy(inc_bc["stage2_online"])
                else:
                    merged["best_checkpoints"]["stage2_online"] = inc_s2o.get("best_online_checkpoint")
    else:
        if merged_s2:
            merged_s2["best_online_checkpoint"] = None
            merged_s2["experimental"] = True
            if isinstance(merged_s2.get("online_track"), dict) and merged_s2["online_track"].get("trained"):
                merged_s2["online_track"] = {
                    "trained": False,
                    "track": "online_radar_residual",
                    "skipped_reason": "candidate_online_track_not_promoted",
                }
        if isinstance(merged.get("primary_scorecard"), dict) and "stage2_online" in merged["primary_scorecard"]:
            merged["primary_scorecard"]["stage2_online"] = None
        if isinstance(merged.get("best_checkpoints"), dict) and "stage2_online" in merged["best_checkpoints"]:
            merged["best_checkpoints"]["stage2_online"] = None

    if has_s2_section and ("stage2_unet" in merged or merged_s2):
        merged["stage2_unet"] = merged_s2
    return merged


def promote_staged_run(
    run_id: str,
    run_dir: Path,
    prev_run_id: str | None,
    *,
    promote_stage1: bool = True,
    promote_stage2: bool = True,
    promote_stage2_online: bool = False,
    active_before: dict | None = None,
    split_info: dict | None = None,
    summary_obj: dict | None = None,
    ckpt_root: Path | None = None,
) -> dict:
    """Atomically switch checkpoints/current.json FIRST (supporting decoupled Stage 1, Stage 2 offline, and Stage 2 online)."""
    base = ckpt_root or CKPT
    ptr_path = base / "current.json"
    active_summ_path = base / "active_summary.json"
    s1_src = run_dir / "stage1_lgbm"
    s2_src = run_dir / "stage2_unet"
    s1_legacy = base / "stage1_lgbm"
    s2_legacy = base / "stage2_unet"
    sp = split_info or {}
    prev_act = active_before if active_before is not None else resolve_active_checkpoints(base)
    prev_active_summary = _load_json_dict_safe(active_summ_path)
    if prev_active_summary is None and prev_act.get("source") == "legacy":
        prev_active_summary = _load_json_dict_safe(base / "latest_summary.json")
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    tw_mod = sys.modules.get("train_weather")
    be_copy = getattr(tw_mod, "_best_effort_atomic_copy", _best_effort_atomic_copy) if tw_mod is not None else _best_effort_atomic_copy

    # Preserve pre-current.json legacy weights on first bootstrap promotion so rollback never loses them.
    # Require an explicit `_backup_complete.json` marker so an interrupted partial copy is retried cleanly,
    # while preserving complete pre-PR-#7 backups by backfilling the marker rather than overwriting them.
    legacy_backup_rel: str | None = prev_act.get("legacy_backup_dir")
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
                        "completed_utc": now_iso,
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
                                err = be_copy(lf, dst_sub / lf.name)
                                if err:
                                    backup_errors.append(f"{sub_name}/{err}")
                                else:
                                    copied_files.append(f"{sub_name}/{lf.name}")
                if (base / "latest_summary.json").is_file():
                    err = be_copy(base / "latest_summary.json", backup_dir / "latest_summary.json")
                    if err:
                        backup_errors.append(f"summary/{err}")
                    else:
                        copied_files.append("latest_summary.json")
                if not backup_errors and copied_files:
                    atomic_write_json(
                        backup_marker,
                        {
                            "completed_utc": now_iso,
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

    new_tr = list(sp.get("train_groups") or [])
    new_va = list(sp.get("val_groups") or [])
    new_bm = list(sp.get("benchmark_groups") or [])

    prev_s1_rid = prev_act.get("stage1_run_id") or prev_act.get("run_id")
    prev_s2_rid = prev_act.get("stage2_run_id") or prev_act.get("run_id")
    prev_s2o_rid = prev_act.get("stage2_online_run_id")

    if promote_stage1:
        s1_rel = f"runs/{run_id}/stage1_lgbm"
        s1_rid = run_id
        s1_prev_rid = prev_s1_rid if prev_s1_rid != run_id else None
        s1_p_utc = now_iso
        s1_tr, s1_va, s1_bm = new_tr, new_va, new_bm
    else:
        inc_s1_p = prev_act.get("stage1_dir")
        if prev_act.get("source") == "legacy" and legacy_backup_rel and (base / legacy_backup_rel / "stage1_lgbm").is_dir():
            s1_rel = f"{legacy_backup_rel}/stage1_lgbm"
        elif isinstance(inc_s1_p, Path):
            s1_rel = _ckpt_rel_str(base, inc_s1_p)
        else:
            s1_rel = "stage1_lgbm"
        s1_rid = prev_s1_rid
        s1_prev_rid = prev_act.get("previous_stage1_run_id")
        s1_p_utc = prev_act.get("stage1_promoted_utc")
        s1_tr = list(prev_act.get("stage1_train_groups") or prev_act.get("train_groups") or [])
        s1_va = list(prev_act.get("stage1_val_groups") or prev_act.get("val_groups") or [])
        s1_bm = list(prev_act.get("stage1_benchmark_groups") or prev_act.get("benchmark_groups") or [])

    if promote_stage2:
        s2_rel = f"runs/{run_id}/stage2_unet/best.pt"
        s2_rid = run_id
        s2_prev_rid = prev_s2_rid if prev_s2_rid != run_id else None
        s2_p_utc = now_iso
        s2_tr, s2_va, s2_bm = new_tr, new_va, new_bm
    else:
        inc_s2_p = prev_act.get("stage2_best")
        if prev_act.get("source") == "legacy" and legacy_backup_rel and (base / legacy_backup_rel / "stage2_unet" / "best.pt").is_file():
            s2_rel = f"{legacy_backup_rel}/stage2_unet/best.pt"
        elif isinstance(inc_s2_p, Path):
            s2_rel = _ckpt_rel_str(base, inc_s2_p)
        else:
            s2_rel = "stage2_unet/best.pt"
        s2_rid = prev_s2_rid
        s2_prev_rid = prev_act.get("previous_stage2_run_id")
        s2_p_utc = prev_act.get("stage2_promoted_utc")
        s2_tr = list(prev_act.get("stage2_train_groups") or prev_act.get("train_groups") or [])
        s2_va = list(prev_act.get("stage2_val_groups") or prev_act.get("val_groups") or [])
        s2_bm = list(prev_act.get("stage2_benchmark_groups") or prev_act.get("benchmark_groups") or [])

    s2o_rel: str | None = None
    s2o_rid: str | None = None
    s2o_prev_rid: str | None = None
    s2o_p_utc: str | None = None
    s2o_tr: list[str] = []
    s2o_va: list[str] = []
    s2o_bm: list[str] = []
    s2o_promoted_effective = bool(promote_stage2_online and (s2_src / "best_online.pt").is_file())
    if s2o_promoted_effective:
        s2o_rel = f"runs/{run_id}/stage2_unet/best_online.pt"
        s2o_rid = run_id
        s2o_prev_rid = prev_s2o_rid if prev_s2o_rid != run_id else None
        s2o_p_utc = now_iso
        s2o_tr, s2o_va, s2o_bm = new_tr, new_va, new_bm
    else:
        inc_s2o_p = prev_act.get("stage2_online_best")
        if prev_act.get("source") == "legacy" and legacy_backup_rel and (base / legacy_backup_rel / "stage2_unet" / "best_online.pt").is_file():
            s2o_rel = f"{legacy_backup_rel}/stage2_unet/best_online.pt"
        elif isinstance(inc_s2o_p, Path) and inc_s2o_p.is_file():
            s2o_rel = _ckpt_rel_str(base, inc_s2o_p)
        if s2o_rel is not None:
            s2o_rid = prev_s2o_rid
            s2o_prev_rid = prev_act.get("previous_stage2_online_run_id")
            s2o_p_utc = prev_act.get("stage2_online_promoted_utc")
            s2o_tr = list(prev_act.get("stage2_online_train_groups") or [])
            s2o_va = list(prev_act.get("stage2_online_val_groups") or [])
            s2o_bm = list(prev_act.get("stage2_online_benchmark_groups") or [])

    ptr = {
        "run_id": run_id,
        "previous_run_id": prev_run_id if prev_run_id != run_id else None,
        "promoted_utc": now_iso,
        "stage1_run_id": s1_rid,
        "previous_stage1_run_id": s1_prev_rid,
        "stage1_promoted_utc": s1_p_utc,
        "stage2_run_id": s2_rid,
        "previous_stage2_run_id": s2_prev_rid,
        "stage2_promoted_utc": s2_p_utc,
        "stage1_dir": s1_rel,
        "stage2_best": s2_rel,
        "summary": f"runs/{run_id}/summary.json",
        "train_groups": new_tr,
        "val_groups": new_va,
        "benchmark_groups": new_bm,
        "stage1_train_groups": s1_tr,
        "stage1_val_groups": s1_va,
        "stage1_benchmark_groups": s1_bm,
        "stage2_train_groups": s2_tr,
        "stage2_val_groups": s2_va,
        "stage2_benchmark_groups": s2_bm,
    }
    if s2o_rel is not None:
        ptr["stage2_online_best"] = s2o_rel
        ptr["stage2_online_run_id"] = s2o_rid
        ptr["previous_stage2_online_run_id"] = s2o_prev_rid
        ptr["stage2_online_promoted_utc"] = s2o_p_utc
        ptr["stage2_online_train_groups"] = s2o_tr
        ptr["stage2_online_val_groups"] = s2o_va
        ptr["stage2_online_benchmark_groups"] = s2o_bm
    if legacy_backup_rel:
        ptr["legacy_backup_dir"] = legacy_backup_rel

    cand_summary_doc = summary_obj if summary_obj is not None else _load_json_dict_safe(run_dir / "summary.json")
    if summary_obj is not None:
        cand_to_write = dict(summary_obj)
        if isinstance(cand_to_write.get("promotion"), dict):
            cand_to_write["promotion"] = {**cand_to_write["promotion"], "pointer": ptr}
        atomic_write_json(run_dir / "summary.json", cand_to_write, default=float)

    # 1. Flip current.json and component-merged active_summary.json FIRST (staged run_dir is already complete and immutable)
    atomic_write_json(ptr_path, ptr)
    if cand_summary_doc is not None:
        merged_active = build_merged_active_summary(
            cand_summary_doc,
            ckpt_root=base,
            promote_stage1=promote_stage1,
            promote_stage2=promote_stage2,
            promote_stage2_online=s2o_promoted_effective,
            s1_rid=s1_rid,
            s2_rid=s2_rid,
            s2o_rid=s2o_rid,
            s2o_active=(s2o_rel is not None),
            prev_active_summary=prev_active_summary,
            pointer=ptr,
        )
        atomic_write_json(active_summ_path, merged_active, default=float)
    elif (run_dir / "summary.json").is_file():
        be_copy(run_dir / "summary.json", active_summ_path)

    # 2. Mirror ONLY promoted stage(s) into legacy compatibility directories best-effort (boosters before schema_meta.json)
    mirror_warnings: list[str] = []
    if promote_stage1 and s1_src.is_dir():
        s1_legacy.mkdir(parents=True, exist_ok=True)
        txt_files = sorted(f for f in s1_src.iterdir() if f.is_file() and f.suffix == ".txt")
        other_files = sorted(
            (f for f in s1_src.iterdir() if f.is_file() and f.suffix != ".txt"),
            key=lambda p: (p.name == "feature_columns.json", p.name == "schema_meta.json", p.name),
        )
        for f in [*txt_files, *other_files]:
            err = be_copy(f, s1_legacy / f.name)
            if err:
                mirror_warnings.append(f"stage1_lgbm/{err}")
        expected_txt = {f.name for f in txt_files}
        for old_txt in s1_legacy.glob("*.txt"):
            if old_txt.name not in expected_txt:
                try:
                    old_txt.unlink(missing_ok=True)
                except OSError:
                    pass
    if promote_stage2 and s2_src.is_dir():
        s2_legacy.mkdir(parents=True, exist_ok=True)
        for name in ("best.pt", "best_offline.pt", "last.pt", "latest_metrics.json", "val_sample.png"):
            src_f = s2_src / name
            if src_f.is_file():
                err = be_copy(src_f, s2_legacy / name)
                if err:
                    mirror_warnings.append(f"stage2_unet/{err}")
    if promote_stage2_online and s2_src.is_dir():
        s2_legacy.mkdir(parents=True, exist_ok=True)
        for name in ("best_online.pt", "last_online.pt", "latest_metrics.json"):
            src_f = s2_src / name
            if src_f.is_file():
                err = be_copy(src_f, s2_legacy / name)
                if err:
                    mirror_warnings.append(f"stage2_unet/{err}")
    if mirror_warnings:
        log(f"WARNING: legacy checkpoint mirror had lock/copy warnings (current.json is active): {mirror_warnings}")
        ptr["mirror_warnings"] = mirror_warnings
        atomic_write_json(ptr_path, ptr)
        if cand_summary_doc is not None:
            merged_active = build_merged_active_summary(
                cand_summary_doc,
                ckpt_root=base,
                promote_stage1=promote_stage1,
                promote_stage2=promote_stage2,
                promote_stage2_online=s2o_promoted_effective,
                s1_rid=s1_rid,
                s2_rid=s2_rid,
                s2o_rid=s2o_rid,
                s2o_active=(s2o_rel is not None),
                prev_active_summary=prev_active_summary,
                pointer=ptr,
            )
            atomic_write_json(active_summ_path, merged_active, default=float)
    return ptr


def prune_run_dirs(ckpt_root: Path, keep_full: int = 5, keep_smoke: int = 2) -> list[str]:
    """Prune old checkpoints/runs/* directories while NEVER deleting active or rollback targets for ANY stage."""
    runs_root = ckpt_root / "runs"
    if not runs_root.is_dir():
        return []
    protected: set[str] = set()
    ptr_file = ckpt_root / "current.json"
    if ptr_file.is_file():
        try:
            ptr = json.loads(ptr_file.read_text(encoding="utf-8"))
        except Exception as exc:
            log(f"WARNING: prune_run_dirs aborted; failed reading {ptr_file}: {type(exc).__name__}: {exc}")
            return []
        if not isinstance(ptr, dict):
            log(f"WARNING: prune_run_dirs aborted; {ptr_file} is not a JSON object")
            return []
        for k in (
            "run_id",
            "previous_run_id",
            "stage1_run_id",
            "previous_stage1_run_id",
            "stage2_run_id",
            "previous_stage2_run_id",
            "stage2_online_run_id",
            "previous_stage2_online_run_id",
        ):
            if ptr.get(k):
                protected.add(str(ptr[k]))
        for pk in ("stage1_dir", "stage2_best", "stage2_online_best", "summary"):
            pval = ptr.get(pk)
            if isinstance(pval, str):
                parts = Path(pval.replace("\\", "/")).parts
                if len(parts) >= 2 and parts[0] == "runs":
                    protected.add(parts[1])
        if not protected:
            log(f"WARNING: prune_run_dirs aborted; {ptr_file} yielded no protected run IDs")
            return []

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


def check_retrain_needed(
    root: Path,
    ckpt_root: Path | None = None,
    *,
    now_utc: dt.datetime | None = None,
) -> dict:
    """Fast pre-LM-Studio-unload retrain gate (`R6`): weekly max age, new storm event, or >=N new wet live samples."""
    base_ckpt = ckpt_root or CKPT
    ref_now = now_utc or dt.datetime.now(dt.timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=dt.timezone.utc)

    mode = cfg.RETRAIN_TRIGGER_MODE
    if mode == "always":
        return {"needed": True, "mode": mode, "reasons": ["trigger_mode_always"]}

    active = resolve_active_checkpoints(base_ckpt)
    s1_ok = active["stage1_dir"].is_dir() and (active["stage1_dir"] / "feature_columns.json").is_file()
    s2_ok = active["stage2_best"].is_file()
    if not s1_ok or not s2_ok:
        return {"needed": True, "mode": mode, "reasons": ["no_active_checkpoints"]}

    ref_summary = None
    for cand_p in (base_ckpt / "latest_summary.json", active.get("summary_path")):
        if isinstance(cand_p, Path) and cand_p.is_file():
            try:
                doc = json.loads(cand_p.read_text(encoding="utf-8"))
                reason_s = str(((doc.get("promotion") or {}).get("reason")) or "")
                if not doc.get("smoke_test") and not reason_s.startswith("sanity_failed") and doc.get("timestamp_utc"):
                    ref_summary = doc
                    break
            except Exception:
                continue

    if ref_summary is None:
        return {"needed": True, "mode": mode, "reasons": ["no_prior_training_summary"]}

    try:
        last_dt = dt.datetime.fromisoformat(str(ref_summary["timestamp_utc"]).replace("Z", "+00:00"))
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=dt.timezone.utc)
    except Exception:
        return {"needed": True, "mode": mode, "reasons": ["unparseable_summary_timestamp"]}

    age_days = max(0.0, (ref_now - last_dt).total_seconds() / 86400.0)
    reasons: list[str] = []
    if age_days >= float(cfg.RETRAIN_MAX_DAYS):
        reasons.append(f"max_age_exceeded:{age_days:.2f}d>={cfg.RETRAIN_MAX_DAYS:g}d")

    groups = discover(root)
    prev_groups = ref_summary.get("groups") or {}
    prev_hist = {k for k, v in prev_groups.items() if isinstance(v, dict) and v.get("kind") == "historical"}
    curr_hist = {g.name for g in groups if g.kind == "historical" and len(g.goes) >= 4 and len(g.radar) >= 1}
    new_hist = sorted(curr_hist - prev_hist)
    if cfg.RETRAIN_ON_NEW_HIST_EVENT and new_hist:
        reasons.append(f"new_historical_events:{len(new_hist)}")

    # Count new wet paired live samples added strictly after last_dt (reads only post-last_dt live MRMS slots)
    cutoff_naive = last_dt.astimezone(dt.timezone.utc).replace(tzinfo=None)
    new_wet_samples = 0
    for g in groups:
        if g.kind != "live":
            continue
        for slot_t, rpath in sorted(g.radar.items()):
            if slot_t <= cutoff_naive:
                continue
            if not all((slot_t - dt.timedelta(minutes=30) + dt.timedelta(minutes=o)) in g.goes for o in HIST_OFFSETS):
                # Check either as target (+30m) or as t0 with valid 4-frame GOES sequence
                if not all((slot_t + dt.timedelta(minutes=o)) in g.goes for o in HIST_OFFSETS):
                    continue
            try:
                r = cached_radar(rpath, g.radar_src)
                if is_site_radar_valid(r) and float(r.get("site_refl_max", 0.0)) >= WET_DBZ_THRESHOLD:
                    new_wet_samples += 1
            except Exception:
                continue

    if new_wet_samples >= int(cfg.RETRAIN_MIN_NEW_WET_SAMPLES):
        reasons.append(f"new_wet_samples:{new_wet_samples}>={cfg.RETRAIN_MIN_NEW_WET_SAMPLES}")

    return {
        "needed": len(reasons) > 0,
        "mode": mode,
        "reasons": reasons,
        "reference_run_id": ref_summary.get("run_id"),
        "reference_timestamp_utc": ref_summary.get("timestamp_utc"),
        "age_days": round(age_days, 3),
        "max_days": float(cfg.RETRAIN_MAX_DAYS),
        "new_historical_events": new_hist,
        "new_wet_samples": new_wet_samples,
        "min_new_wet_samples": int(cfg.RETRAIN_MIN_NEW_WET_SAMPLES),
    }


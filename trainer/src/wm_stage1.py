"""Stage 1 LightGBM residual/direct regressors, calibrated exceedance classifiers, and evaluation (`Wave 3` `R12`)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from wm_data import (
    REFL_MAX_CLIP,
    STAGE1_MULTISCALE_TARGETS,
    STAGE1_PROB_SPECS,
    STAGE1_TARGETS,
    TRAIN_RADAR_LAG10_PROB,
    WET_DBZ_THRESHOLD,
    atomic_lgb_save,
    atomic_write_json,
    log,
    touch_train_lock,
)
from wm_features import (
    STAGE1_DIRECT_FEATURE_COLUMNS,
    STAGE1_FEATURE_COLUMNS,
    featurize_samples,
    prepare_df_for_stage1_bundle,
    stage1_schema_hash,
)

# ---------------------------------------------------------------- shared Stage 1 model bundle
def apply_platt_calibration(raw_prob: np.ndarray, cal: dict | None) -> np.ndarray:
    """Apply JSON-serialized Platt scaling in logit space (identity when cal is absent)."""
    p = np.clip(np.asarray(raw_prob, dtype=float), 0.0, 1.0)
    if not cal:
        return p
    a = float(cal.get("a", 1.0))
    b = float(cal.get("b", 0.0))
    if abs(a - 1.0) < 1e-9 and abs(b) < 1e-9:
        return p
    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    logit = np.log(pc / (1.0 - pc))
    z = np.clip(a * logit + b, -40.0, 40.0)
    return np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0)


def load_stage1_bundle(s1_dir: Path) -> dict:
    """Load Stage 1 regressors, multi-scale regressors, direct fallbacks, exceedance classifiers, and schema metadata."""
    import lightgbm as lgb

    fc_path = s1_dir / "feature_columns.json"
    feat_cols = json.loads(fc_path.read_text(encoding="utf-8"))
    meta_path = s1_dir / "schema_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    dfc_path = s1_dir / "direct_feature_columns.json"
    direct_feat_cols = (
        json.loads(dfc_path.read_text(encoding="utf-8"))
        if dfc_path.is_file()
        else meta.get("direct_feature_columns", [])
    )
    models = {}
    direct_models = {}
    multiscale_models = {}
    direct_multiscale_models = {}
    prob_models = {}
    direct_prob_models = {}
    for tgt in STAGE1_TARGETS:
        p = s1_dir / f"{tgt}.txt"
        if p.is_file():
            models[tgt] = lgb.Booster(model_file=str(p))
        dp = s1_dir / f"direct_{tgt}.txt"
        if dp.is_file():
            direct_models[tgt] = lgb.Booster(model_file=str(dp))
    for tgt in STAGE1_MULTISCALE_TARGETS:
        p = s1_dir / f"{tgt}.txt"
        if p.is_file():
            multiscale_models[tgt] = lgb.Booster(model_file=str(p))
        dp = s1_dir / f"direct_{tgt}.txt"
        if dp.is_file():
            direct_multiscale_models[tgt] = lgb.Booster(model_file=str(dp))
    for pname, _tgt, _thr in STAGE1_PROB_SPECS:
        pp = s1_dir / f"{pname}.txt"
        if pp.is_file():
            prob_models[pname] = lgb.Booster(model_file=str(pp))
        dpp = s1_dir / f"direct_{pname}.txt"
        if dpp.is_file():
            direct_prob_models[pname] = lgb.Booster(model_file=str(dpp))
    return {
        "dir": s1_dir,
        "feat_cols": feat_cols,
        "direct_feat_cols": direct_feat_cols,
        "schema_hash": meta.get("schema_hash"),
        "target_mode": meta.get("target_mode", "direct"),
        "prob_thresholds": meta.get("prob_thresholds", {}),
        "prob_calibrators": meta.get("prob_calibrators", {}),
        "direct_prob_thresholds": meta.get("direct_prob_thresholds", {}),
        "direct_prob_calibrators": meta.get("direct_prob_calibrators", {}),
        "models": models,
        "direct_models": direct_models,
        "multiscale_models": multiscale_models,
        "direct_multiscale_models": direct_multiscale_models,
        "prob_models": prob_models,
        "direct_prob_models": direct_prob_models,
        "meta": meta,
    }


def check_stage1_schema(bundle: dict, available_columns) -> list[str]:
    """Return any required feature columns missing from available_columns (empty list == valid)."""
    avail = set(available_columns)
    absent = [c for c in bundle["feat_cols"] if c not in avail]
    for c in bundle.get("direct_feat_cols") or []:
        if c not in avail and c not in absent:
            absent.append(c)
    expected_hash = bundle.get("schema_hash")
    if expected_hash and stage1_schema_hash(bundle["feat_cols"]) != expected_hash:
        absent.append("__schema_hash_mismatch__")
    return absent


def _persist_series_for_target(df, tgt: str) -> np.ndarray:
    if "5km" in tgt:
        for col in ("_persist_refl_5km_t0", "radar_ring_0_25km_max_t0", "radar_site_max_t0"):
            if col in df.columns:
                return df[col].to_numpy(dtype=float)
        return np.full(len(df), np.nan)
    if "25km" in tgt:
        for col in ("_persist_refl_25km_t0", "radar_ring_0_25km_max_t0", "radar_site_max_t0"):
            if col in df.columns:
                return df[col].to_numpy(dtype=float)
        return np.full(len(df), np.nan)
    if "refl" in tgt:
        return df["radar_site_max_t0"].to_numpy(dtype=float) if "radar_site_max_t0" in df.columns else np.full(len(df), np.nan)
    for col in ("radar_site_prate_max_t0", "_persist_prate_t0"):
        if col in df.columns:
            return df[col].to_numpy(dtype=float)
    return np.full(len(df), np.nan)


def _advect_series_for_target(df, tgt: str) -> np.ndarray:
    suffix = tgt[2:] if tgt.startswith("y_") else tgt
    cands = [f"_advect_{suffix}", f"radar_advect_site_{suffix}"]
    if suffix == "refl_5km_max60":
        cands.extend(["_advect_refl_5km_60", "radar_advect_site_refl_60"])
    elif suffix.startswith(("refl_5km_", "refl_25km_")):
        lead_part = suffix.rsplit("_", 1)[-1]
        cands.append(f"radar_advect_site_refl_{lead_part}")
    for col in cands:
        if col in df.columns:
            return df[col].to_numpy(dtype=float)
    return np.full(len(df), np.nan)


def _stage1_anchor_series(df, tgt: str, target_mode: str) -> np.ndarray:
    """Resolve the Stage 1 residual anchor series ('advection_residual' falls back to persistence when advection is NaN)."""
    p0 = _persist_series_for_target(df, tgt)
    if target_mode == "advection_residual":
        adv_s = _advect_series_for_target(df, tgt)
        return np.where(np.isfinite(adv_s), adv_s, p0)
    return p0


def _predict_stage1_reg_map(
    df_prep,
    X,
    Xd,
    tmode: str,
    model_map: dict,
    direct_map: dict,
) -> dict[str, np.ndarray]:
    preds: dict[str, np.ndarray] = {}
    for tgt, booster in model_map.items():
        raw = np.asarray(booster.predict(X), dtype=float)
        if tmode in ("residual", "advection_residual"):
            anchor = _stage1_anchor_series(df_prep, tgt, tmode)
            out = anchor + raw
            miss = ~np.isfinite(anchor)
            if miss.any():
                if tgt in direct_map and Xd is not None:
                    out[miss] = np.asarray(direct_map[tgt].predict(Xd.loc[miss]), dtype=float)
                else:
                    out[miss] = np.nan
        else:
            out = raw
        hi = REFL_MAX_CLIP if "refl" in tgt else None
        preds[tgt] = np.clip(out, 0.0, hi)
    return preds


def predict_stage1_df(bundle: dict, df) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Predict canonical 4-key Stage 1 clipped targets (and all calibrated exceedance probabilities) for a DataFrame."""
    df_prep = prepare_df_for_stage1_bundle(bundle, df)
    absent = check_stage1_schema(bundle, df_prep.columns)
    if absent:
        raise ValueError(f"Stage 1 feature schema mismatch; absent columns: {absent}")
    if len(df_prep) == 0:
        return {k: np.empty(0, dtype=float) for k in bundle["models"]}, {k: np.empty(0, dtype=float) for k in bundle["prob_models"]}
    X = df_prep.reindex(columns=bundle["feat_cols"]).astype(float)
    Xd = df_prep.reindex(columns=bundle["direct_feat_cols"]).astype(float) if bundle["direct_feat_cols"] else None
    tmode = bundle.get("target_mode", "direct")
    preds = _predict_stage1_reg_map(df_prep, X, Xd, tmode, bundle.get("models") or {}, bundle.get("direct_models") or {})

    probs: dict[str, np.ndarray] = {}
    calibrators = bundle.get("prob_calibrators") or {}
    direct_prob_models = bundle.get("direct_prob_models") or {}
    direct_calibrators = bundle.get("direct_prob_calibrators") or {}
    prob_tgt_map = {pname: tgt for pname, tgt, _thr in STAGE1_PROB_SPECS}
    for pname, pbooster in bundle["prob_models"].items():
        ptgt = prob_tgt_map.get(pname)
        if ptgt is not None:
            anchor = (
                _stage1_anchor_series(df_prep, ptgt, tmode)
                if tmode in ("residual", "advection_residual")
                else _persist_series_for_target(df_prep, ptgt)
            )
            miss = ~np.isfinite(anchor)
        else:
            miss = np.zeros(len(df_prep), dtype=bool)
        if miss.any() and pname in direct_prob_models and Xd is not None:
            p_out = np.empty(len(df_prep), dtype=float)
            have = ~miss
            if have.any():
                raw_have = np.asarray(pbooster.predict(X.loc[have]), dtype=float)
                p_out[have] = apply_platt_calibration(raw_have, calibrators.get(pname))
            raw_miss = np.asarray(direct_prob_models[pname].predict(Xd.loc[miss]), dtype=float)
            p_out[miss] = apply_platt_calibration(raw_miss, direct_calibrators.get(pname))
            probs[pname] = p_out
        else:
            raw_p = np.asarray(pbooster.predict(X), dtype=float)
            probs[pname] = apply_platt_calibration(raw_p, calibrators.get(pname))
    return preds, probs


def predict_stage1_multiscale_df(bundle: dict, df) -> dict[str, np.ndarray]:
    """Predict Wave 2b (R5) hyperlocal 5 km & 25 km Stage 1 targets without altering canonical 4-key `stage1` output."""
    ms_models = bundle.get("multiscale_models") or {}
    if not ms_models:
        return {}
    df_prep = prepare_df_for_stage1_bundle(bundle, df)
    absent = check_stage1_schema(bundle, df_prep.columns)
    if absent:
        raise ValueError(f"Stage 1 feature schema mismatch; absent columns: {absent}")
    if len(df_prep) == 0:
        return {k: np.empty(0, dtype=float) for k in ms_models}
    X = df_prep.reindex(columns=bundle["feat_cols"]).astype(float)
    Xd = df_prep.reindex(columns=bundle["direct_feat_cols"]).astype(float) if bundle["direct_feat_cols"] else None
    tmode = bundle.get("target_mode", "direct")
    return _predict_stage1_reg_map(df_prep, X, Xd, tmode, ms_models, bundle.get("direct_multiscale_models") or {})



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


def wet_mask(y: np.ndarray, persist: np.ndarray | None = None, thr: float = WET_DBZ_THRESHOLD) -> np.ndarray:
    """Cases where actual or persistence reaches >= thr dBZ."""
    w = np.isfinite(y) & (y >= thr)
    if persist is not None:
        w = w | (np.isfinite(persist) & (persist >= thr))
    return w


def full_refl_eval(
    y: np.ndarray,
    pred: np.ndarray,
    persist: np.ndarray | None = None,
    advect: np.ndarray | None = None,
) -> dict:
    """Overall + wet-only regression and CSI metrics with matching persistence and advection baselines."""
    res = reg_metrics(y, pred)
    res["csi35"] = csi(y, pred, 35.0)
    res["csi20"] = csi(y, pred, 20.0)
    wm = wet_mask(y, persist, WET_DBZ_THRESHOLD)
    if wm.any():
        wo = reg_metrics(y[wm], pred[wm])
        wo["csi35"] = csi(y[wm], pred[wm], 35.0)
        wo["csi20"] = csi(y[wm], pred[wm], 20.0)
        res["wet_only"] = wo
    else:
        res["wet_only"] = {"n": 0}
    if persist is not None and np.isfinite(persist).any():
        pb = reg_metrics(y, persist)
        pb["csi35"] = csi(y, persist, 35.0)
        pb["csi20"] = csi(y, persist, 20.0)
        if wm.any() and np.isfinite(persist[wm]).any():
            pwo = reg_metrics(y[wm], persist[wm])
            pwo["csi35"] = csi(y[wm], persist[wm], 35.0)
            pwo["csi20"] = csi(y[wm], persist[wm], 20.0)
            pb["wet_only"] = pwo
        else:
            pb["wet_only"] = {"n": 0}
        res["persistence_baseline"] = pb
    if advect is not None and np.isfinite(advect).any():
        ab = reg_metrics(y, advect)
        ab["csi35"] = csi(y, advect, 35.0)
        ab["csi20"] = csi(y, advect, 20.0)
        if wm.any() and np.isfinite(advect[wm]).any():
            awo = reg_metrics(y[wm], advect[wm])
            awo["csi35"] = csi(y[wm], advect[wm], 35.0)
            awo["csi20"] = csi(y[wm], advect[wm], 20.0)
            ab["wet_only"] = awo
        else:
            ab["wet_only"] = {"n": 0}
        res["advection_baseline"] = ab
    return res


def prob_metrics(
    y_true_bin: np.ndarray,
    prob: np.ndarray,
    thr: float | np.ndarray = 0.5,
    persist_bin: np.ndarray | None = None,
    advect_bin: np.ndarray | None = None,
    *,
    primary_thr: float | None = None,
    direct_thr: float | None = None,
    direct_fallback_rows: int | None = None,
) -> dict:
    m = np.isfinite(y_true_bin) & np.isfinite(prob)
    if m.sum() == 0:
        return {"n": 0}
    yb = y_true_bin[m].astype(bool)
    pb = prob[m].astype(float)
    yf = yb.astype(float)
    brier = float(np.mean((pb - yf) ** 2))
    obs_freq = float(np.mean(yf))
    clim_brier = float(obs_freq * (1.0 - obs_freq))
    if isinstance(thr, np.ndarray) and thr.shape == y_true_bin.shape:
        po = pb >= thr[m]
        rep_thr = float(primary_thr) if primary_thr is not None else float(np.mean(thr[m]))
    else:
        rep_thr = float(thr)
        po = pb >= rep_thr
    hits = int(np.sum(yb & po)); miss = int(np.sum(yb & ~po)); fa = int(np.sum(~yb & po))
    denom = hits + miss + fa
    res = {
        "n": int(m.sum()),
        "positives": int(yb.sum()),
        "observed_freq": round(obs_freq, 4),
        "mean_pred_prob": round(float(np.mean(pb)), 4),
        "prob_threshold": round(rep_thr, 3),
        "brier": brier,
        "climatology_brier": clim_brier,
        "hits": hits,
        "misses": miss,
        "false_alarms": fa,
        "csi": float(hits / denom) if denom else None,
        "pod": float(hits / (hits + miss)) if (hits + miss) else None,
        "far": float(fa / (hits + fa)) if (hits + fa) else None,
    }
    if direct_thr is not None:
        res["direct_prob_threshold"] = round(float(direct_thr), 3)
    if direct_fallback_rows is not None:
        res["direct_fallback_rows"] = int(direct_fallback_rows)
    if clim_brier > 1e-12:
        res["brier_skill_vs_climatology"] = float(1.0 - brier / clim_brier)
    if persist_bin is not None:
        pm = persist_bin[m]
        fin_p = np.isfinite(pm)
        if fin_p.any():
            p_brier = float(np.mean((pm[fin_p].astype(float) - yf[fin_p]) ** 2))
            m_on_p = float(np.mean((pb[fin_p] - yf[fin_p]) ** 2))
            res["persistence_brier"] = p_brier
            res["brier_skill_vs_persistence"] = float(1.0 - m_on_p / p_brier) if p_brier > 1e-12 else None
    if advect_bin is not None:
        am = advect_bin[m]
        fin_a = np.isfinite(am)
        if fin_a.any():
            a_brier = float(np.mean((am[fin_a].astype(float) - yf[fin_a]) ** 2))
            m_on_a = float(np.mean((pb[fin_a] - yf[fin_a]) ** 2))
            res["advection_brier"] = a_brier
            res["brier_skill_vs_advection"] = float(1.0 - m_on_a / a_brier) if a_brier > 1e-12 else None
    return res


def best_prob_threshold(y_true_bin: np.ndarray, prob: np.ndarray) -> float:
    m = np.isfinite(y_true_bin) & np.isfinite(prob)
    if m.sum() == 0 or int(np.sum(y_true_bin[m] > 0.5)) == 0:
        return 0.5
    best_t, best_c = 0.5, -1.0
    for t in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70):
        pm = prob_metrics(y_true_bin, prob, thr=t)
        c = pm.get("csi")
        if c is not None and c > best_c:
            best_c = c
            best_t = t
    return best_t


def _fit_oof_platt_calibrator(X_df, y_bin: np.ndarray, groups: np.ndarray, lgb_clf_kw: dict, smoke: bool) -> tuple[dict, np.ndarray | None]:
    """Fit 2-parameter Platt calibration (stored as JSON floats) using event/day-grouped OOF predictions."""
    identity = {"a": 1.0, "b": 0.0, "method": "native_binary_logloss"}
    if smoke:
        return identity, None
    uniq_groups = np.unique(groups)
    pos_groups = {g for g in uniq_groups if np.any(y_bin[groups == g] > 0)}
    n_pos = int(np.sum(y_bin > 0))
    n_neg = int(len(y_bin) - n_pos)
    if len(uniq_groups) < 3 or len(pos_groups) < 2 or n_pos < 6 or n_neg < 6:
        return identity, None
    try:
        import lightgbm as lgb
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold

        n_splits = min(5, len(uniq_groups))
        gkf = GroupKFold(n_splits=n_splits)
        oof_raw = np.full(len(y_bin), np.nan, dtype=float)
        oof_kw = dict(lgb_clf_kw)
        oof_kw["n_estimators"] = int(lgb_clf_kw.get("n_estimators", 400))
        for tr_idx, te_idx in gkf.split(X_df, y_bin, groups):
            y_fold = y_bin[tr_idx]
            if int(y_fold.sum()) < 2 or int(len(y_fold) - y_fold.sum()) < 2:
                continue
            f_clf = lgb.LGBMClassifier(**oof_kw)
            f_clf.fit(X_df.iloc[tr_idx], y_fold)
            oof_raw[te_idx] = np.clip(f_clf.booster_.predict(X_df.iloc[te_idx].astype(float)), 0.0, 1.0)

        ok = np.isfinite(oof_raw)
        if int(ok.sum()) < 10 or int(y_bin[ok].sum()) < 3 or int((1 - y_bin[ok]).sum()) < 3:
            return identity, None
        eps = 1e-6
        pc = np.clip(oof_raw[ok], eps, 1.0 - eps)
        logits = np.log(pc / (1.0 - pc))[:, None]
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(logits, y_bin[ok])
        a = float(lr.coef_[0][0])
        b = float(lr.intercept_[0])
        if not (math.isfinite(a) and math.isfinite(b) and a > 0.05):
            return identity, oof_raw
        cand_cal = {"a": round(a, 6), "b": round(b, 6), "method": "oof_group_platt"}
        oof_cal_ok = apply_platt_calibration(oof_raw[ok], cand_cal)
        raw_brier = float(np.mean((oof_raw[ok] - y_bin[ok].astype(float)) ** 2))
        cal_brier = float(np.mean((oof_cal_ok - y_bin[ok].astype(float)) ** 2))
        if cal_brier <= raw_brier + 1e-6:
            oof_full = np.where(ok, apply_platt_calibration(np.nan_to_num(oof_raw, nan=0.5), cand_cal), np.nan)
            return cand_cal, oof_full
        return identity, oof_raw
    except Exception:
        return identity, None



def evaluate_stage1_split(bundle: dict, df) -> dict:
    if len(df) == 0:
        return {}
    preds, probs = predict_stage1_df(bundle, df)
    ms_preds = predict_stage1_multiscale_df(bundle, df)
    out: dict = {"targets": {}, "multiscale_targets": {}, "exceedance": {}}
    for bucket, pred_map in (("targets", preds), ("multiscale_targets", ms_preds)):
        for tgt, pred in pred_map.items():
            if tgt not in df.columns:
                continue
            mask = np.isfinite(df[tgt].to_numpy(dtype=float)) & np.isfinite(pred)
            if not mask.any():
                out[bucket][tgt] = {"n": 0}
                continue
            y = df[tgt].to_numpy(dtype=float)[mask]
            p = pred[mask]
            p0_all = _persist_series_for_target(df, tgt)
            p0 = p0_all[mask]
            adv_all = _advect_series_for_target(df, tgt)
            adv_p = adv_all[mask]
            if "refl" in tgt:
                res = full_refl_eval(y, p, p0, advect=adv_p)
            else:
                res = reg_metrics(y, p)
                if np.isfinite(p0).any():
                    res["persistence_baseline"] = reg_metrics(y, p0)
                if np.isfinite(adv_p).any():
                    res["advection_baseline"] = reg_metrics(y, adv_p)
            out[bucket][tgt] = res
    df_prep = prepare_df_for_stage1_bundle(bundle, df)
    tmode = bundle.get("target_mode", "direct")
    direct_prob_models = bundle.get("direct_prob_models") or {}
    direct_prob_thresholds = bundle.get("direct_prob_thresholds") or {}
    has_direct_cols = bool(bundle.get("direct_feat_cols"))
    for pname, tgt, thr_dbz in STAGE1_PROB_SPECS:
        if pname not in probs or tgt not in df.columns:
            continue
        yv = df[tgt].to_numpy(dtype=float)
        ok = np.isfinite(yv)
        if not ok.any():
            continue
        pthr = float(bundle.get("prob_thresholds", {}).get(pname, 0.5))
        thr_arg: float | np.ndarray = pthr
        dpthr_report: float | None = None
        n_direct_fb: int | None = None
        if pname in direct_prob_models and has_direct_cols:
            anchor = (
                _stage1_anchor_series(df_prep, tgt, tmode)
                if tmode in ("residual", "advection_residual")
                else _persist_series_for_target(df_prep, tgt)
            )
            miss_ok = (~np.isfinite(anchor))[ok]
            n_direct_fb = int(np.sum(miss_ok))
            dpthr_val = float(direct_prob_thresholds.get(pname, pthr))
            if pname in direct_prob_thresholds:
                dpthr_report = dpthr_val
            if n_direct_fb > 0:
                thr_arg = np.where(miss_ok, dpthr_val, pthr)
        p0_tgt = _persist_series_for_target(df, tgt)[ok]
        p0_bin = np.where(np.isfinite(p0_tgt), (p0_tgt >= thr_dbz).astype(float), np.nan)
        adv_tgt = _advect_series_for_target(df, tgt)[ok]
        adv_bin = np.where(np.isfinite(adv_tgt), (adv_tgt >= thr_dbz).astype(float), np.nan)
        out["exceedance"][pname] = prob_metrics(
            (yv[ok] >= thr_dbz).astype(float),
            probs[pname][ok],
            thr=thr_arg,
            persist_bin=p0_bin,
            advect_bin=adv_bin,
            primary_thr=pthr,
            direct_thr=dpthr_report,
            direct_fallback_rows=n_direct_fb,
        )
    return out


def _extract_event_regime(ev: object) -> str | None:
    if not isinstance(ev, dict):
        return None
    disc = ev.get("discovery")
    cand = (
        ev.get("regime")
        or (disc.get("regime") if isinstance(disc, dict) else None)
        or ev.get("label")
    )
    if cand is None:
        return None
    val = str(cand).strip()
    return val if val else None


def load_group_regimes(root: Path) -> dict[str, str]:
    """Map historical event names to meteorological regimes from catalogs or event metadata.json."""
    regimes: dict[str, str] = {}
    hist = root / "historical"
    for catalog in (root / "events.json", hist / "events.json", hist / "discovered_events.json"):
        if not catalog.is_file():
            continue
        try:
            raw = json.loads(catalog.read_text(encoding="utf-8"))
            ev_list = raw.get("events", []) if isinstance(raw, dict) else raw
            if isinstance(ev_list, list):
                for ev in ev_list:
                    if not isinstance(ev, dict) or not ev.get("name"):
                        continue
                    reg = _extract_event_regime(ev)
                    if reg:
                        regimes[str(ev["name"])] = reg
        except Exception:
            pass
    if not hist.is_dir():
        return regimes
    for ev_dir in hist.iterdir():
        if not ev_dir.is_dir():
            continue
        meta_p = ev_dir / "metadata.json"
        if meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                if isinstance(m, dict):
                    reg = _extract_event_regime(m) or _extract_event_regime(m.get("event"))
                    if reg:
                        regimes[ev_dir.name] = reg
            except Exception:
                pass
    return regimes


def evaluate_by_regime(bundle: dict, df, group_regimes: dict[str, str] | None = None) -> dict[str, dict]:
    """Evaluate Stage 1 split broken out by storm regime / live background (`R4`/`R5`)."""
    if len(df) == 0 or "group" not in df.columns:
        return {}
    reg_map = group_regimes or {}
    g_series = df["group"].astype(str)
    r_labels = g_series.map(
        lambda g: reg_map.get(g, "live" if g.startswith("live_") else "historical_unclassified")
    )
    out: dict[str, dict] = {}
    for reg_name in sorted(set(r_labels.tolist())):
        sub = df.loc[r_labels == reg_name]
        if len(sub) == 0:
            continue
        ev = evaluate_stage1_split(bundle, sub)
        ev["n_rows"] = int(len(sub))
        ev["groups"] = sorted(set(sub["group"].astype(str).tolist()))
        out[str(reg_name)] = ev
    return out


def evaluate_by_radar_source(bundle: dict, df) -> dict[str, dict]:
    """Evaluate Stage 1 split broken out by radar source (`mrms` vs `nexrad_gridded`) (`Wave 3` `R11`)."""
    if len(df) == 0 or "_radar_src" not in df.columns:
        return {}
    src_series = df["_radar_src"].astype(str)
    out: dict[str, dict] = {}
    for src_name in sorted(set(src_series.tolist())):
        if not src_name or src_name == "none":
            continue
        sub = df.loc[src_series == src_name]
        if len(sub) == 0:
            continue
        ev = evaluate_stage1_split(bundle, sub)
        ev["n_rows"] = int(len(sub))
        if "group" in sub.columns:
            ev["groups"] = sorted(set(sub["group"].astype(str).tolist()))
        out[str(src_name)] = ev
    return out


def train_stage1_models(
    *,
    train_s: list[dict],
    val_s: list[dict],
    bench_s: list[dict],
    goes_arr,
    radar_arr: dict,
    surf_cache: dict,
    s1_dir: Path,
    root: Path,
    run_id: str,
    seed: int,
    smoke: bool,
) -> tuple[dict, dict, object, object, object, dict, dict]:
    """Featurize splits, fit Stage 1 LightGBM regressors & calibrated exceedance classifiers, and score splits."""
    import lightgbm as lgb

    def featurize(lst, *, simulate_lag10_prob: float = 0.0, lag10_only: bool = False, rng=None):
        return featurize_samples(
            lst,
            goes_arr,
            radar_arr,
            surf_cache,
            simulate_lag10_prob=simulate_lag10_prob,
            lag10_only=lag10_only,
            rng=rng,
        )

    t0 = time.time()
    lag_rng = np.random.default_rng(seed)
    df_tr = featurize(train_s, simulate_lag10_prob=TRAIN_RADAR_LAG10_PROB, rng=lag_rng)
    df_va = featurize(val_s)
    df_bm = featurize(bench_s)
    df_bm_lag10 = featurize(bench_s, lag10_only=True) if bench_s else df_bm
    feat_cols = list(STAGE1_FEATURE_COLUMNS)
    direct_feat_cols = list(STAGE1_DIRECT_FEATURE_COLUMNS)
    schema_hash = stage1_schema_hash(feat_cols)

    stage1_target_mode = "advection_residual"
    stage1: dict = {
        "features": len(feat_cols),
        "direct_features": len(direct_feat_cols),
        "schema_hash": schema_hash,
        "target_mode": stage1_target_mode,
        "train_radar_lag_simulation": {
            "lag10_prob": TRAIN_RADAR_LAG10_PROB,
            "lag0_rows": int((df_tr["_radar_lag_min"] == 0.0).sum()) if len(df_tr) else 0,
            "lag10_rows": int((df_tr["_radar_lag_min"] == 10.0).sum()) if len(df_tr) else 0,
            "no_radar_rows": int(df_tr["_radar_lag_min"].isna().sum()) if len(df_tr) else 0,
        },
        "targets": {},
        "multiscale_targets": {},
        "exceedance_classifiers": {},
    }
    importances: dict = {}
    prob_thresholds: dict[str, float] = {}

    lgb_reg_kw = dict(
        n_estimators=60 if smoke else 600,
        learning_rate=0.05 if smoke else 0.04,
        num_leaves=15 if smoke else 23,
        min_child_samples=5 if smoke else 25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.0 if smoke else 0.1,
        reg_lambda=0.0 if smoke else 1.0,
        random_state=seed,
        verbose=-1,
    )

    for bucket_key, tgt_list in (("targets", STAGE1_TARGETS), ("multiscale_targets", STAGE1_MULTISCALE_TARGETS)):
        for tgt in tgt_list:
            anchor_tr_all = _stage1_anchor_series(df_tr, tgt, stage1_target_mode)
            ok_tr_res = np.isfinite(df_tr[tgt].to_numpy(dtype=float)) & np.isfinite(anchor_tr_all)
            tr_res = df_tr.loc[ok_tr_res]
            tr_dir = df_tr[np.isfinite(df_tr[tgt])]
            if len(tr_res) < 10:
                stage1[bucket_key][tgt] = {"skipped": f"only {len(tr_res)} paired anchor->target training rows"}
                continue

            # 1. Primary residual-over-advection regressor: learns (y - advection_or_persistence_anchor)
            y_tr_delta = tr_res[tgt].to_numpy(dtype=float) - anchor_tr_all[ok_tr_res]
            model = lgb.LGBMRegressor(**lgb_reg_kw)
            if len(df_va):
                anchor_va_all = _stage1_anchor_series(df_va, tgt, stage1_target_mode)
                ok_va_res = np.isfinite(df_va[tgt].to_numpy(dtype=float)) & np.isfinite(anchor_va_all)
                va_res = df_va.loc[ok_va_res]
            else:
                anchor_va_all = np.empty(0, dtype=float)
                ok_va_res = np.zeros(0, dtype=bool)
                va_res = df_va
            fit_kw = {}
            if len(va_res) >= 5 and not smoke:
                fit_kw = {
                    "eval_set": [(va_res[feat_cols], va_res[tgt].to_numpy(dtype=float) - anchor_va_all[ok_va_res])],
                    "callbacks": [lgb.early_stopping(50, verbose=False)],
                }
            model.fit(tr_res[feat_cols], y_tr_delta, **fit_kw)
            atomic_lgb_save(model.booster_, s1_dir / f"{tgt}.txt")
            importances[tgt] = dict(sorted(zip(feat_cols, map(int, model.feature_importances_)), key=lambda kv: -kv[1])[:25])

            # 2. Satellite + surface direct fallback regressor (used when t0 radar is unavailable/offline)
            if len(tr_dir) >= 10:
                dmodel = lgb.LGBMRegressor(**lgb_reg_kw)
                va_dir = df_va[np.isfinite(df_va[tgt])] if len(df_va) else df_va
                dfit_kw = {}
                if len(va_dir) >= 5 and not smoke:
                    dfit_kw = {
                        "eval_set": [(va_dir[direct_feat_cols], va_dir[tgt])],
                        "callbacks": [lgb.early_stopping(50, verbose=False)],
                    }
                dmodel.fit(tr_dir[direct_feat_cols], tr_dir[tgt], **dfit_kw)
                atomic_lgb_save(dmodel.booster_, s1_dir / f"direct_{tgt}.txt")

            stage1[bucket_key][tgt] = {
                "train_rows": int(len(tr_res)),
                "val_rows": int(len(va_res)),
                "benchmark_rows": int(np.isfinite(df_bm[tgt]).sum()) if len(df_bm) else 0,
            }

    # 3. Binary storm-exceedance classifiers: 50 km, 25 km, and 5 km 60-min site precipitation window (`R5`)
    prob_calibrators: dict[str, dict] = {}
    direct_prob_thresholds: dict[str, float] = {}
    direct_prob_calibrators: dict[str, dict] = {}
    lgb_clf_kw = dict(
        objective="binary",
        n_estimators=60 if smoke else 400,
        learning_rate=0.05 if smoke else 0.04,
        num_leaves=15 if smoke else 23,
        min_child_samples=5 if smoke else 25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.0 if smoke else 0.1,
        reg_lambda=0.0 if smoke else 1.0,
        random_state=seed,
        verbose=-1,
    )
    for pname, tgt, thr_dbz in STAGE1_PROB_SPECS:
        tr_c = df_tr[np.isfinite(df_tr[tgt])]
        y_bin = (tr_c[tgt].to_numpy(dtype=float) >= thr_dbz).astype(int)
        n_pos = int(y_bin.sum())
        n_neg = int(len(y_bin) - n_pos)
        if len(tr_c) < 10 or n_pos < 2 or n_neg < 2:
            stage1["exceedance_classifiers"][pname] = {"skipped": f"insufficient class balance (pos={n_pos}, neg={n_neg})"}
            continue
        cal_info, oof_cal = _fit_oof_platt_calibrator(
            tr_c[feat_cols], y_bin, tr_c["group"].to_numpy(dtype=str), lgb_clf_kw, smoke=smoke
        )
        prob_calibrators[pname] = cal_info

        clf = lgb.LGBMClassifier(**lgb_clf_kw)
        va_c = df_va[np.isfinite(df_va[tgt])] if len(df_va) else df_va
        cfit_kw = {}
        yv_bin = None
        if len(va_c) >= 5 and not smoke:
            yv_bin = (va_c[tgt].to_numpy(dtype=float) >= thr_dbz).astype(int)
            if 0 < int(yv_bin.sum()) < len(yv_bin):
                cfit_kw = {
                    "eval_set": [(va_c[feat_cols], yv_bin)],
                    "callbacks": [lgb.early_stopping(50, verbose=False)],
                }
        clf.fit(tr_c[feat_cols], y_bin, **cfit_kw)
        atomic_lgb_save(clf.booster_, s1_dir / f"{pname}.txt")

        pthr = 0.5
        thr_source = "default"
        if oof_cal is not None and np.isfinite(oof_cal).any():
            pthr = best_prob_threshold(y_bin.astype(float), oof_cal)
            thr_source = "train_group_oof"
        elif len(va_c):
            pv_raw = np.asarray(clf.booster_.predict(va_c[feat_cols].astype(float)), dtype=float)
            pv_cal = apply_platt_calibration(pv_raw, cal_info)
            pthr = best_prob_threshold((va_c[tgt].to_numpy(dtype=float) >= thr_dbz).astype(float), pv_cal)
            thr_source = "val_fallback"
        prob_thresholds[pname] = pthr

        clf_summary = {
            "target": tgt,
            "threshold_dbz": thr_dbz,
            "train_rows": int(len(tr_c)),
            "train_positives": n_pos,
            "calibration": cal_info,
            "prob_threshold": pthr,
            "prob_threshold_source": thr_source,
            "has_direct_fallback": False,
        }
        if direct_feat_cols:
            d_cal_info, d_oof_cal = _fit_oof_platt_calibrator(
                tr_c[direct_feat_cols], y_bin, tr_c["group"].to_numpy(dtype=str), lgb_clf_kw, smoke=smoke
            )
            direct_prob_calibrators[pname] = d_cal_info

            dclf = lgb.LGBMClassifier(**lgb_clf_kw)
            dcfit_kw = {}
            if yv_bin is not None and 0 < int(yv_bin.sum()) < len(yv_bin):
                dcfit_kw = {
                    "eval_set": [(va_c[direct_feat_cols], yv_bin)],
                    "callbacks": [lgb.early_stopping(50, verbose=False)],
                }
            dclf.fit(tr_c[direct_feat_cols], y_bin, **dcfit_kw)
            atomic_lgb_save(dclf.booster_, s1_dir / f"direct_{pname}.txt")

            dpthr = 0.5
            d_thr_source = "default"
            if d_oof_cal is not None and np.isfinite(d_oof_cal).any():
                dpthr = best_prob_threshold(y_bin.astype(float), d_oof_cal)
                d_thr_source = "train_group_oof"
            elif len(va_c):
                dpv_raw = np.asarray(dclf.booster_.predict(va_c[direct_feat_cols].astype(float)), dtype=float)
                dpv_cal = apply_platt_calibration(dpv_raw, d_cal_info)
                dpthr = best_prob_threshold((va_c[tgt].to_numpy(dtype=float) >= thr_dbz).astype(float), dpv_cal)
                d_thr_source = "val_fallback"
            direct_prob_thresholds[pname] = dpthr
            clf_summary.update(
                {
                    "has_direct_fallback": True,
                    "direct_calibration": d_cal_info,
                    "direct_prob_threshold": dpthr,
                    "direct_prob_threshold_source": d_thr_source,
                }
            )
        stage1["exceedance_classifiers"][pname] = clf_summary

    schema_meta = {
        "schema_version": 3,
        "schema_hash": schema_hash,
        "target_mode": stage1_target_mode,
        "clip_min_zero": True,
        "refl_max_clip": REFL_MAX_CLIP,
        "feature_count": len(feat_cols),
        "direct_feature_columns": direct_feat_cols,
        "multiscale_targets": list(STAGE1_MULTISCALE_TARGETS),
        "prob_thresholds": prob_thresholds,
        "prob_calibrators": prob_calibrators,
        "direct_prob_thresholds": direct_prob_thresholds,
        "direct_prob_calibrators": direct_prob_calibrators,
        "run_id": run_id,
    }
    atomic_write_json(s1_dir / "feature_columns.json", feat_cols)
    atomic_write_json(s1_dir / "direct_feature_columns.json", direct_feat_cols)
    atomic_write_json(s1_dir / "schema_meta.json", schema_meta)
    atomic_write_json(s1_dir / "feature_importances.json", importances)

    cand_s1_bundle = load_stage1_bundle(s1_dir)
    va_s1_eval = evaluate_stage1_split(cand_s1_bundle, df_va)
    bm_s1_eval = evaluate_stage1_split(cand_s1_bundle, df_bm)
    if len(df_bm_lag10) and np.isfinite(df_bm_lag10["_radar_lag_min"].to_numpy(dtype=float)).any():
        stage1["lag10_benchmark"] = evaluate_stage1_split(cand_s1_bundle, df_bm_lag10)

    group_regimes = load_group_regimes(root)
    stage1["by_regime"] = {
        "val": evaluate_by_regime(cand_s1_bundle, df_va, group_regimes),
        "benchmark": evaluate_by_regime(cand_s1_bundle, df_bm, group_regimes),
    }
    stage1["by_radar_source"] = {
        "val": evaluate_by_radar_source(cand_s1_bundle, df_va),
        "benchmark": evaluate_by_radar_source(cand_s1_bundle, df_bm),
    }

    for tgt in STAGE1_TARGETS:
        if tgt not in cand_s1_bundle["models"]:
            continue
        res = dict(stage1["targets"].get(tgt, {}))
        if tgt in va_s1_eval.get("targets", {}):
            res.update(va_s1_eval["targets"][tgt])
            y_va = df_va[tgt].to_numpy(dtype=float)
            fin_va = np.isfinite(y_va)
            if fin_va.any():
                clim = np.full(int(fin_va.sum()), float(df_tr[tgt].dropna().mean()))
                res["train_mean_baseline"] = reg_metrics(y_va[fin_va], clim)
        if tgt in bm_s1_eval.get("targets", {}):
            res["benchmark"] = bm_s1_eval["targets"][tgt]
        stage1["targets"][tgt] = res
        log(f"stage1 {tgt}: {json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)})}")

    for tgt in STAGE1_MULTISCALE_TARGETS:
        if tgt not in cand_s1_bundle.get("multiscale_models", {}):
            continue
        res = dict(stage1["multiscale_targets"].get(tgt, {}))
        if tgt in va_s1_eval.get("multiscale_targets", {}):
            res.update(va_s1_eval["multiscale_targets"][tgt])
        if tgt in bm_s1_eval.get("multiscale_targets", {}):
            res["benchmark"] = bm_s1_eval["multiscale_targets"][tgt]
        stage1["multiscale_targets"][tgt] = res
        log(f"stage1 multiscale {tgt}: {json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)})}")

    for pname, _tgt, _thr in STAGE1_PROB_SPECS:
        if pname not in cand_s1_bundle["prob_models"]:
            continue
        info = dict(stage1["exceedance_classifiers"].get(pname, {}))
        if pname in va_s1_eval.get("exceedance", {}):
            info["val"] = va_s1_eval["exceedance"][pname]
        if pname in bm_s1_eval.get("exceedance", {}):
            info["benchmark"] = bm_s1_eval["exceedance"][pname]
        stage1["exceedance_classifiers"][pname] = info

    stage1["elapsed_s"] = round(time.time() - t0, 1)
    stage1["model_dir"] = str(s1_dir)
    atomic_write_json(s1_dir / "metrics.json", stage1)
    touch_train_lock()
    return stage1, cand_s1_bundle, df_tr, df_va, df_bm, va_s1_eval, bm_s1_eval

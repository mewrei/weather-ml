"""Track B promotion gate regressions. Run: `pytest trainer/tests`.

These tests call the real `decide_promotion` so reverting the stricter
advection/persistence bar fails the suite.
"""
from __future__ import annotations

import datetime as dt
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train_weather as tw  # noqa: E402

try:
    import wm_promote as wmp  # noqa: E402
except ImportError:  # Wave 2c monolith keeps decide_promotion in train_weather
    wmp = None


class _ZeroBooster:
    def predict(self, x):
        return np.zeros(len(x), dtype=float)


def _fake_s1_bundle() -> dict:
    return {
        "models": {"y_refl_30": _ZeroBooster(), "y_refl_60": _ZeroBooster()},
        "direct_models": {"y_refl_30": _ZeroBooster(), "y_refl_60": _ZeroBooster()},
        "feat_cols": ["radar_site_max_t0"],
        "direct_feat_cols": ["goes_c13_site_t0"],
        "target_mode": "residual",
        "prob_models": {},
        "prob_calibrators": {},
        "prob_thresholds": {},
    }


def _eval_df(groups: list[str]) -> pd.DataFrame:
    rows = []
    for g in groups:
        rows.append(
            {
                "group": g,
                "radar_site_max_t0": 20.0,
                "goes_c13_site_t0": 270.0,
                "y_refl_30": 26.0,
                "y_refl_60": 26.0,
            }
        )
    return pd.DataFrame(rows)


def _radar_frame(dbz: float) -> dict:
    refl = np.full((tw.OUT_H, tw.OUT_W), dbz, dtype=np.float32)
    return {
        "refl": refl,
        "prate": np.ones((tw.OUT_H, tw.OUT_W), dtype=np.float32),
        "site_refl_max": float(dbz),
        "site_refl_valid": 1.0,
        "site_prate_max": 1.0,
    }


def _invalid_radar_frame() -> dict:
    return {
        "refl": np.full((tw.OUT_H, tw.OUT_W), np.nan, dtype=np.float32),
        "site_refl_max": float("nan"),
        "site_refl_valid": 0.0,
    }


def _build_eval_bundle(tmpdir: Path, *, valid_radar: bool = True):
    groups = [f"g_tb_{i}" for i in range(4)]
    g_path = tmpdir / "goes.npz"
    r0_path = tmpdir / "r0.npz"
    rt_path = tmpdir / "rt.npz"
    goes_arr = {g_path: np.full((7, tw.OUT_H, tw.OUT_W), 270.0, dtype=np.float32)}
    r0 = _radar_frame(20.0) if valid_radar else _invalid_radar_frame()
    rt = _radar_frame(26.0) if valid_radar else _invalid_radar_frame()
    radar_arr = {(r0_path, "mrms"): r0, (rt_path, "mrms"): rt}
    samples = []
    for i, g in enumerate(groups):
        samples.append(
            {
                "group": g,
                "kind": "historical",
                "t": dt.datetime(2026, 6, 1 + i, 12, 0),
                "radar_src": "mrms",
                "goes": {o: g_path for o in tw.HIST_OFFSETS},
                "radar": {0: r0_path, 30: rt_path, 60: rt_path},
            }
        )
    return groups, samples, goes_arr, radar_arr, _eval_df(groups)


def _radar_of(radar_arr):
    def _fn(s, lead):
        p = s["radar"].get(lead)
        if p is None:
            return None
        r = radar_arr.get((p, s["radar_src"]))
        return r if tw.is_site_radar_valid(r) else None

    return _fn


def _baseline_rmses(samples, radar_arr) -> tuple[float | None, float | None]:
    radar_of = _radar_of(radar_arr)
    persist = (tw.stage2_persistence_baselines(samples, radar_of).get("persistence_baseline_refl_p30") or {}).get("rmse")
    advect = (tw.stage2_advection_baselines(samples, radar_of).get("advection_baseline_refl_p30") or {}).get("rmse")
    persist_f = float(persist) if persist is not None and math.isfinite(float(persist)) else None
    advect_f = float(advect) if advect is not None and math.isfinite(float(advect)) else None
    return persist_f, advect_f


def _legacy_active(tmpdir: Path) -> dict:
    s1 = tmpdir / "inc_s1"
    s1.mkdir(parents=True, exist_ok=True)
    s2 = tmpdir / "inc_s2.pt"
    s2.write_bytes(b"placeholder-legacy-pt")
    return {
        "source": "legacy",
        "run_id": None,
        "has_split_provenance": False,
        "train_groups": [],
        "val_groups": [],
        "benchmark_groups": [],
        "stage1_dir": s1,
        "stage2_best": s2,
    }


def _write_tiny_online_ckpt(path: Path) -> None:
    UNet = tw.build_unet()
    model = UNet(cin=tw.STAGE2_ONLINE_CIN, cout=len(tw.STAGE2_ALL_OUT_CH), base=8)
    for p in model.parameters():
        p.data.zero_()
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": 1,
            "track": "online_radar_residual",
            "target_mode": "advection_residual",
            "in_channels": tw.STAGE2_ONLINE_CIN,
            "out_channels": list(tw.STAGE2_ALL_OUT_CH),
            "base_channels": 8,
            "g_mean": np.full(7, 270.0, np.float32),
            "g_std": np.full(7, 15.0, np.float32),
            "refl_scale": tw.REFL_SCALE,
            "prate_scale": tw.PRATE_SCALE,
            "run_id": "incumbent_online",
        },
        path,
    )


def _steady_active(tmpdir: Path) -> dict:
    active = _legacy_active(tmpdir)
    online = tmpdir / "inc_s2_online.pt"
    _write_tiny_online_ckpt(online)
    active.update(
        {
            "source": "current.json",
            "run_id": "incumbent_online",
            "has_split_provenance": True,
            "stage1_has_split_provenance": True,
            "stage2_has_split_provenance": True,
            "stage2_online_has_split_provenance": True,
            "train_groups": ["tr_tb"],
            "val_groups": ["va_tb"],
            "benchmark_groups": [f"g_tb_{i}" for i in range(4)],
            "stage1_train_groups": ["tr_tb"],
            "stage1_val_groups": ["va_tb"],
            "stage2_train_groups": ["tr_tb"],
            "stage2_val_groups": ["va_tb"],
            "stage2_online_train_groups": ["tr_tb"],
            "stage2_online_val_groups": ["va_tb"],
            "stage2_online_best": online,
            "stage2_online_run_id": "incumbent_online",
        }
    )
    return active


def _decide(tmpdir: Path, *, cand_s2o_rmse: float, active_info: dict, valid_radar: bool = True, cand_s2_rmse: float = 4.0):
    groups, samples, goes_arr, radar_arr, eval_df = _build_eval_bundle(tmpdir, valid_radar=valid_radar)
    return tw.decide_promotion(
        smoke=False,
        no_promote=False,
        force_promote=False,
        cand_s1_bundle=_fake_s1_bundle(),
        cand_s2_metrics={"finite": True, "refl_p30": {"rmse": cand_s2_rmse}},
        eval_df=eval_df,
        eval_samples=samples,
        goes_arr=goes_arr,
        radar_arr=radar_arr,
        device=torch.device("cpu"),
        workers=0,
        active_info=active_info,
        eval_groups=groups,
        eval_split="benchmark",
        cand_s2_online_metrics={"finite": True, "refl_p30": {"rmse": float(cand_s2o_rmse)}},
        eval_online_samples=samples,
    ), samples, radar_arr


def _old_loose_limit(persist: float, advect: float) -> float:
    return min(
        tw.STAGE2_BOOTSTRAP_MAX_RMSE,
        max(persist, advect) * tw.STAGE2_BOOTSTRAP_PERSIST_FACTOR + tw.STAGE2_BOOTSTRAP_PERSIST_MARGIN,
    )


def test_track_b_helper_requires_both_baselines_and_no_margin():
    assert tw.stage2_online_baseline_reasons(5.0, 6.0, 6.0) == []
    assert tw.stage2_online_baseline_reasons(6.0, 6.0, 6.0) == []
    worse = tw.stage2_online_baseline_reasons(6.2, 6.0, 6.1)
    assert any("persistence" in r for r in worse)
    assert any("advection" in r for r in worse)
    missing = tw.stage2_online_baseline_reasons(5.0, None, 6.0)
    assert any("missing_stage2_online_baseline" in r and "persistence" in r for r in missing)
    nan_adv = tw.stage2_online_baseline_reasons(5.0, 6.0, float("nan"))
    assert any("missing_stage2_online_baseline" in r and "advection" in r for r in nan_adv)
    # Track A helper stays on the looser satellite-only ceiling.
    assert tw.stage2_initial_baseline_reasons(6.2, 6.0, 6.1) == []


def test_track_b_bootstrap_rejects_worse_than_advection():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        persist, advect = None, None
        groups, samples, goes_arr, radar_arr, _ = _build_eval_bundle(tmp)
        persist, advect = _baseline_rmses(samples, radar_arr)
        assert persist is not None and advect is not None
        worse = min(persist, advect) + 0.25
        assert worse <= _old_loose_limit(persist, advect)
        decision, _, _ = _decide(tmp, cand_s2o_rmse=worse, active_info=_legacy_active(tmp))
        reasons = decision.get("stage2_online_rejection_reasons") or []
        assert decision.get("stage2_online_bootstrap_trigger") == "initial_stage2_online_bootstrap"
        assert decision.get("stage2_online_gate_passed") is False
        assert decision.get("stage2_online_promoted") is False
        assert any("advection" in r or "persistence" in r or "min(advection, persistence)" in r for r in reasons)


def test_track_b_bootstrap_accepts_when_beating_both_baselines():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        groups, samples, goes_arr, radar_arr, _ = _build_eval_bundle(tmp)
        persist, advect = _baseline_rmses(samples, radar_arr)
        assert persist is not None and advect is not None
        better = min(persist, advect) - 0.50
        decision, _, _ = _decide(tmp, cand_s2o_rmse=better, active_info=_legacy_active(tmp))
        assert decision.get("stage2_online_bootstrap_trigger") == "initial_stage2_online_bootstrap"
        assert decision.get("stage2_online_gate_passed") is True
        assert decision.get("stage2_online_rejection_reasons") == []


def test_track_b_bootstrap_rejects_missing_baselines():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        decision, _, _ = _decide(tmp, cand_s2o_rmse=4.0, active_info=_legacy_active(tmp), valid_radar=False)
        reasons = decision.get("stage2_online_rejection_reasons") or []
        assert decision.get("stage2_online_gate_passed") is False
        assert any("missing_stage2_online_baseline" in r for r in reasons)


def test_track_b_bootstrap_rejects_nan_baseline(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        persist_nan = lambda *a, **k: {"persistence_baseline_refl_p30": {"rmse": float("nan")}}
        advect_ok = lambda *a, **k: {"advection_baseline_refl_p30": {"rmse": 6.0}}
        monkeypatch.setattr(tw, "stage2_persistence_baselines", persist_nan)
        monkeypatch.setattr(tw, "stage2_advection_baselines", advect_ok)
        if wmp is not None:
            monkeypatch.setattr(wmp, "stage2_persistence_baselines", persist_nan)
            monkeypatch.setattr(wmp, "stage2_advection_baselines", advect_ok)
        decision, _, _ = _decide(tmp, cand_s2o_rmse=4.0, active_info=_legacy_active(tmp))
        reasons = decision.get("stage2_online_rejection_reasons") or []
        assert decision.get("stage2_online_gate_passed") is False
        assert any("missing_stage2_online_baseline" in r and "persistence" in r for r in reasons)


def test_track_b_steady_state_rejects_worse_than_advection():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        groups, samples, goes_arr, radar_arr, _ = _build_eval_bundle(tmp)
        persist, advect = _baseline_rmses(samples, radar_arr)
        assert persist is not None and advect is not None
        worse = min(persist, advect) + 0.25
        assert worse <= _old_loose_limit(persist, advect)
        decision, _, _ = _decide(tmp, cand_s2o_rmse=worse, active_info=_steady_active(tmp))
        reasons = decision.get("stage2_online_rejection_reasons") or []
        assert decision.get("stage2_online_bootstrap_trigger") is None
        assert decision.get("stage2_online_gate_passed") is False
        assert decision.get("stage2_online_promoted") is False
        assert any("advection" in r or "persistence" in r or "min(advection, persistence)" in r for r in reasons)
        assert not any("incumbent_stage2_online_unavailable" in r for r in reasons)


def test_track_b_steady_state_accepts_when_beating_both_baselines_and_incumbent():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        groups, samples, goes_arr, radar_arr, _ = _build_eval_bundle(tmp)
        persist, advect = _baseline_rmses(samples, radar_arr)
        assert persist is not None and advect is not None
        better = min(persist, advect) - 0.50
        decision, _, _ = _decide(tmp, cand_s2o_rmse=better, active_info=_steady_active(tmp))
        assert decision.get("stage2_online_bootstrap_trigger") is None
        # Zero-weight tiny incumbent is a poor model; a candidate that beats both
        # baselines should also beat that incumbent and pass the Track B gate.
        assert decision.get("stage2_online_gate_passed") is True, decision
        assert decision.get("stage2_online_rejection_reasons") == []


def test_track_b_steady_state_rejects_missing_baselines():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        decision, _, _ = _decide(tmp, cand_s2o_rmse=4.0, active_info=_steady_active(tmp), valid_radar=False)
        reasons = decision.get("stage2_online_rejection_reasons") or []
        assert decision.get("stage2_online_gate_passed") is False
        assert any("missing_stage2_online_baseline" in r for r in reasons)


def test_infer_live_logs_online_only_skip_without_radar():
    src = (Path(__file__).resolve().parents[1] / "src" / "infer_live.py").read_text(encoding="utf-8")
    assert "stage2_online_loaded_but_no_valid_causal_radar_and_offline_unavailable" in src
    assert 's2_out["skip_reason"]' in src

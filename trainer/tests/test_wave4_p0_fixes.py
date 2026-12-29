"""Wave 4 P0 regressions: F1 storm regimes, F2 60-min precip window maturity, F7 Track B paired baselines."""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import infer_live as inf  # noqa: E402
import train_weather as tw  # noqa: E402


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


def _radar_frame(dbz: float, *, valid: float = 1.0) -> dict:
    refl = np.full((tw.OUT_H, tw.OUT_W), dbz, dtype=np.float32)
    return {
        "refl": refl,
        "prate": np.full((tw.OUT_H, tw.OUT_W), max(0.0, dbz * 0.05), dtype=np.float32),
        "site_refl_max": float(dbz),
        "site_refl_valid": float(valid),
        "site_prate_max": float(max(0.0, dbz * 0.05)),
    }


def test_f1_load_group_regimes_reads_discover_storms_collector_metadata_and_events_json():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "historical" / "2024-01-15_winter_12z").mkdir(parents=True, exist_ok=True)
        (root / "historical" / "2024-05-01_supercell_18z").mkdir(parents=True, exist_ok=True)
        (root / "events.json").write_text(
            json.dumps(
                [
                    {
                        "name": "2024-04-10_curated",
                        "sat": 16,
                        "start": "2024-04-10T18:00",
                        "hours": 12,
                        "label": "severe",
                    }
                ]
            ),
            encoding="utf-8",
        )
        # Real discover_storms.episode_to_event_entry shape: label + discovery.regime, no top-level "regime"
        (root / "historical" / "discovered_events.json").write_text(
            json.dumps(
                {
                    "events": [
                        {
                            "name": "2024-05-01_supercell_18z",
                            "sat": 16,
                            "start": "2024-05-01T18:00",
                            "hours": 10,
                            "label": "supercell",
                            "discovery": {"season": "MAM", "regime": "supercell"},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        # Real collector.backfill_event metadata.json shape: event dict nested under "event"
        (root / "historical" / "2024-01-15_winter_12z" / "metadata.json").write_text(
            json.dumps(
                {
                    "event": {
                        "name": "2024-01-15_winter_12z",
                        "sat": 16,
                        "start": "2024-01-15T12:00",
                        "hours": 12,
                        "label": "winter_ice",
                    },
                    "status": "complete",
                }
            ),
            encoding="utf-8",
        )
        regimes = tw.load_group_regimes(root)
        assert regimes == {
            "2024-04-10_curated": "severe",
            "2024-05-01_supercell_18z": "supercell",
            "2024-01-15_winter_12z": "winter_ice",
        }

        df = pd.DataFrame(
            [
                {"group": "2024-05-01_supercell_18z", "radar_site_max_t0": 20.0, "goes_c13_site_t0": 260.0, "y_refl_30": 25.0, "y_refl_60": 25.0},
                {"group": "2024-01-15_winter_12z", "radar_site_max_t0": 15.0, "goes_c13_site_t0": 268.0, "y_refl_30": 18.0, "y_refl_60": 18.0},
                {"group": "live_2026-06-01", "radar_site_max_t0": 0.0, "goes_c13_site_t0": 285.0, "y_refl_30": 0.0, "y_refl_60": 0.0},
            ]
        )
        by_reg = tw.evaluate_by_regime(_fake_s1_bundle(), df, group_regimes=regimes)
        assert "historical_unclassified" not in by_reg
        assert set(by_reg.keys()) == {"live", "supercell", "winter_ice"}


def test_f2_featurize_samples_requires_five_of_six_valid_forward_slots():
    g_path = Path("/synth/f2/goes.npz")
    r_dry = Path("/synth/f2/r_dry.npz")
    r_storm = Path("/synth/f2/r_storm.npz")
    r_bad = Path("/synth/f2/r_bad.npz")
    goes_arr = {g_path: np.full((7, tw.OUT_H, tw.OUT_W), 275.0, dtype=np.float32)}
    radar_arr = {
        (r_dry, "mrms"): _radar_frame(0.0, valid=1.0),
        (r_storm, "mrms"): _radar_frame(34.0, valid=1.0),
        (r_bad, "mrms"): _radar_frame(40.0, valid=0.1),  # fails is_site_radar_valid (< 0.5)
    }
    t_base = dt.datetime(2026, 6, 10, 12, 0)
    samples = [
        # Only 4 valid forward slots (+30, +40, +50, +60); +20 is invalid coverage, +10 missing -> NaN
        {
            "group": "g_f2",
            "kind": "historical",
            "t": t_base,
            "radar_src": "mrms",
            "goes": {o: g_path for o in tw.HIST_OFFSETS},
            "radar": {0: r_dry, 20: r_bad, 30: r_dry, 40: r_dry, 50: r_dry, 60: r_dry},
        },
        # 5 valid forward slots (+10, +20 storm, +30, +50, +60; +40 missing) -> 34.0 dBZ
        {
            "group": "g_f2",
            "kind": "historical",
            "t": t_base + dt.timedelta(minutes=10),
            "radar_src": "mrms",
            "goes": {o: g_path for o in tw.HIST_OFFSETS},
            "radar": {0: r_dry, 10: r_dry, 20: r_storm, 30: r_dry, 50: r_dry, 60: r_dry},
        },
    ]
    df = tw.featurize_samples(samples, goes_arr, radar_arr, {"g_f2": (None, None)})
    assert math.isnan(float(df.loc[0, "y_refl_5km_max60"]))
    assert float(df.loc[1, "y_refl_5km_max60"]) == 34.0


def test_f2_score_pending_defers_incomplete_60m_window_then_scores_after_catchup_or_grace_expiry(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        forecasts_p = tmp / "forecasts.jsonl"
        scores_p = tmp / "scores.jsonl"
        anomalies_p = tmp / "anomalies.jsonl"
        monkeypatch.setattr(inf, "FORECASTS", forecasts_p)
        monkeypatch.setattr(inf, "SCORES", scores_p)
        monkeypatch.setattr(inf, "ANOMALIES", anomalies_p)

        t0 = dt.datetime(2026, 6, 10, 12, 0)
        t0_b = dt.datetime(2026, 6, 10, 14, 0)
        for base_t in (t0, t0_b):
            inf.append_jsonl(
                forecasts_p,
                {
                    "created_utc": inf.iso(base_t + dt.timedelta(minutes=5)),
                    "t0_utc": inf.iso(base_t),
                    "reason": "realtime",
                    "model": {"model_version": "test_v1"},
                    "persistence_as_issued": {
                        "available": True,
                        "slot_utc": inf.iso(base_t),
                        "lag_min": 0,
                        "site_refl_max_t0": 0.0,
                        "site_5km_refl_max_t0": 0.0,
                        "site_25km_refl_max_t0": 0.0,
                    },
                    "advection_as_issued": {
                        "available": True,
                        "slot_utc": inf.iso(base_t),
                        "lag_min": 0,
                        "site": {
                            "site_refl_max_30": 0.0,
                            "site_refl_max_60": 0.0,
                            "site_5km_refl_max_30": 0.0,
                            "site_5km_refl_max_60": 0.0,
                            "site_25km_refl_max_30": 0.0,
                            "site_25km_refl_max_60": 0.0,
                        },
                    },
                    "stage1": {"y_refl_30": 0.0, "y_refl_60": 0.0},
                    "stage1_prob": {
                        "prob_refl20_30": 0.1,
                        "prob_refl20_60": 0.1,
                        "prob_precip_site_60": 0.85,
                    },
                },
            )

        p_dry = tmp / "dry.npz"
        p_storm = tmp / "storm.npz"
        frames = {
            p_dry: _radar_frame(0.0, valid=1.0),
            p_storm: _radar_frame(32.0, valid=1.0),
        }
        monkeypatch.setattr(tw, "cached_radar", lambda path, src: frames[Path(path)])

        # Pass 1: at t0 + 75m (within 60-min grace past t0+60m), only +10, +30, +60 exist (3/6 < 5).
        # +30 should score immediately, while +60 must defer so missing +20/+40/+50 are not treated as dry.
        mrms = {
            t0: p_dry,
            t0 + dt.timedelta(minutes=10): p_dry,
            t0 + dt.timedelta(minutes=30): p_dry,
            t0 + dt.timedelta(minutes=60): p_dry,
        }
        monkeypatch.setattr(inf, "utcnow", lambda: t0 + dt.timedelta(minutes=75))
        s_pass1 = inf.score_pending(mrms)
        assert [(r["t0_utc"], r["horizon_min"]) for r in s_pass1] == [(inf.iso(t0), 30)]

        # Pass 2: at t0 + 85m, MRMS catch-up fills +20 (with a 32 dBZ cell!) and +40 -> 5/6 valid slots.
        mrms[t0 + dt.timedelta(minutes=20)] = p_storm
        mrms[t0 + dt.timedelta(minutes=40)] = p_dry
        monkeypatch.setattr(inf, "utcnow", lambda: t0 + dt.timedelta(minutes=85))
        s_pass2 = inf.score_pending(mrms)
        assert len(s_pass2) == 1
        rec60 = s_pass2[0]
        assert (rec60["t0_utc"], rec60["horizon_min"]) == (inf.iso(t0), 60)
        assert rec60["precip_window_60_valid_slots"] == 5
        p60_entry = rec60["stage1_prob"]["prob_precip_site_60"]
        assert p60_entry["actual_exceeded"] is True  # caught the +20m storm cell rather than scoring +60m dry!

        # Pass 3: for t0_b, even past the 60-min grace window (t0_b + 130m), only +30 and +60 exist (2/6 < 5).
        # Instantaneous +60m scores finalize, while prob_precip_site_60 is omitted instead of fabricated as dry.
        mrms[t0_b] = p_dry
        mrms[t0_b + dt.timedelta(minutes=30)] = p_dry
        mrms[t0_b + dt.timedelta(minutes=60)] = p_dry
        monkeypatch.setattr(inf, "utcnow", lambda: t0_b + dt.timedelta(minutes=130))
        s_pass3 = inf.score_pending(mrms)
        rec60_b = [r for r in s_pass3 if r["horizon_min"] == 60][0]
        assert rec60_b["precip_window_60_valid_slots"] == 2
        assert rec60_b["precip_window_60_skipped"] == "insufficient_window_slots"
        assert "prob_precip_site_60" not in (rec60_b.get("stage1_prob") or {})
        assert "prob_refl20_60" in (rec60_b.get("stage1_prob") or {})


def test_f7_track_b_baselines_pair_on_online_eval_samples_including_lag10_fallback():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        g_path = tmp / "goes.npz"
        r_t0_exact = tmp / "r_t0_exact.npz"
        r_lag10 = tmp / "r_lag10.npz"
        r_tgt = tmp / "r_tgt.npz"
        goes_arr = {g_path: np.full((7, tw.OUT_H, tw.OUT_W), 270.0, dtype=np.float32)}
        # Exact-t0 sample has error |26 - 17| = 9.0 dBZ; lag-10 fallback samples have error |26 - 25| = 1.0 dBZ.
        radar_arr = {
            (r_t0_exact, "mrms"): _radar_frame(17.0),
            (r_lag10, "mrms"): _radar_frame(25.0),
            (r_tgt, "mrms"): _radar_frame(26.0),
        }
        groups = [f"g_f7_{i}" for i in range(4)]
        # Sample 0 has exact t0; samples 1..3 only have t0-10m fallback (no exact t0); sample 4 has no causal radar.
        samples = [
            {
                "group": groups[0],
                "kind": "historical",
                "t": dt.datetime(2026, 6, 1, 12, 0),
                "radar_src": "mrms",
                "goes": {o: g_path for o in tw.HIST_OFFSETS},
                "radar": {0: r_t0_exact, 30: r_tgt, 60: r_tgt},
            },
            *[
                {
                    "group": groups[i],
                    "kind": "historical",
                    "t": dt.datetime(2026, 6, 1 + i, 12, 0),
                    "radar_src": "mrms",
                    "goes": {o: g_path for o in tw.HIST_OFFSETS},
                    "radar": {-10: r_lag10, 30: r_tgt, 60: r_tgt},
                }
                for i in range(1, 4)
            ],
            {
                "group": groups[3],
                "kind": "historical",
                "t": dt.datetime(2026, 6, 4, 13, 0),
                "radar_src": "mrms",
                "goes": {o: g_path for o in tw.HIST_OFFSETS},
                "radar": {30: r_tgt, 60: r_tgt},
            },
        ]

        online_s = tw.filter_online_stage2_samples(samples, radar_arr)
        assert len(online_s) == 4  # 1 exact-t0 + 3 lag-10 fallback samples

        def _r_of(s, lead):
            p = s["radar"].get(lead)
            r = radar_arr.get((p, s["radar_src"])) if p is not None else None
            return r if tw.is_site_radar_valid(r) else None

        # Offline Track A baseline uses exact-t0 only -> 1 sample -> RMSE = 9.0
        off_pers = tw.stage2_persistence_baselines(samples, _r_of)["persistence_baseline_refl_p30"]["rmse"]
        assert abs(float(off_pers) - 9.0) < 1e-4

        # Paired Online Track B baseline evaluates all 4 online samples (1 @ err 9, 3 @ err 1) -> sqrt((81 + 3)/4) = sqrt(21) ~= 4.5826
        on_pers = tw.stage2_persistence_baselines(online_s, _r_of, allow_lag10_fallback=True)["persistence_baseline_refl_p30"]["rmse"]
        on_adv = tw.stage2_advection_baselines(online_s, _r_of, allow_lag10_fallback=True)["advection_baseline_refl_p30"]["rmse"]
        expected_paired = math.sqrt((9.0**2 + 3 * 1.0**2) / 4.0)
        assert abs(float(on_pers) - expected_paired) < 1e-3
        assert abs(float(on_adv) - expected_paired) < 1e-3

        # Zero-residual Online Track B U-Net reproduces causal advection across all 4 online samples (including the 3 lag-10 rows)
        UNet = tw.build_unet()
        m_on = UNet(cin=tw.STAGE2_ONLINE_CIN, cout=len(tw.STAGE2_ALL_OUT_CH), base=8)
        for p in m_on.parameters():
            p.data.zero_()
        ev_on, _ = tw.evaluate_stage2_model(
            m_on,
            online_s,
            goes_arr,
            radar_arr,
            np.full(7, 270.0, np.float32),
            np.full(7, 15.0, np.float32),
            device=torch.device("cpu"),
            online_track=True,
            target_mode="advection_residual",
        )
        assert ev_on["refl_p30"]["n_pixels"] == 4 * tw.OUT_H * tw.OUT_W
        assert abs(float(ev_on["refl_p30"]["rmse"]) - expected_paired) < 1e-3

        # Promotion gate must compare Track B against the paired 4.5826 baseline (rejecting 6.0 dBZ even though 6.0 < unpaired t0-only 9.0!)
        s1_dir = tmp / "inc_s1"
        s1_dir.mkdir(parents=True, exist_ok=True)
        s2_pt = tmp / "inc_s2.pt"
        s2_pt.write_bytes(b"placeholder")
        active = {
            "source": "legacy",
            "run_id": None,
            "has_split_provenance": False,
            "train_groups": [],
            "val_groups": [],
            "benchmark_groups": [],
            "stage1_dir": s1_dir,
            "stage2_best": s2_pt,
        }
        eval_df = pd.DataFrame(
            [{"group": g, "radar_site_max_t0": 20.0, "goes_c13_site_t0": 270.0, "y_refl_30": 26.0, "y_refl_60": 26.0} for g in groups]
        )
        dec_rej = tw.decide_promotion(
            smoke=False,
            no_promote=False,
            force_promote=False,
            cand_s1_bundle=_fake_s1_bundle(),
            cand_s2_metrics={"finite": True, "refl_p30": {"rmse": 4.0}},
            eval_df=eval_df,
            eval_samples=samples,
            goes_arr=goes_arr,
            radar_arr=radar_arr,
            device=torch.device("cpu"),
            workers=0,
            active_info=active,
            eval_groups=groups,
            eval_split="benchmark",
            cand_s2_online_metrics={"finite": True, "refl_p30": {"rmse": 6.0}},
            eval_online_samples=online_s,
        )
        assert abs(float(dec_rej["persistence_stage2_refl_p30_rmse"]) - 9.0) < 1e-3
        assert abs(float(dec_rej["persistence_stage2_online_refl_p30_rmse"]) - expected_paired) < 1e-3
        assert dec_rej["stage2_online_gate_passed"] is False
        assert any("persistence" in r or "advection" in r for r in dec_rej["stage2_online_rejection_reasons"])

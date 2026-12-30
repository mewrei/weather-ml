"""Wave 4 P2/P3 regressions: F3 archive-aware logs, F6 MRMS aux aging, F7 merged active_summary, F8 direct_prob_*, F10 MQTT."""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "trainer" / "src"))
sys.path.insert(0, str(REPO_ROOT / "collector"))

os.environ.setdefault("SURFACE_STATIONS", "AAAA")

import collector as col  # noqa: E402
import infer_live as inf  # noqa: E402
import train_weather as tw  # noqa: E402


class _ConstBooster:
    def __init__(self, val: float) -> None:
        self.val = float(val)
        self.calls: list[int] = []

    def predict(self, x):
        self.calls.append(len(x))
        return np.full(len(x), self.val, dtype=float)


def _write_mrms_npz(path: Path, *, refl_val: float, missing: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    la = np.linspace(col.LAT_MAX, col.LAT_MIN, 5, dtype=np.float32)
    lo = np.linspace(col.LON_MIN, col.LON_MAX, 6, dtype=np.float32)
    refl = np.full((5, 6), refl_val, dtype=np.float16)
    pr = np.zeros((5, 6), dtype=np.float16)
    pf = np.zeros((5, 6), dtype=np.int8)
    mesh = np.full((5, 6), np.nan if "mesh" in missing else 0.0, dtype=np.float16)
    np.savez_compressed(
        path,
        schema_version=np.int32(2),
        reflectivity=refl,
        precip_rate=pr,
        precip_flag=pf,
        mesh=mesh,
        lat=la,
        lon=lo,
        missing=np.array(missing, dtype=str),
    )


def test_f6_mrms_aux_retry_window_ages_out_missing_mesh_without_aging_out_missing_reflectivity(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        slot_old = dt.datetime(2026, 6, 20, 10, 0, tzinfo=dt.timezone.utc)
        p_aux_miss = tmp / "live" / "2026" / "06" / "20" / "mrms" / "20260620_1000.npz"
        _write_mrms_npz(p_aux_miss, refl_val=22.0, missing=["mesh"])

        # Backfill / 1-arg callers still see the slot as repairable
        assert col.mrms_slot_needs_refetch(p_aux_miss) is True
        # Live loop retries within the 90-minute auxiliary window
        assert col.mrms_slot_needs_refetch(
            p_aux_miss, slot=slot_old, now=slot_old + dt.timedelta(minutes=40), aux_retry_minutes=90
        ) is True
        # Once >= 90 min old and primary reflectivity is valid, live loop ages out missing aux GRIBs
        assert col.mrms_slot_needs_refetch(
            p_aux_miss, slot=slot_old, now=slot_old + dt.timedelta(minutes=90), aux_retry_minutes=90
        ) is False

        # Missing or all-NaN primary reflectivity MUST NEVER age out
        p_refl_miss = tmp / "refl_missing.npz"
        _write_mrms_npz(p_refl_miss, refl_val=float("nan"), missing=["reflectivity"])
        assert col.mrms_slot_needs_refetch(
            p_refl_miss, slot=slot_old, now=slot_old + dt.timedelta(minutes=240), aux_retry_minutes=90
        ) is True

        p_refl_nan = tmp / "refl_nan_unlisted.npz"
        _write_mrms_npz(p_refl_nan, refl_val=float("nan"), missing=["mesh"])
        assert col.mrms_slot_needs_refetch(
            p_refl_nan, slot=slot_old, now=slot_old + dt.timedelta(minutes=240), aux_retry_minutes=90
        ) is True

        # End-to-end live_mrms: an aged-out aux-only slot advances _mrms_watermark.json and clears degraded status
        monkeypatch.setattr(col, "DATA", tmp)
        monkeypatch.setattr(col, "MRMS_AUX_RETRY_MINUTES", 90)
        now = dt.datetime(2026, 6, 20, 11, 45, tzinfo=dt.timezone.utc)  # latest = 11:40 (100m after 10:00)
        col._save_mrms_watermark(
            {
                "updated_utc": "2026-06-20T09:55:00Z",
                "last_complete_slot_utc": "2026-06-20T09:50:00Z",
                "last_daily_gap_scan_day": "2026-06-20",
            }
        )
        # Pre-populate the full 3h live_mrms window (08:40..11:40) as complete, leaving 10:00 missing only "mesh"
        for i in range(-8, 11):
            sl = slot_old + dt.timedelta(minutes=10 * i)
            if sl == slot_old:
                continue
            _write_mrms_npz(col._mrms_slot_path(sl), refl_val=5.0, missing=[])

        fetch_calls: list[dt.datetime] = []

        def _unexpected_save(sl, out_f, refresh=False):
            fetch_calls.append(sl)
            return None

        monkeypatch.setattr(col, "mrms_slot_save", _unexpected_save)
        col.live_mrms(now)
        det = col._last_cycle_details["mrms"]
        assert fetch_calls == []
        assert det["aged_out_aux_only_slots"] == 1
        assert det["missing_slots"] == 0
        assert det["stale_slots"] == 0
        assert det["last_complete_slot_utc"] == "2026-06-20T11:40:00Z"
        assert col._load_mrms_watermark()["last_complete_slot_utc"] == "2026-06-20T11:40:00Z"
        overall, reasons = col.evaluate_collector_status(
            {
                "goes": {"consecutive_errors": 0, "status": "ok"},
                "asos": {"consecutive_errors": 0, "status": "ok"},
                "mrms": {"consecutive_errors": 0, "status": "ok", "details": det},
            }
        )
        assert overall == "ok"
        assert reasons == []


def test_f10_persistent_mqtt_publisher_reuses_client_guards_unconnected_and_supports_topic_opt_out(monkeypatch):
    for opt_out in ("", "  ", "none", "NONE", "off", "disabled", "0", "false"):
        assert col._normalize_mqtt_topic(opt_out) == ""
    assert col._normalize_mqtt_topic("weather-ml/heartbeat/collector") == "weather-ml/heartbeat/collector"

    class _FakePubInfo:
        rc = 0

    class _FakeClient:
        def __init__(self, cid: str) -> None:
            self.cid = cid
            self.connected = True
            self.on_connect = None
            self.on_disconnect = None
            self.connect_calls = 0
            self.loop_starts = 0
            self.loop_stops = 0
            self.disconnects = 0
            self.published: list[tuple[str, str, bool]] = []

        def username_pw_set(self, u, p=None):
            pass

        def reconnect_delay_set(self, min_delay=1, max_delay=120):
            pass

        def connect_async(self, host, port, keepalive=60):
            self.connect_calls += 1

        def loop_start(self):
            self.loop_starts += 1
            if self.connected and self.on_connect is not None:
                self.on_connect(self, None, None, 0)

        def loop_stop(self):
            self.loop_stops += 1

        def disconnect(self):
            self.disconnects += 1

        def is_connected(self) -> bool:
            return self.connected

        def publish(self, topic, payload="", qos=0, retain=False):
            if not self.connected:
                raise AssertionError("publish() called while client is disconnected")
            self.published.append((topic, payload, retain))
            return _FakePubInfo()

    class _FakeMqttMod:
        created: list[_FakeClient] = []

        def Client(self, client_id=""):
            c = _FakeClient(client_id)
            self.created.append(c)
            return c

    col._reset_mqtt_publisher()
    monkeypatch.setattr(col, "MQTT_HOST", "mqtt-broker.example.lan")
    monkeypatch.setattr(col, "MQTT_PORT", 1883)
    monkeypatch.setattr(col, "MQTT_USERNAME", "")
    monkeypatch.setattr(col, "MQTT_PASSWORD", "")
    try:
        fake_mod = _FakeMqttMod()
        # Opt-out topic never connects or publishes
        assert col._publish_mqtt_message("none", {"status": "ok"}, mqtt_mod=fake_mod) is False
        assert len(fake_mod.created) == 0

        # Three consecutive publishes reuse a single persistent background client
        assert col._publish_mqtt_message("weather-ml/heartbeat/collector", {"cycle": 1}, retain=True, mqtt_mod=fake_mod) is True
        assert col._publish_mqtt_message("weather-ml/heartbeat/collector", {"cycle": 2}, retain=True, mqtt_mod=fake_mod) is True
        assert col._publish_mqtt_message("weather-ml/alerts/collector", {"alert": 1}, retain=False, mqtt_mod=fake_mod) is True
        assert len(fake_mod.created) == 1
        cli = fake_mod.created[0]
        assert cli.connect_calls == 1
        assert cli.loop_starts == 1
        assert len(cli.published) == 3

        # Disconnected state returns False cleanly without invoking paho's publish()
        cli.connected = False
        if cli.on_disconnect is not None:
            cli.on_disconnect(cli, None, 1)
        assert col._publish_mqtt_message("weather-ml/heartbeat/collector", {"cycle": 3}, retain=True, mqtt_mod=fake_mod) is False
        assert len(cli.published) == 3
    finally:
        col._reset_mqtt_publisher()


def test_f3_archive_aware_rollup_score_pending_watermark_and_anomalies(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        logs_dir = Path(d) / "logs"
        forecasts_p = logs_dir / "inference_forecasts.jsonl"
        scores_p = logs_dir / "inference_scores.jsonl"
        anomalies_p = logs_dir / "inference_anomalies.jsonl"
        rollup_p = logs_dir / "inference_latest_rollup.json"
        monkeypatch.setattr(inf, "FORECASTS", forecasts_p)
        monkeypatch.setattr(inf, "SCORES", scores_p)
        monkeypatch.setattr(inf, "ANOMALIES", anomalies_p)
        monkeypatch.setattr(inf, "ROLLUP", rollup_p)
        monkeypatch.setattr(inf, "_EXISTING_ANOMALIES", None)

        now = dt.datetime(2026, 6, 25, 12, 0)
        old_start = dt.datetime(2026, 5, 1, 0, 0)
        recent_start = dt.datetime(2026, 6, 24, 0, 0)

        # Write 80 old (May 2026) and 150 recent (June 2026) forecasts + h30/h60 scores
        all_t0s: list[dt.datetime] = []
        for i in range(80):
            all_t0s.append(old_start + dt.timedelta(minutes=10 * i))
        for j in range(150):
            all_t0s.append(recent_start + dt.timedelta(minutes=10 * j))

        for idx, t0 in enumerate(all_t0s):
            inf.append_jsonl(
                forecasts_p,
                {
                    "created_utc": inf.iso(t0 + dt.timedelta(minutes=4)),
                    "t0_utc": inf.iso(t0),
                    "reason": "realtime",
                    "model": {"model_version": "v_arch_test"},
                    "persistence_as_issued": {"available": True, "lag_min": 0, "site_refl_max_t0": 5.0},
                    "advection_as_issued": {"available": True, "lag_min": 0, "site": {"site_refl_max_30": 5.0, "site_refl_max_60": 5.0}},
                    "stage1": {"y_refl_30": 6.0, "y_refl_60": 6.0},
                    "stage1_prob": {},
                    "pad": "f" * 450,
                },
            )
            for h in (30, 60):
                tgt = t0 + dt.timedelta(minutes=h)
                inf.append_jsonl(
                    scores_p,
                    {
                        "scored_utc": inf.iso(tgt + dt.timedelta(minutes=5)),
                        "t0_utc": inf.iso(t0),
                        "target_utc": inf.iso(tgt),
                        "horizon_min": h,
                        "forecast_reason": "realtime",
                        "model_version": "v_arch_test",
                        "mrms_persistence_lag_min": 0,
                        "actual_site_refl_max": 6.0,
                        "persistence_site_refl_max_t0": 5.0,
                        "advection_site_refl_max": 5.0,
                        "stage1_site_refl": {"pred": 6.0, "err": 0.0, "abs_err": 0.0, "persist_abs_err": 1.0, "advect_abs_err": 1.0},
                        "seq": idx,
                        "pad": "s" * 500,
                    },
                )

        # Rotate scores aggressively so older May scores move to logs/archive/inference_scores_202605.jsonl
        # while forecasts stay unrotated in active FORECASTS (simulating scores rotating ~3.5x sooner than forecasts!).
        rot_sc = inf.rotate_jsonl_if_needed(scores_p, now=now, max_bytes=65536, keep_days=30, min_keep_records=144)
        assert rot_sc["rotated"] is True
        assert rot_sc["archived_records"] == 160  # 80 old slots * 2 horizons
        assert (logs_dir / "archive" / "inference_scores_202605.jsonl").is_file()

        # score_pending() MUST see the 160 archived May scores and NOT re-score any of the 80 May forecasts still in active FORECASTS
        p_dummy = Path(d) / "dummy.npz"
        mrms_all = {t0 + dt.timedelta(minutes=h): p_dummy for t0 in all_t0s for h in (30, 60)}
        monkeypatch.setattr(inf, "utcnow", lambda: now)
        rescored = inf.score_pending(mrms_all)
        assert rescored == []

        # Now rotate forecasts and anomalies as well and verify rollup() + anomaly deduplication span archives + active files
        rot_fc = inf.rotate_jsonl_if_needed(forecasts_p, now=now, max_bytes=65536, keep_days=30, min_keep_records=144)
        assert rot_fc["rotated"] is True
        assert rot_fc["archived_records"] == 80

        arch_anom_dir = logs_dir / "archive"
        arch_anom_dir.mkdir(parents=True, exist_ok=True)
        archived_t0 = old_start
        archived_key = inf.anomaly_key("stale_goes", t0=archived_t0)
        (arch_anom_dir / "inference_anomalies_202605.jsonl").write_text(
            json.dumps(
                {
                    "timestamp_utc": inf.iso(archived_t0),
                    "t0_utc": inf.iso(archived_t0),
                    "horizon_min": None,
                    "severity": "warning",
                    "kind": "stale_goes",
                    "details": {"age_min": 45},
                    "key": archived_key,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        inf.anomaly("stale_goes", "warning", {"age_min": 45}, t0=archived_t0)
        assert not anomalies_p.exists()  # deduplicated against archived shard!

        doc = inf.rollup("ok", None, {}, now_override=now)
        assert doc["forecasts_total"] == 230
        assert doc["anomalies_all_time"] == 1
        assert doc["scores_all_time"]["h30"]["n"] == 230
        assert doc["scores_all_time"]["h60"]["n"] == 230


def test_f8_stage1_trains_and_dispatches_direct_prob_fallback_classifiers_with_legacy_compat():
    import lightgbm as lgb

    with tempfile.TemporaryDirectory() as d:
        s1_dir = Path(d) / "stage1_lgbm"
        s1_dir.mkdir(parents=True, exist_ok=True)
        fcols = list(tw.STAGE1_FEATURE_COLUMNS)
        dfcols = list(tw.STAGE1_DIRECT_FEATURE_COLUMNS)

        rng = np.random.default_rng(42)
        n_rows = 24
        X_base = pd.DataFrame(rng.normal(0.0, 0.1, size=(n_rows, len(fcols))), columns=fcols)
        y_bin = np.array([0, 1] * (n_rows // 2), dtype=int)
        groups = np.array([f"g{i % 4}" for i in range(n_rows)], dtype=str)

        # Train one full-feature booster and one direct-feature-only booster + calibrators, matching train_stage1_models
        clf_kw = dict(objective="binary", n_estimators=8, num_leaves=4, min_child_samples=2, random_state=7, verbose=-1)
        cal_full, _ = tw._fit_oof_platt_calibrator(X_base[fcols], y_bin, groups, clf_kw, smoke=True)
        clf_full = lgb.LGBMClassifier(**clf_kw).fit(X_base[fcols], y_bin)
        cal_dir, _ = tw._fit_oof_platt_calibrator(X_base[dfcols], y_bin, groups, clf_kw, smoke=True)
        clf_dir = lgb.LGBMClassifier(**clf_kw).fit(X_base[dfcols], y_bin)

        reg = lgb.LGBMRegressor(n_estimators=5, num_leaves=3, min_child_samples=2, random_state=7, verbose=-1)
        reg.fit(X_base[fcols], np.zeros(n_rows))
        dreg = lgb.LGBMRegressor(n_estimators=5, num_leaves=3, min_child_samples=2, random_state=7, verbose=-1)
        dreg.fit(X_base[dfcols], np.full(n_rows, 12.0))

        tw.atomic_lgb_save(reg.booster_, s1_dir / "y_refl_30.txt")
        tw.atomic_lgb_save(dreg.booster_, s1_dir / "direct_y_refl_30.txt")
        tw.atomic_lgb_save(clf_full.booster_, s1_dir / "prob_refl35_25km_30.txt")
        tw.atomic_lgb_save(clf_dir.booster_, s1_dir / "direct_prob_refl35_25km_30.txt")
        tw.atomic_write_json(s1_dir / "feature_columns.json", fcols)
        tw.atomic_write_json(s1_dir / "direct_feature_columns.json", dfcols)
        tw.atomic_write_json(
            s1_dir / "schema_meta.json",
            {
                "schema_version": 3,
                "schema_hash": tw.stage1_schema_hash(fcols),
                "target_mode": "advection_residual",
                "direct_feature_columns": dfcols,
                "prob_calibrators": {"prob_refl35_25km_30": cal_full},
                "direct_prob_calibrators": {"prob_refl35_25km_30": cal_dir},
                "prob_thresholds": {"prob_refl35_25km_30": 0.5},
                "direct_prob_thresholds": {"prob_refl35_25km_30": 0.5},
            },
        )

        bundle = tw.load_stage1_bundle(s1_dir)
        assert "prob_refl35_25km_30" in bundle["prob_models"]
        assert "prob_refl35_25km_30" in bundle["direct_prob_models"]

        # Swap sentinel boosters into loaded bundle to verify exact row-level routing + calibration
        full_b = _ConstBooster(0.10)
        dir_b = _ConstBooster(0.85)
        bundle["prob_models"]["prob_refl35_25km_30"] = full_b
        bundle["direct_prob_models"]["prob_refl35_25km_30"] = dir_b
        bundle["prob_calibrators"]["prob_refl35_25km_30"] = {"a": 1.0, "b": 0.0}
        bundle["direct_prob_calibrators"]["prob_refl35_25km_30"] = {"a": 1.0, "b": 0.0}

        df_pred = pd.DataFrame(np.zeros((2, len(fcols)), dtype=float), columns=fcols)
        # Row 0: radar present; Row 1: no causal radar (all anchor columns NaN)
        for rcol in ("radar_site_max_t0", "radar_ring_0_25km_max_t0", "radar_advect_site_refl_30", "radar_advect_site_refl_25km_30"):
            if rcol in df_pred.columns:
                df_pred.loc[0, rcol] = 18.0
                df_pred.loc[1, rcol] = np.nan

        preds, probs = tw.predict_stage1_df(bundle, df_pred)
        assert full_b.calls == [1]
        assert dir_b.calls == [1]
        assert abs(float(probs["prob_refl35_25km_30"][0]) - 0.10) < 1e-6
        assert abs(float(probs["prob_refl35_25km_30"][1]) - 0.85) < 1e-6
        assert abs(float(preds["y_refl_30"][1]) - 12.0) < 1e-3

        # Legacy checkpoint compatibility: when direct_prob_models is empty, fallback cleanly to prob_models
        bundle["direct_prob_models"] = {}
        _, probs_legacy = tw.predict_stage1_df(bundle, df_pred)
        assert np.allclose(probs_legacy["prob_refl35_25km_30"], [0.10, 0.10])


def test_f7_partial_promotion_merges_retained_incumbent_metrics_in_active_summary():
    with tempfile.TemporaryDirectory() as d:
        ckpt = Path(d) / "checkpoints"
        inc_dir = ckpt / "runs" / "run_inc"
        cand_dir = ckpt / "runs" / "run_cand"
        for rd in (inc_dir, cand_dir):
            (rd / "stage1_lgbm").mkdir(parents=True, exist_ok=True)
            (rd / "stage2_unet").mkdir(parents=True, exist_ok=True)
            (rd / "stage1_lgbm" / "feature_columns.json").write_text("[]", encoding="utf-8")
            (rd / "stage1_lgbm" / "y_refl_30.txt").write_text("stub", encoding="utf-8")
            (rd / "stage2_unet" / "best.pt").write_bytes(b"stub_off")
            (rd / "stage2_unet" / "best_online.pt").write_bytes(b"stub_on")

        inc_summary = {
            "run_id": "run_inc",
            "primary_scorecard": {
                "active_tier": "25km_35dbz",
                "primary_bss_vs_advection": 0.11,
                "site_25km_p30": {"rmse": 6.1},
                "stage2_experimental": {"track": "offline_satellite", "refl_p30_rmse": 4.1},
                "stage2_online": {"track": "online_radar_residual", "refl_p30_rmse": 3.2},
            },
            "stage1_lgbm": {"targets": {"y_refl_30": {"rmse": 6.1}}},
            "stage2_unet": {
                "experimental": False,
                "val_metrics": {"refl_p30": {"rmse": 4.1}},
                "best_checkpoint": str(inc_dir / "stage2_unet" / "best.pt"),
                "best_online_checkpoint": str(inc_dir / "stage2_unet" / "best_online.pt"),
                "online_track": {"trained": True, "val_metrics": {"refl_p30": {"rmse": 3.2}}},
            },
            "promotion": {"promoted": True, "reason": "bootstrap_promoted"},
            "best_checkpoints": {
                "stage1": [str(inc_dir / "stage1_lgbm" / "y_refl_30.txt")],
                "stage2": str(inc_dir / "stage2_unet" / "best.pt"),
                "stage2_online": str(inc_dir / "stage2_unet" / "best_online.pt"),
            },
        }
        tw.promote_staged_run(
            "run_inc",
            inc_dir,
            None,
            promote_stage1=True,
            promote_stage2=True,
            promote_stage2_online=True,
            summary_obj=inc_summary,
            ckpt_root=ckpt,
        )

        # Partial promotion: Stage 1 wins (RMSE 4.8, BSS 0.24), while Stage 2 offline (7.9) & online (6.5) lose and hold run_inc
        cand_summary = {
            "run_id": "run_cand",
            "primary_scorecard": {
                "active_tier": "25km_35dbz",
                "primary_bss_vs_advection": 0.24,
                "site_25km_p30": {"rmse": 4.8},
                "stage2_experimental": {"track": "offline_satellite", "refl_p30_rmse": 7.9},
                "stage2_online": {"track": "online_radar_residual", "refl_p30_rmse": 6.5},
            },
            "stage1_lgbm": {"targets": {"y_refl_30": {"rmse": 4.8}}},
            "stage2_unet": {
                "experimental": False,
                "val_metrics": {"refl_p30": {"rmse": 7.9}},
                "best_checkpoint": str(cand_dir / "stage2_unet" / "best.pt"),
                "best_online_checkpoint": str(cand_dir / "stage2_unet" / "best_online.pt"),
                "online_track": {"trained": True, "val_metrics": {"refl_p30": {"rmse": 6.5}}},
            },
            "promotion": {"promoted": True, "stage1_promoted": True, "stage2_promoted": False, "stage2_online_promoted": False},
            "best_checkpoints": {
                "stage1": [str(cand_dir / "stage1_lgbm" / "y_refl_30.txt")],
                "stage2": str(cand_dir / "stage2_unet" / "best.pt"),
                "stage2_online": str(cand_dir / "stage2_unet" / "best_online.pt"),
            },
        }
        tw.promote_staged_run(
            "run_cand",
            cand_dir,
            "run_inc",
            promote_stage1=True,
            promote_stage2=False,
            promote_stage2_online=False,
            summary_obj=cand_summary,
            ckpt_root=ckpt,
        )

        run_saved = json.loads((cand_dir / "summary.json").read_text(encoding="utf-8"))
        active_saved = json.loads((ckpt / "active_summary.json").read_text(encoding="utf-8"))

        # Run directory summary preserves candidate's unmerged evaluation
        assert run_saved["stage2_unet"]["val_metrics"]["refl_p30"]["rmse"] == 7.9
        assert run_saved["stage2_unet"]["online_track"]["val_metrics"]["refl_p30"]["rmse"] == 6.5

        # active_summary.json merges promoted Stage 1 (run_cand) with held incumbent Stage 2 offline & online (run_inc)
        assert active_saved["active_component_run_ids"] == {
            "stage1": "run_cand",
            "stage2": "run_inc",
            "stage2_online": "run_inc",
        }
        assert active_saved["stage1_lgbm"]["targets"]["y_refl_30"]["rmse"] == 4.8
        assert active_saved["primary_scorecard"]["primary_bss_vs_advection"] == 0.24
        assert active_saved["stage2_unet"]["val_metrics"]["refl_p30"]["rmse"] == 4.1
        assert active_saved["stage2_unet"]["online_track"]["val_metrics"]["refl_p30"]["rmse"] == 3.2
        assert active_saved["primary_scorecard"]["stage2_experimental"]["refl_p30_rmse"] == 4.1
        assert active_saved["primary_scorecard"]["stage2_online"]["refl_p30_rmse"] == 3.2
        assert active_saved["best_checkpoints"]["stage2"] == str(inc_dir / "stage2_unet" / "best.pt")
        assert active_saved["best_checkpoints"]["stage2_online"] == str(inc_dir / "stage2_unet" / "best_online.pt")

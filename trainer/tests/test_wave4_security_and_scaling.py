"""Wave 4 security hardening (F11: M1-M4, L1-L15), F5 timing, F4 LazyRadarFrameStore, F7 25km gating, and F8 Stage 2 scoring."""
from __future__ import annotations

import datetime as dt
import http.server
import io
import json
import os
import pickle
import sys
import tempfile
import threading
import zipfile
from pathlib import Path
from urllib.request import Request, build_opener

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "trainer" / "src"))
sys.path.insert(0, str(REPO_ROOT / "collector"))

os.environ.setdefault("SURFACE_STATIONS", "AAAA")

import collector as col  # noqa: E402
import infer_live as inf  # noqa: E402
import notify as ntf  # noqa: E402
import train_weather as tw  # noqa: E402
import wm_config as cfg  # noqa: E402


class _UntrustedPicklePayload:
    """Custom class whose unpickling would invoke arbitrary callables if weights_only=False were ever used."""

    def __reduce__(self):
        return (eval, ("1 + 1",))


class _FixedBooster:
    def __init__(self, val: float) -> None:
        self.val = float(val)

    def predict(self, x):
        return np.full(len(x), self.val, dtype=float)


def _write_synthetic_mrms_npz(
    path: Path,
    *,
    refl_val: float,
    prate_val: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    la = np.linspace(cfg.LAT_MAX, cfg.LAT_MIN, tw.NLAT, dtype=np.float32)
    lo = np.linspace(cfg.LON_MIN, cfg.LON_MAX, tw.NLON, dtype=np.float32)
    refl = np.full((tw.NLAT, tw.NLON), refl_val, dtype=np.float16)
    pr = np.full((tw.NLAT, tw.NLON), prate_val, dtype=np.float16)
    pf = np.zeros((tw.NLAT, tw.NLON), dtype=np.int8)
    mesh = np.zeros((tw.NLAT, tw.NLON), dtype=np.float16)
    np.savez_compressed(
        path,
        schema_version=np.int32(2),
        reflectivity=refl,
        precip_rate=pr,
        precip_flag=pf,
        mesh=mesh,
        lat=la,
        lon=lo,
        missing=np.array([], dtype=str),
    )


def test_m1_and_l4_safe_torch_load_and_ckpt_path_confinement():
    import torch

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # 1. New format: plain float lists for g_mean / g_std
        p_new = tmp / "new_ckpt.pt"
        torch.save(
            {
                "epoch": 3,
                "in_channels": 28,
                "out_channels": 7,
                "g_mean": [0.1] * 7,
                "g_std": [1.0] * 7,
                "model": {"w": torch.ones(2, 2)},
            },
            p_new,
        )
        ck_new = tw.safe_torch_load(p_new)
        assert ck_new["g_mean"] == [0.1] * 7
        assert torch.equal(ck_new["model"]["w"], torch.ones(2, 2))

        # 2. Legacy format: 7-element float32 NumPy arrays saved inside checkpoint dict
        p_leg = tmp / "legacy_numpy_ckpt.pt"
        torch.save(
            {
                "epoch": 2,
                "g_mean": np.linspace(0.0, 1.0, 7, dtype=np.float32),
                "g_std": np.ones(7, dtype=np.float32),
                "model": {"w": torch.zeros(2, 2)},
            },
            p_leg,
        )
        ck_leg = tw.safe_torch_load(p_leg)
        assert isinstance(ck_leg["g_mean"], np.ndarray)
        assert ck_leg["g_mean"].shape == (7,)

        # 3. Untrusted arbitrary pickle object MUST be blocked under weights_only=True
        p_evil = tmp / "untrusted.pt"
        torch.save({"evil": _UntrustedPicklePayload()}, p_evil)
        with pytest.raises((pickle.UnpicklingError, RuntimeError)):
            tw.safe_torch_load(p_evil)

        # 4. L4: _resolve_ckpt_rel confines pointers strictly inside ckpt_root
        ckpt_root = tmp / "checkpoints"
        ckpt_root.mkdir()
        assert tw._resolve_ckpt_rel(ckpt_root, "runs/r1/stage2_unet/best.pt") == (
            ckpt_root / "runs" / "r1" / "stage2_unet" / "best.pt"
        )
        for bad_ptr in (
            "",
            ".",
            "../outside.pt",
            "runs/../../outside.pt",
            "/etc/passwd",
            r"C:\Windows\System32\evil.pt",
            r"\\evil-server\share\best.pt",
        ):
            assert tw._resolve_ckpt_rel(ckpt_root, bad_ptr) is None


def test_l5_and_l13_npz_archive_guard_and_fail_closed_prune_run_dirs():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # Valid small .npz passes
        ok_npz = tmp / "ok.npz"
        np.savez_compressed(ok_npz, a=np.zeros((4, 4), dtype=np.float32))
        tw._check_safe_npz_file(ok_npz)

        # Embedded .pkl member is rejected before numpy touches it
        pkl_npz = tmp / "has_pickle.npz"
        with zipfile.ZipFile(pkl_npz, "w") as zf:
            zf.writestr("payload.pkl", b"not-allowed")
        with pytest.raises(ValueError, match="pickle"):
            tw._check_safe_npz_file(pkl_npz)

        # Oversized uncompressed byte total is rejected (zip-bomb guard)
        bomb_npz = tmp / "oversized.npz"
        buf = io.BytesIO()
        np.save(buf, np.zeros((128, 128), dtype=np.float32))
        with zipfile.ZipFile(bomb_npz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("arr.npy", buf.getvalue())
        with pytest.raises(ValueError, match="uncompressed"):
            tw._check_safe_npz_file(bomb_npz, max_uncompressed_bytes=1024)

        # L13: prune_run_dirs fails closed if current.json is unreadable or yields no protected run IDs
        ckpt_root = tmp / "checkpoints"
        runs_dir = ckpt_root / "runs"
        for i in range(4):
            rd = runs_dir / f"20260620_0{i}0000"
            rd.mkdir(parents=True)
            (rd / "summary.json").write_text(json.dumps({"smoke_test": False}), encoding="utf-8")

        (ckpt_root / "current.json").write_text("{corrupt-json", encoding="utf-8")
        assert tw.prune_run_dirs(ckpt_root, keep_full=1) == []
        assert len(list(runs_dir.iterdir())) == 4

        (ckpt_root / "current.json").write_text("{}", encoding="utf-8")
        assert tw.prune_run_dirs(ckpt_root, keep_full=1) == []
        assert len(list(runs_dir.iterdir())) == 4


def test_m4_l3_and_l11_secret_files_redaction_url_validation_and_redirect_stripping(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        sec_f = tmp / "notify_token.secret"
        sec_f.write_text("file-backed-secret-val\n", encoding="utf-8")
        monkeypatch.delenv("WEATHER_ML_NOTIFY_TOKEN", raising=False)
        monkeypatch.setenv("WEATHER_ML_NOTIFY_TOKEN_FILE", str(sec_f))
        assert ntf._secret_env("WEATHER_ML_NOTIFY_TOKEN") == "file-backed-secret-val"
        assert col._secret_env("WEATHER_ML_NOTIFY_TOKEN") == "file-backed-secret-val"

        # L11: redact_alert_text scrubs URL userinfo, UNC shares, OS home directories, and data-root paths
        fake_home = "/" + "home" + "/" + "deployuser" + "/data/live/slot.npz"
        fake_win = "C:\\" + "Users" + "\\" + "deployuser" + "\\weather-ml\\logs\\err.txt"
        raw_msg = (
            f"Failed fetching https://svcuser:topsecret@broker.example.invalid/hook "
            f"from \\\\nasbox\\weather_share\\file.npz and {fake_home} and {fake_win}"
        )
        scrubbed_ntf = ntf.redact_alert_text(raw_msg)
        scrubbed_col = col.redact_alert_text(raw_msg)
        for scrubbed in (scrubbed_ntf, scrubbed_col):
            assert "topsecret" not in scrubbed
            assert "deployuser" not in scrubbed
            assert "nasbox" not in scrubbed

        # L3: scheme allowlist and WEATHER_ML_NOTIFY_REQUIRE_HTTPS
        ok_f, _ = ntf._validate_notify_url("file:///etc/passwd", auth_configured=False)
        assert not ok_f
        ok_loop, _ = ntf._validate_notify_url("http://127.0.0.1:8123/hook", auth_configured=True)
        assert ok_loop

        monkeypatch.setenv("WEATHER_ML_NOTIFY_REQUIRE_HTTPS", "1")
        ok_plain, reason_plain = ntf._validate_notify_url("http://ntfy.example.invalid/topic", auth_configured=True)
        assert not ok_plain and "HTTPS" in reason_plain.upper()

        # L3: _SafeNotifyRedirectHandler blocks https->http downgrades and strips Authorization across origins
        handler = ntf._SafeNotifyRedirectHandler()
        https_req = Request(
            "https://hooks.example.invalid/start",
            headers={"Authorization": "Bearer tok"},
            method="POST",
        )
        with pytest.raises(Exception):
            handler.redirect_request(
                https_req, None, 302, "Found", {}, "http://hooks.example.invalid/downgraded"
            )

        # Verify end-to-end redirect header stripping between two local ephemeral ports (distinct host:port origins)
        seen_dest_headers: dict[str, str] = {}

        class _DestHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen_dest_headers.update({k.lower(): v for k, v in self.headers.items()})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def do_POST(self):
                return self.do_GET()

            def log_message(self, *args):
                pass

        dest_srv = http.server.HTTPServer(("127.0.0.1", 0), _DestHandler)
        dest_port = dest_srv.server_address[1]

        class _RedirHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(303)
                self.send_header("Location", f"http://127.0.0.1:{dest_port}/landed")
                self.end_headers()

            def log_message(self, *args):
                pass

        redir_srv = http.server.HTTPServer(("127.0.0.1", 0), _RedirHandler)
        redir_port = redir_srv.server_address[1]

        t1 = threading.Thread(target=dest_srv.handle_request, daemon=True)
        t2 = threading.Thread(target=redir_srv.handle_request, daemon=True)
        t1.start()
        t2.start()
        try:
            opener = build_opener(col._SafeNotifyRedirectHandler())
            req = Request(
                f"http://127.0.0.1:{redir_port}/initial",
                data=b"hello",
                headers={"Authorization": "Bearer tok123"},
                method="POST",
            )
            with opener.open(req, timeout=5) as resp:
                assert resp.status == 200
            assert "authorization" not in seen_dest_headers
        finally:
            redir_srv.server_close()
            dest_srv.server_close()


def test_f5_l1_and_l2_timing_defaults_event_validation_and_mqtt_station_hardening(monkeypatch):
    # F5 timing alignment defaults
    assert col.LIVE_ALIGN_OFFSET_SEC == 330
    assert inf.STALE_GOES_MIN == 25

    # L2: validate_event_entry blocks path traversal, invalid satellite IDs, and out-of-range hours
    valid_ev = col.validate_event_entry(
        {"name": "2025-07-14_storm-01", "start": "2025-07-14T12:00:00Z", "hours": 12, "sat": 19}
    )
    assert valid_ev["name"] == "2025-07-14_storm-01"
    for bad_ev in (
        {"name": "../escape", "start": "2025-07-14T12:00:00Z", "hours": 6, "sat": 19},
        {"name": "a/b", "start": "2025-07-14T12:00:00Z", "hours": 6, "sat": 19},
        {"name": ".hidden", "start": "2025-07-14T12:00:00Z", "hours": 6, "sat": 19},
        {"name": "ok_name", "start": "2025-07-14T12:00:00Z", "hours": 6, "sat": 99},
        {"name": "ok_name", "start": "2025-07-14T12:00:00Z", "hours": 0, "sat": 19},
        {"name": "ok_name", "start": "2025-07-14T12:00:00Z", "hours": 999, "sat": 19},
        {"name": "ok_name", "start": "not-a-date", "hours": 6, "sat": 19},
    ):
        with pytest.raises(ValueError):
            col.validate_event_entry(bad_ev)

    # L1: MQTT subscriber topic allowlist, reserved-key blocking, payload size cap, field cap, and valid eventDate
    class _Msg:
        def __init__(self, topic: str, payload: bytes) -> None:
            self.topic = topic
            self.payload = payload

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        monkeypatch.setattr(col, "DATA", tmp)
        monkeypatch.setattr(col, "MQTT_STATION_ID", "STATION1")
        monkeypatch.setattr(col, "MQTT_FLUSH_DELAY", 3600.0)
        monkeypatch.setattr(col, "MQTT_MAX_PAYLOAD_BYTES", 64)
        monkeypatch.setattr(col, "MQTT_MAX_FIELDS", 16)
        with col._station_lock:
            if col._station.get("timer"):
                col._station["timer"].cancel()
            col._station.update({"event": None, "fields": {}, "field_ts": {}, "timer": None, "written": set()})

        try:
            # Invalid eventDate must be rejected
            col._station_on_message(None, None, _Msg("homeassistant/sensor/S/eventDate/state", b"../../bad"), recv_mono=10.0)
            assert col._station["event"] is None

            # Reserved keys cannot be injected via sensor name
            col._station_on_message(None, None, _Msg("homeassistant/sensor/S/station_id/state", b"SPOOF"), recv_mono=10.0)
            col._station_on_message(None, None, _Msg("homeassistant/sensor/S/received_utc/state", b"1999"), recv_mono=10.0)
            assert "station_id" not in col._station["fields"]
            assert "received_utc" not in col._station["fields"]

            # Oversized payload and control characters are rejected
            col._station_on_message(None, None, _Msg("homeassistant/sensor/S/temperatureOutdoor/state", b"7" * 80), recv_mono=10.0)
            col._station_on_message(None, None, _Msg("homeassistant/sensor/S/temperatureOutdoor/state", b"72.0\nFORGED"), recv_mono=10.0)
            assert "temperatureOutdoor" not in col._station["fields"]

            # Valid sensor + valid eventDate + field cap enforcement
            col._station_on_message(None, None, _Msg("homeassistant/sensor/S/temperatureOutdoor/state", b"71.5"), recv_mono=10.0)
            col._station_on_message(None, None, _Msg("homeassistant/sensor/S/eventDate/state", b"2026-06-20T12:00:00Z"), recv_mono=11.0)
            for idx in range(30):
                col._station_on_message(None, None, _Msg(f"homeassistant/sensor/S/extra_{idx}/state", b"1"), recv_mono=11.0)
            assert len(col._station["fields"]) <= 16

            col._station_flush("2026-06-20T12:00:00Z", now_mono=12.0)
            out_jsonl = tmp / "live" / "2026" / "06" / "20" / "local_station.jsonl"
            assert out_jsonl.is_file()
            rec = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
            assert rec["station_id"] == "STATION1"
            assert rec["temperatureOutdoor"] == 71.5
        finally:
            with col._station_lock:
                if col._station.get("timer"):
                    col._station["timer"].cancel()
                col._station["timer"] = None


def test_f4_lazy_radar_frame_store_lru_pickling_and_content_keyed_spatial_stats(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        monkeypatch.setattr(tw, "FRAME_CACHE", tmp / "frame_cache")
        keys = []
        for idx, val in enumerate((5.0, 22.0, 38.0, 48.0)):
            p = tmp / "mrms" / f"20260620_10{idx}0.npz"
            _write_synthetic_mrms_npz(p, refl_val=val, prate_val=float(idx))
            keys.append((p, "mrms"))

        store = tw.LazyRadarFrameStore(keys, max_ram_frames=2)
        cmap = store.warm_ssd(workers=2)
        assert len(cmap) == 4
        assert store.resident_frames == 0

        f0 = store[keys[0]]
        f1 = store[keys[1]]
        f2 = store[keys[2]]
        assert store.resident_frames == 2  # bounded at max_ram_frames=2!
        _ = store[keys[2]]
        assert store.hits >= 1

        # Round-trip pickling for Windows spawn DataLoader workers drops live Lock/LRU cleanly
        restored = pickle.loads(pickle.dumps(store))
        assert len(restored) == 4
        assert restored.resident_frames == 0
        assert float(restored[keys[3]]["site_refl_max"]) == pytest.approx(48.0, abs=0.5)

        # Safe memoization in _extract_radar_spatial_stats:
        # 1) distinct _cache_key frames never collide
        memo: dict = {}
        s0 = tw._extract_radar_spatial_stats(f0, memo)
        s2 = tw._extract_radar_spatial_stats(f2, memo)
        assert s0["site"][0] != s2["site"][0]

        # 2) un-keyed ephemeral dicts never collide even if mutated at the exact same id(d)!
        ephemeral = {
            "refl": np.full((tw.OUT_H, tw.OUT_W), 8.0, dtype=np.float32),
            "site_refl_valid": np.float32(1.0),
            "site_refl_max": np.float32(8.0),
        }
        e_first = tw._extract_radar_spatial_stats(ephemeral, memo)
        ephemeral.pop("_spatial_stats", None)
        ephemeral["refl"] = np.full((tw.OUT_H, tw.OUT_W), 44.0, dtype=np.float32)
        ephemeral["site_refl_max"] = np.float32(44.0)
        e_second = tw._extract_radar_spatial_stats(ephemeral, memo)
        assert e_first["site"][0] == pytest.approx(8.0, abs=1e-3)
        assert e_second["site"][0] == pytest.approx(44.0, abs=1e-3)


def test_f7_part2_stage1_composite_and_paired_bootstrap_include_25km_multiscale_targets():
    eval_doc = {
        "targets": {
            "y_refl_30": {
                "rmse": 4.0,
                "wet_only": {"n": 10, "rmse": 5.0},
                "persistence_baseline": {"rmse": 6.0},
                "advection_baseline": {"rmse": 5.5},
            },
            "y_refl_60": {
                "rmse": 6.0,
                "wet_only": {"n": 10, "rmse": 7.0},
                "persistence_baseline": {"rmse": 8.0},
                "advection_baseline": {"rmse": 7.5},
            },
        },
        "multiscale_targets": {
            "y_refl_25km_30": {
                "rmse": 10.0,
                "wet_only": {"n": 10, "rmse": 11.0},
                "persistence_baseline": {"rmse": 7.0},
                "advection_baseline": {"rmse": 6.5},
            },
            "y_refl_25km_60": {
                "rmse": 12.0,
                "wet_only": {"n": 10, "rmse": 13.0},
                "persistence_baseline": {"rmse": 9.0},
                "advection_baseline": {"rmse": 8.5},
            },
        },
    }
    # Composite averages across all 4 targets (50km +30/+60 and 25km +30/+60): (4+6+10+12)/4 = 8.0
    assert tw._composite_s1_rmse(eval_doc) == pytest.approx(8.0)
    assert tw._composite_s1_wet_rmse(eval_doc) == pytest.approx(9.0)
    assert tw._composite_s1_persistence_rmse(eval_doc) == pytest.approx(7.5)
    assert tw._composite_s1_advection_rmse(eval_doc) == pytest.approx(7.0)

    # Legacy 50km-only incumbent pairs fairly over common targets {y_refl_30, y_refl_60}
    inc_50_only = {"targets": eval_doc["targets"]}
    common = tw._available_s1_refl_targets(eval_doc) & tw._available_s1_refl_targets(inc_50_only)
    assert common == {"y_refl_30", "y_refl_60"}
    assert tw._composite_s1_rmse(eval_doc, target_filter=common) == pytest.approx(5.0)

    # Paired group bootstrap catches a candidate that slightly improves 50 km RMSE while badly regressing 25 km RMSE
    fcols = list(tw.STAGE1_FEATURE_COLUMNS)
    rows = []
    for g_idx in range(5):
        for k in range(4):
            r = {c: 0.0 for c in fcols}
            r.update(
                {
                    "group": f"g{g_idx}",
                    "radar_site_max_t0": 20.0,
                    "y_refl_30": 20.0,
                    "y_refl_60": 20.0,
                    "y_refl_25km_30": 20.0,
                    "y_refl_25km_60": 20.0,
                }
            )
            rows.append(r)
    eval_df = pd.DataFrame(rows)

    def _bundle(err_50: float, err_25: float) -> dict:
        return {
            "models": {
                "y_refl_30": _FixedBooster(20.0 + err_50),
                "y_refl_60": _FixedBooster(20.0 + err_50),
            },
            "direct_models": {},
            "multiscale_models": {
                "y_refl_25km_30": _FixedBooster(20.0 + err_25),
                "y_refl_25km_60": _FixedBooster(20.0 + err_25),
            },
            "direct_multiscale_models": {},
            "prob_models": {},
            "direct_prob_models": {},
            "feat_cols": fcols,
            "direct_feat_cols": list(tw.STAGE1_DIRECT_FEATURE_COLUMNS),
            "target_mode": "direct",
            "prob_calibrators": {},
            "direct_prob_calibrators": {},
        }

    cand_b = _bundle(err_50=0.8, err_25=9.0)  # 50km slightly better (0.8 vs 1.0), 25km severely worse (9.0 vs 1.0)
    inc_b = _bundle(err_50=1.0, err_25=1.0)
    boot = tw._stage1_paired_group_bootstrap(cand_b, inc_b, eval_df, eval_df)
    assert boot["available"] is True
    assert boot["point_cand_rmse"] > boot["point_ref_rmse"]
    assert boot["rmse_diff_ci95"][0] > 0.0  # lower bound > 0 proves statistically significant regression!


def test_f8_part2_live_stage2_prate_and_spatial_exceedance_scoring_and_rollup(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        logs_dir = tmp / "logs"
        preds_dir = tmp / "preds"
        logs_dir.mkdir(parents=True)
        preds_dir.mkdir(parents=True)

        monkeypatch.setattr(tw, "FRAME_CACHE", tmp / "frame_cache")
        monkeypatch.setattr(inf, "LOGS", logs_dir)
        monkeypatch.setattr(inf, "FORECASTS", logs_dir / "inference_forecasts.jsonl")
        monkeypatch.setattr(inf, "SCORES", logs_dir / "inference_scores.jsonl")
        monkeypatch.setattr(inf, "ANOMALIES", logs_dir / "inference_anomalies.jsonl")
        monkeypatch.setattr(inf, "ROLLUP", logs_dir / "inference_latest_rollup.json")
        monkeypatch.setattr(inf, "PREDS", preds_dir)

        t0 = dt.datetime(2026, 6, 20, 12, 0)
        t30 = t0 + dt.timedelta(minutes=30)
        t60 = t0 + dt.timedelta(minutes=60)
        now = t0 + dt.timedelta(minutes=75)

        m0 = tmp / "mrms" / "20260620_1200.npz"
        m30 = tmp / "mrms" / "20260620_1230.npz"
        m60 = tmp / "mrms" / "20260620_1300.npz"
        _write_synthetic_mrms_npz(m0, refl_val=12.0, prate_val=1.0)
        _write_synthetic_mrms_npz(m30, refl_val=28.0, prate_val=6.0)
        _write_synthetic_mrms_npz(m60, refl_val=38.0, prate_val=10.0)
        mrms_map = {t0: m0, t30: m30, t60: m60}

        pred_npz = preds_dir / "20260620_1200.npz"
        hw = (tw.OUT_H, tw.OUT_W)
        np.savez_compressed(
            pred_npz,
            refl_p30=np.full(hw, 27.0, dtype=np.float16),
            refl_p60=np.full(hw, 37.0, dtype=np.float16),
            prate_p30=np.full(hw, 5.5, dtype=np.float16),
            adv_refl_p30=np.full(hw, 14.0, dtype=np.float16),
            adv_refl_p60=np.full(hw, 14.0, dtype=np.float16),
            adv_prate_p30=np.full(hw, 1.5, dtype=np.float16),
            prob_refl20_p30=np.full(hw, 0.85, dtype=np.float16),
            prob_refl35_p30=np.full(hw, 0.15, dtype=np.float16),
            prob_refl20_p60=np.full(hw, 0.90, dtype=np.float16),
            prob_refl35_p60=np.full(hw, 0.80, dtype=np.float16),
        )

        fc_rec = {
            "created_utc": inf.iso(t0 + dt.timedelta(minutes=7)),
            "t0_utc": inf.iso(t0),
            "reason": "realtime",
            "model": {"model_version": "run_test_f8"},
            "persistence_as_issued": {
                "available": True,
                "slot_utc": inf.iso(t0),
                "lag_min": 0,
                "site_refl_max_t0": 12.0,
                "site_5km_refl_max_t0": 12.0,
                "site_25km_refl_max_t0": 12.0,
                "site_prate_max_t0": 1.0,
            },
            "advection_as_issued": {
                "available": True,
                "slot_utc": inf.iso(t0),
                "lag_min": 0,
                "site": {
                    "site_refl_max_30": 14.0,
                    "site_refl_max_60": 14.0,
                    "site_prate_max_30": 1.5,
                    "site_prate_max_60": 1.5,
                },
            },
            "stage1": {"y_refl_30": 27.0, "y_refl_60": 37.0, "y_prate_30": 5.5, "y_prate_60": 9.5},
            "stage1_prob": {"prob_refl20_25km_30": 0.85, "prob_refl35_25km_60": 0.80},
            "stage2": {
                "track": "online_radar_residual",
                "pred_grid": str(pred_npz),
                "refl_p30": {"site_max": 27.0},
                "refl_p60": {"site_max": 37.0},
                "prate_p30": {"site_max": 5.5},
            },
        }
        inf.append_jsonl(inf.FORECASTS, fc_rec)
        monkeypatch.setattr(inf, "utcnow", lambda: now)

        new_scores = inf.score_pending(mrms_map)
        assert len(new_scores) == 2
        by_h = {s["horizon_min"]: s for s in new_scores}

        # +30m scores Stage 2 prate_p30 AND prob_refl{20,35}_p30
        s30 = by_h[30]
        assert "stage2_prate" in s30
        assert s30["stage2_prate"]["pred"] == pytest.approx(5.5, abs=0.05)
        assert s30["stage2_prate"]["actual"] == pytest.approx(6.0, abs=0.05)
        assert s30["stage2_prate"]["full_grid"]["mae"] == pytest.approx(0.5, abs=0.05)
        assert s30["stage2_prate"]["full_grid_persistence"]["mae"] == pytest.approx(5.0, abs=0.05)
        assert s30["stage2_prate"]["full_grid_advection"]["mae"] == pytest.approx(4.5, abs=0.05)
        assert set(s30["stage2_prob"].keys()) == {"prob_refl20_p30", "prob_refl35_p30"}
        # At +30m actual=28 dBZ (>=20 true, >=35 false): p20=0.85 -> Brier (0.15)^2 = 0.0225 < persist Brier 1.0
        assert s30["stage2_prob"]["prob_refl20_p30"]["brier"] == pytest.approx(0.0225, abs=1e-3)
        assert s30["stage2_prob"]["prob_refl20_p30"]["persist_brier"] == pytest.approx(1.0, abs=1e-3)
        assert s30["stage2_prob"]["prob_refl35_p30"]["brier"] == pytest.approx(0.0225, abs=1e-3)

        # +60m scores prob_refl{20,35}_p60 (actual=38 dBZ -> >=20 true, >=35 true)
        s60 = by_h[60]
        assert "stage2_prate" not in s60
        assert set(s60["stage2_prob"].keys()) == {"prob_refl20_p60", "prob_refl35_p60"}
        assert s60["stage2_prob"]["prob_refl35_p60"]["brier"] == pytest.approx(0.04, abs=1e-3)

        # Rollup aggregates stage2_prob, stage2_site_prate, and stage2_full_grid_prate
        roll = inf.rollup("ok", t0, {}, now_override=now)
        h30_all = roll["scores_all_time"]["h30"]
        h60_all = roll["scores_all_time"]["h60"]
        assert h30_all["stage2_site_prate"]["n"] == 1
        assert h30_all["stage2_full_grid_prate"]["n"] == 1
        assert h30_all["stage2_full_grid_prate_rmse"]["n"] == 1
        assert h30_all["stage2_prob"]["prob_refl20_p30"]["n"] == 1
        assert h60_all["stage2_prob"]["prob_refl35_p60"]["n"] == 1


def test_pr19_shared_data_file_modes_and_override(monkeypatch):
    import stat

    import grid_nexrad as gn
    import hrit_ingest as hi
    import wm_data

    def _assert_expected_mode(path: Path, posix_expected: int) -> None:
        imode = stat.S_IMODE(path.stat().st_mode)
        if os.name != "nt":
            assert imode == posix_expected
        else:
            assert (imode & 0o444) == 0o444

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        monkeypatch.setattr(tw, "FRAME_CACHE", tmp / "frame_cache")
        for mod in (hi, wm_data, ntf, gn):
            monkeypatch.setattr(mod, "_INIT_UMASK", 0o022)
        monkeypatch.delenv("WEATHER_ML_DATA_FILE_MODE", raising=False)

        p_col_txt = tmp / "col_status.json"
        col.atomic_write_text(p_col_txt, "{}")
        _assert_expected_mode(p_col_txt, 0o644)

        p_goes = tmp / "goes" / "20260620_1200.npz"
        hi.atomic_save_goes_npz(
            p_goes,
            {
                "schema_version": np.int32(2),
                "bands_packed": np.zeros((7, 8, 8), dtype=np.uint16),
                "band_scales": np.full(7, 0.005, dtype=np.float32),
                "band_offsets": np.full(7, 100.0, dtype=np.float32),
            },
        )
        _assert_expected_mode(p_goes, 0o644)

        _ = tw.cached_goes(p_goes)
        goes_cache_path, _ = tw.goes_cache_key_for(p_goes)
        _assert_expected_mode(goes_cache_path, 0o644)

        p_mrms = tmp / "mrms" / "20260620_1200.npz"
        _write_synthetic_mrms_npz(p_mrms, refl_val=15.0, prate_val=1.0)

        p_tw_txt = tmp / "tw_meta.json"
        tw.atomic_write_text(p_tw_txt, "{}")
        _assert_expected_mode(p_tw_txt, 0o644)

        loaded_rad = tw.cached_radar(p_mrms, "mrms")
        rad_cache_path = Path(str(loaded_rad["_cache_key"]))
        _assert_expected_mode(rad_cache_path, 0o644)

        p_hb = tmp / "heartbeat.json"
        ntf.atomic_write_json(p_hb, {"ok": True})
        _assert_expected_mode(p_hb, 0o644)

        p_gn = tmp / "nexrad_grid.npz"
        gn.atomic_save(
            p_gn,
            schema_version=np.int32(2),
            reflectivity=np.zeros((4, 4), dtype=np.float16),
        )
        _assert_expected_mode(p_gn, 0o644)

        # Explicit octal override is honored by both collector and trainer
        monkeypatch.setenv("WEATHER_ML_DATA_FILE_MODE", "0640")
        p_custom_col = tmp / "col_0640.json"
        p_custom_tw = tmp / "tw_0640.json"
        col.atomic_write_text(p_custom_col, "{}")
        tw.atomic_write_text(p_custom_tw, "{}")
        _assert_expected_mode(p_custom_col, 0o640)
        _assert_expected_mode(p_custom_tw, 0o640)


def test_pr19_warnings_on_current_json_rejection_and_unreadable_secret_file(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        ckpt_root = tmp / "checkpoints"
        ckpt_root.mkdir()

        # 1. Path traversal in current.json logs WARNING and falls back to legacy
        (ckpt_root / "current.json").write_text(
            json.dumps({"stage1_dir": "../outside_s1", "stage2_best": "runs/r1/stage2_unet/best.pt"}),
            encoding="utf-8",
        )
        res_trav = tw.resolve_active_checkpoints(ckpt_root)
        out_trav = capsys.readouterr()
        assert res_trav["source"] == "legacy"
        assert "WARNING:" in out_trav.out
        assert "rejected" in out_trav.out

        # 2. Malformed JSON in current.json logs WARNING and falls back to legacy
        (ckpt_root / "current.json").write_text("{corrupt-json", encoding="utf-8")
        res_bad = tw.resolve_active_checkpoints(ckpt_root)
        out_bad = capsys.readouterr()
        assert res_bad["source"] == "legacy"
        assert "WARNING:" in out_bad.out
        assert "failed to parse" in out_bad.out

        # 3. Unreadable *_FILE in notify._secret_env logs WARNING to stderr and falls back to <NAME>
        ntf._WARNED_SECRET_FILES.clear()
        missing_secret_path = tmp / "missing_secret_file.txt"
        monkeypatch.setenv("WEATHER_ML_DEMO_CRED_FILE", str(missing_secret_path))
        monkeypatch.setenv("WEATHER_ML_DEMO_CRED", "fallback-cred-val")
        val = ntf._secret_env("WEATHER_ML_DEMO_CRED")
        out_sec = capsys.readouterr()
        assert val == "fallback-cred-val"
        assert "[notify] WARNING:" in out_sec.err
        assert "WEATHER_ML_DEMO_CRED_FILE" in out_sec.err


def test_pr19_lazy_frame_stores_track_true_peak_and_skip_network_stat_when_warmed(monkeypatch):
    import wm_data

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        monkeypatch.setattr(tw, "FRAME_CACHE", tmp / "frame_cache")

        goes_paths = []
        radar_keys = []
        for idx in range(4):
            gp = tmp / "goes" / f"OR_ABI-L2-MCMIPC-M6_G19_s202617112{idx}1150.npz"
            gp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(gp, bands=np.full((7, 16, 24), 260.0 + idx, dtype=np.float16))
            goes_paths.append(gp)

            rp = tmp / "mrms" / f"20260620_12{idx}0.npz"
            _write_synthetic_mrms_npz(rp, refl_val=10.0 + 10.0 * idx, prate_val=float(idx))
            radar_keys.append((rp, "mrms"))

        g_store = tw.LazyGoesFrameStore(goes_paths, max_ram_frames=2)
        r_store = tw.LazyRadarFrameStore(radar_keys, max_ram_frames=2)
        g_store.warm_ssd(workers=1)
        r_store.warm_ssd(workers=1)

        # Once warmed onto local SSD, LRU misses MUST NOT stat network source files
        def _forbid_source_stat(p):
            raise AssertionError(f"Unexpected network _source_stat({p}) on warmed frame store")

        monkeypatch.setattr(wm_data, "_source_stat", _forbid_source_stat)
        monkeypatch.setattr(tw, "_source_stat", _forbid_source_stat)

        for gp in goes_paths:
            arr = g_store[gp]
            assert arr.shape == (7, tw.OUT_H, tw.OUT_W)
        for rk in radar_keys:
            fd = r_store[rk]
            assert "refl" in fd

        assert g_store.peak_resident_frames == 2
        assert r_store.peak_resident_frames == 2
        g_store.clear_ram()
        r_store.clear_ram()
        assert g_store.resident_frames == 0
        assert r_store.resident_frames == 0
        # peak_resident_frames preserves true peak across clear_ram()
        assert g_store.peak_resident_frames == 2
        assert r_store.peak_resident_frames == 2


def test_pr18_interrupted_jsonl_rotation_deduplicates_in_rollup_and_score_pending(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        logs_dir = tmp / "logs"
        arch_dir = logs_dir / "archive"
        arch_dir.mkdir(parents=True)

        forecasts_p = logs_dir / "inference_forecasts.jsonl"
        scores_p = logs_dir / "inference_scores.jsonl"
        anomalies_p = logs_dir / "inference_anomalies.jsonl"
        monkeypatch.setattr(inf, "LOGS", logs_dir)
        monkeypatch.setattr(inf, "FORECASTS", forecasts_p)
        monkeypatch.setattr(inf, "SCORES", scores_p)
        monkeypatch.setattr(inf, "ANOMALIES", anomalies_p)
        monkeypatch.setattr(inf, "ROLLUP", logs_dir / "inference_latest_rollup.json")

        t0 = dt.datetime(2026, 6, 20, 12, 0)
        now = t0 + dt.timedelta(minutes=75)
        fc_rec = {
            "created_utc": inf.iso(t0 + dt.timedelta(minutes=7)),
            "t0_utc": inf.iso(t0),
            "reason": "realtime",
            "model": {"model_version": "run_dedup"},
            "persistence_as_issued": {"available": True, "lag_min": 0, "site_refl_max_t0": 10.0},
            "advection_as_issued": {"available": True, "lag_min": 0, "site": {"site_refl_max_30": 10.0, "site_refl_max_60": 10.0}},
            "stage1": {"y_refl_30": 12.0, "y_refl_60": 12.0},
            "stage1_prob": {},
        }
        sc_rec = {
            "t0_utc": inf.iso(t0),
            "target_utc": inf.iso(t0 + dt.timedelta(minutes=30)),
            "scored_utc": inf.iso(now),
            "horizon_min": 30,
            "forecast_reason": "realtime",
            "model_version": "run_dedup",
            "mrms_persistence_lag_min": 0,
            "actual_site_refl_max": 11.0,
            "persistence_site_refl_max_t0": 10.0,
            "advection_site_refl_max": 10.0,
            "stage1_refl": {"pred": 12.0, "err": 1.0, "abs_err": 1.0, "persist_abs_err": 1.0, "advect_abs_err": 1.0},
        }
        an_rec = {
            "key": f"{inf.iso(t0)}|30|test_anomaly",
            "timestamp_utc": inf.iso(now),
            "t0_utc": inf.iso(t0),
            "horizon_min": 30,
            "severity": "warning",
            "kind": "stale_goes",
            "details": {},
        }

        # Simulate a crash after archive write but before active JSONL truncation:
        # identical records exist in BOTH monthly archive shards AND active JSONL files!
        inf.append_jsonl(arch_dir / "inference_forecasts_202606.jsonl", fc_rec)
        inf.append_jsonl(forecasts_p, fc_rec)
        inf.append_jsonl(arch_dir / "inference_scores_202606.jsonl", sc_rec)
        inf.append_jsonl(scores_p, sc_rec)
        inf.append_jsonl(arch_dir / "inference_anomalies_202606.jsonl", an_rec)
        inf.append_jsonl(anomalies_p, an_rec)

        roll = inf.rollup("ok", fc_rec, {}, now_override=now)
        assert roll["forecasts_total"] == 1
        assert roll["anomalies_all_time"] == 1
        assert roll["scores_all_time"]["h30"]["stage1_site_refl"]["n"] == 1

        # Re-running rotate_jsonl_if_needed also avoids duplicating lines inside the archive shard
        for i in range(6):
            extra_t0 = t0 + dt.timedelta(minutes=10 * (i + 1))
            inf.append_jsonl(
                scores_p,
                {
                    **sc_rec,
                    "t0_utc": inf.iso(extra_t0),
                    "target_utc": inf.iso(extra_t0 + dt.timedelta(minutes=30)),
                },
            )
        rot = inf.rotate_jsonl_if_needed(
            scores_p,
            now=now + dt.timedelta(days=45),
            max_bytes=100,
            keep_days=1,
            min_keep_records=2,
        )
        assert rot["rotated"] is True
        arch_lines = (arch_dir / "inference_scores_202606.jsonl").read_text(encoding="utf-8").splitlines()
        t0_counts = [json.loads(ln)["t0_utc"] for ln in arch_lines]
        assert t0_counts.count(inf.iso(t0)) == 1


def test_pr18_train_stage1_models_end_to_end_saves_and_applies_direct_prob_thresholds(monkeypatch):
    import wm_stage1

    fcols = list(tw.STAGE1_FEATURE_COLUMNS)
    rng = np.random.default_rng(42)

    def _build_synth_df(n_rows: int, *, with_missing_radar_rows: bool) -> pd.DataFrame:
        data = rng.normal(0.0, 1.0, size=(n_rows, len(fcols)))
        df = pd.DataFrame(data, columns=fcols)
        df["group"] = [f"ev_{i % 4}" for i in range(n_rows)]
        df["radar_src"] = ["mrms" if i % 2 == 0 else "nexrad_gridded" for i in range(n_rows)]
        df["_radar_lag_min"] = 0.0
        wet = np.array([i % 2 == 1 for i in range(n_rows)], dtype=bool)
        # Clear satellite signal in GOES IR brightness temp so direct fallback classifiers separate wet vs dry
        if "goes_c13_site_min_t0" in df.columns:
            df["goes_c13_site_min_t0"] = np.where(wet, 215.0, 285.0)
        for anchor_col in (
            "radar_site_max_t0",
            "radar_ring_0_25km_max_t0",
            "radar_advect_site_refl_30",
            "radar_advect_site_refl_60",
            "radar_advect_site_refl_5km_30",
            "radar_advect_site_refl_5km_60",
            "radar_advect_site_refl_25km_30",
            "radar_advect_site_refl_25km_60",
            "radar_advect_site_prate_30",
            "radar_advect_site_prate_60",
            "radar_site_prate_t0",
        ):
            if anchor_col in df.columns:
                df[anchor_col] = np.where(wet, 36.0, 4.0)
        if with_missing_radar_rows:
            # Make last 6 rows no-radar rows (all radar_* features NaN)
            rad_cols = [c for c in df.columns if c.startswith("radar_")]
            df.loc[n_rows - 6 :, rad_cols] = np.nan
            df.loc[n_rows - 6 :, "radar_src"] = "none"
        for tgt in (*tw.STAGE1_TARGETS, *tw.STAGE1_MULTISCALE_TARGETS, "y_refl_5km_max60"):
            df[tgt] = np.where(wet, 42.0, 2.0).astype(float)
        return df

    tr_df = _build_synth_df(24, with_missing_radar_rows=False)
    va_df = _build_synth_df(16, with_missing_radar_rows=True)
    bm_df = _build_synth_df(16, with_missing_radar_rows=True)

    def _fake_featurize(lst, *_a, **_kw):
        tag = lst[0]["split_tag"] if lst else "empty"
        if tag == "tr":
            return tr_df.copy()
        if tag == "va":
            return va_df.copy()
        return bm_df.copy()

    monkeypatch.setattr(wm_stage1, "featurize_samples", _fake_featurize)

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        s1_dir = tmp / "stage1_lgbm"
        s1_meta, s1_bundle, *_rest = tw.train_stage1_models(
            train_s=[{"split_tag": "tr"}],
            val_s=[{"split_tag": "va"}],
            bench_s=[{"split_tag": "bm"}],
            goes_arr={},
            radar_arr={},
            surf_cache={},
            s1_dir=s1_dir,
            root=tmp,
            run_id="run_e2e_s1",
            seed=7,
            smoke=True,
        )

        # Verify direct_prob_*.txt boosters and direct_prob_thresholds were trained, saved, and reloaded
        assert (s1_dir / "direct_prob_refl35_25km_30.txt").is_file()
        assert "prob_refl35_25km_30" in s1_bundle["direct_prob_models"]
        assert "prob_refl35_25km_30" in s1_bundle["direct_prob_thresholds"]
        assert s1_meta["exceedance_classifiers"]["prob_refl35_25km_30"]["has_direct_fallback"] is True

        # Verify evaluate_stage1_split uses direct_prob_thresholds specifically on no-radar rows!
        eval_bundle = dict(s1_bundle)
        eval_bundle["prob_models"] = dict(s1_bundle["prob_models"])
        eval_bundle["direct_prob_models"] = dict(s1_bundle["direct_prob_models"])
        eval_bundle["prob_calibrators"] = dict(s1_bundle["prob_calibrators"])
        eval_bundle["direct_prob_calibrators"] = dict(s1_bundle["direct_prob_calibrators"])
        eval_bundle["prob_thresholds"] = {**s1_bundle["prob_thresholds"], "prob_refl35_25km_30": 0.80}
        eval_bundle["direct_prob_thresholds"] = {**s1_bundle["direct_prob_thresholds"], "prob_refl35_25km_30": 0.30}
        # Primary model emits 0.85 (hit >= 0.80), direct fallback model emits 0.45 (< 0.80 primary thr, >= 0.30 direct thr!)
        eval_bundle["prob_models"]["prob_refl35_25km_30"] = _FixedBooster(0.85)
        eval_bundle["direct_prob_models"]["prob_refl35_25km_30"] = _FixedBooster(0.45)
        eval_bundle["prob_calibrators"]["prob_refl35_25km_30"] = {"a": 1.0, "b": 0.0}
        eval_bundle["direct_prob_calibrators"]["prob_refl35_25km_30"] = {"a": 1.0, "b": 0.0}

        ev_res = tw.evaluate_stage1_split(eval_bundle, va_df)
        exc = ev_res["exceedance"]["prob_refl35_25km_30"]
        assert exc["prob_threshold"] == 0.8
        assert exc["direct_prob_threshold"] == 0.3
        assert exc["direct_fallback_rows"] == 6
        # All 8 positive rows (5 with radar at p=0.85 >= 0.80, 3 without radar at p=0.45 >= 0.30) MUST register as hits!
        assert exc["hits"] == 8
        assert exc["misses"] == 0


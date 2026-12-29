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

#!/usr/bin/env python3
"""Deterministic regression tests for weather-ml.

Uses synthetic inputs only: no network calls and no deployment-specific data.
Safe to run before PR merges and after, on CI (NumPy/pandas) and on the GPU
host (PyTorch available).

  python scripts/regression_test.py                 # all applicable suites
  python scripts/regression_test.py --collector-only
  python scripts/regression_test.py --trainer-only
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TRAINER_SRC = REPO / "trainer" / "src"
COLLECTOR_DIR = REPO / "collector"

# Synthetic domain. Process env wins over any local .env file.
SYNTH = {
    "WEATHER_ML_DATA_ROOT": str(Path(tempfile.gettempdir()) / "weather-ml-regression-data"),
    "WEATHER_ML_SITE_LAT": "0.0",
    "WEATHER_ML_SITE_LON": "0.0",
    "WEATHER_ML_SITE_BOX_KM": "50",
    "WEATHER_ML_LAT_MIN": "-2.0",
    "WEATHER_ML_LAT_MAX": "2.0",
    "WEATHER_ML_LON_MIN": "-3.0",
    "WEATHER_ML_LON_MAX": "3.0",
    "WEATHER_ML_NEXRAD_SITE": "KXXX",
    "SURFACE_STATIONS": "AAAA,BBBB,CCCC",
    "LIBREWXR_URL": "",
    "MQTT_HOST": "",
    "DATA_DIR": str(Path(tempfile.gettempdir()) / "weather-ml-regression-collector"),
}


class Failure(Exception):
    pass


RESULTS: list[tuple[str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise Failure(f"{name}: {detail or 'assertion failed'}")
    RESULTS.append((name, "ok"))


def skip(name: str, why: str) -> None:
    RESULTS.append((name, f"skip ({why})"))


def apply_synth_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(SYNTH)
    env.pop("WEATHER_ML_ENV_FILE", None)
    if extra:
        env.update(extra)
    return env


def run_py(args: list[str], env: dict[str, str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd or REPO),
        env=env,
        text=True,
        capture_output=True,
        timeout=240,
    )


def run_baseline_copy_train(extra_args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    """Train a candidate whose Stage 1 residual is identically 0, so it copies the advection anchor.

    A tie with advection/persistence is a deterministic Stage 1 baseline rejection, independent of OS.
    """
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(TRAINER_SRC)!r})\n"
        "import numpy as np\n"
        "import lightgbm as lgb\n"
        "_Booster = lgb.Booster\n"
        "class _ZeroBooster(_Booster):\n"
        "    def predict(self, data, *a, **kw):\n"
        "        n = len(data) if hasattr(data, '__len__') else 1\n"
        "        return np.zeros(n, dtype=float)\n"
        "lgb.Booster = _ZeroBooster\n"
        "_R = lgb.LGBMRegressor\n"
        "class _ZR(_R):\n"
        "    def predict(self, X, *a, **kw):\n"
        "        return np.zeros(len(X), dtype=float)\n"
        "lgb.LGBMRegressor = _ZR\n"
        "import train_weather as tw\n"
        f"sys.argv = ['train_weather.py', *{extra_args!r}]\n"
        "raise SystemExit(tw.main())\n"
    )
    return run_py(["-c", code], env)


def _rejection_names_baseline_or_bss(prom: dict) -> bool:
    reasons = [
        *(prom.get("stage1_rejection_reasons") or []),
        *(prom.get("stage2_rejection_reasons") or []),
        str(prom.get("reason") or ""),
    ]
    blob = " ".join(str(r) for r in reasons).lower()
    return any(tok in blob for tok in ("does not beat advection", "does not beat persistence", "primary_bss", "baseline"))


# ---------------------------------------------------------------- wm_config
def test_wm_config() -> None:
    env = apply_synth_env()
    with tempfile.TemporaryDirectory() as td:
        env_file = Path(td) / "synth.env"
        env_file.write_text(
            "\n".join(
                [
                    "# synthetic",
                    "WEATHER_ML_SITE_LAT=0.25",  # privacy-check: synthetic
                    'WEATHER_ML_SITE_LON="-0.5"',  # privacy-check: synthetic
                    "export WEATHER_ML_LAT_MIN=-2.0",  # privacy-check: synthetic
                    "WEATHER_ML_LAT_MAX=2.0",  # privacy-check: synthetic
                    "WEATHER_ML_LON_MIN=-3.0",  # privacy-check: synthetic
                    "WEATHER_ML_LON_MAX=3.0",  # privacy-check: synthetic
                    "WEATHER_ML_NEXRAD_SITE=KXXX",
                    "WEATHER_ML_DATA_ROOT=" + SYNTH["WEATHER_ML_DATA_ROOT"],
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        load_env = env.copy()
        for k in list(SYNTH):
            load_env.pop(k, None)
        load_env["WEATHER_ML_ENV_FILE"] = str(env_file)
        proc = run_py(
            [
                "-c",
                "import sys; sys.path.insert(0, r'%s'); import wm_config as c; "
                "print(c.SITE_LAT, c.SITE_LON, c.LAT_MIN, c.LAT_MAX, c.NLAT, c.NLON, c.STEP, c.NEXRAD_SITE)"
                % TRAINER_SRC.as_posix(),
            ],
            load_env,
        )
        check("wm_config env file loads", proc.returncode == 0, proc.stderr[-500:])
        parts = proc.stdout.strip().split()
        check("wm_config env file values", parts[0] == "0.25" and parts[1] == "-0.5", proc.stdout)
        check("wm_config grid positive", int(parts[4]) > 0 and int(parts[5]) > 0, proc.stdout)

    proc = run_py(
        [
            "-c",
            "import sys; sys.path.insert(0, r'%s'); import wm_config as c; "
            "import math; "
            "assert c.LAT_MIN < c.LAT_MAX; assert c.LON_MIN < c.LON_MAX; "
            "assert c.NLAT > 0 and c.NLON > 0; assert c.STEP > 0; "
            "expect_nlat = int(math.floor((c.LAT_MAX - c.LAT_MIN) / c.STEP + 1e-6)); "
            "expect_nlon = int(math.floor((c.LON_MAX - c.LON_MIN) / c.STEP + 1e-6)); "
            "assert c.NLAT == expect_nlat, (c.NLAT, expect_nlat); "
            "assert c.NLON == expect_nlon, (c.NLON, expect_nlon); "
            "assert c.LAT_MIN <= c.SITE_LAT <= c.LAT_MAX; "
            "assert c.LON_MIN <= c.SITE_LON <= c.LON_MAX; "
            "print('geom', c.NLAT, c.NLON, c.STEP)"
            % TRAINER_SRC.as_posix(),
        ],
        env,
    )
    check("wm_config grid geometry", proc.returncode == 0, (proc.stdout + proc.stderr)[-800:])

    src = (TRAINER_SRC / "wm_config.py").read_text(encoding="utf-8")
    bad = env.copy()
    bad["WEATHER_ML_LAT_MIN"] = "5.0"
    bad["WEATHER_ML_LAT_MAX"] = "-5.0"
    proc = run_py(
        ["-c", "import sys; sys.path.insert(0, r'%s'); import wm_config" % TRAINER_SRC.as_posix()],
        bad,
    )
    if "invalid latitude bounds" in src:
        check("wm_config rejects inverted latitude bounds", proc.returncode != 0, proc.stdout + proc.stderr)
    else:
        skip("wm_config rejects inverted latitude bounds", "validation lands with the pending training fixes")

    missing = env.copy()
    missing.pop("WEATHER_ML_SITE_LAT", None)
    with tempfile.TemporaryDirectory() as td:
        empty = Path(td) / "empty.env"
        empty.write_text("# empty\n", encoding="utf-8")
        missing["WEATHER_ML_ENV_FILE"] = str(empty)
        proc = run_py(
            ["-c", "import sys; sys.path.insert(0, r'%s'); import wm_config" % TRAINER_SRC.as_posix()],
            missing,
        )
    check("wm_config requires site latitude", proc.returncode != 0, "missing SITE_LAT was accepted")


# ---------------------------------------------------------------- collector
def _import_collector():
    for k, v in SYNTH.items():
        os.environ[k] = v
    sys.path.insert(0, str(COLLECTOR_DIR))
    if "collector" in sys.modules:
        del sys.modules["collector"]
    return importlib.import_module("collector")


def test_collector() -> None:
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        raise Failure("collector tests need numpy")

    col = _import_collector()
    check("collector bbox string", col.BBOX == f"{col.LON_MIN},{col.LAT_MIN},{col.LON_MAX},{col.LAT_MAX}", col.BBOX)
    check("collector domain ordered", col.LAT_MIN < col.LAT_MAX and col.LON_MIN < col.LON_MAX)
    check("collector stations parsed", col.SURFACE_STATIONS == ["AAAA", "BBBB", "CCCC"], str(col.SURFACE_STATIONS))
    check("collector hrit bands", len(col.HRIT_BANDS) == 7 and col.HRIT_BANDS[0] == "CMI_C02")

    key = "noaa-goes19/ABI-L2-MCMIPC/2026/001/00/OR_ABI-L2-MCMIPC-M6_G19_s20260010001177_e20260010003561_c20260010004047.nc"
    t = col.scan_start(key)
    check("collector scan_start parses", t is not None and t.year == 2026 and t.month == 1 and t.day == 1, str(t))
    check("collector scan_start rejects junk", col.scan_start("not-a-scan") is None)
    check("collector ten-minute cadence", col.is_ten_minute(key) is True)

    check("collector c_to_f", abs(col._c_to_f("0", "215") - 70.7) < 0.05, str(col._c_to_f("0", "215")))
    body = "station,valid,tmpf,dwpf,metar\nAAAA,2026-01-01 00:00,M,M,AAAA 010000Z RMK T02150150\n"
    enriched, nrows = col.enrich_asos(body)
    check("collector enrich_asos row count", nrows == 1, str(nrows))
    check("collector enrich_asos fills tmpf", ",M," not in enriched.splitlines()[1], enriched)

    inside = {"geometry": {"type": "Point", "coordinates": [0.0, 0.0]}}
    outside = {"geometry": {"type": "Point", "coordinates": [40.0, 40.0]}}
    check("collector in_bbox inside", col.in_bbox(inside) is True)
    check("collector in_bbox outside", col.in_bbox(outside) is False)

    class Proj:
        attrs = {
            "semi_major_axis": 6378137.0,
            "semi_minor_axis": 6356752.31414,
            "perspective_point_height": 35786023.0,
            "longitude_of_projection_origin": -75.0,
        }

    x, y = col.latlon_to_abi_xy(0.0, -75.0, Proj())
    check("collector abi projection finite", math.isfinite(x) and math.isfinite(y), f"{x},{y}")
    check("collector abi projection near nadir", abs(x) < 1e-6 and abs(y) < 1e-6, f"{x},{y}")

    env = apply_synth_env()
    env["WEATHER_ML_LAT_MIN"] = "not-a-number"
    proc = run_py(["-c", "import collector"], env, cwd=COLLECTOR_DIR)
    check("collector rejects non-numeric bounds", proc.returncode != 0, proc.stdout + proc.stderr)

    src = (COLLECTOR_DIR / "collector.py").read_text(encoding="utf-8")
    bad = apply_synth_env({"WEATHER_ML_LAT_MIN": "4.0", "WEATHER_ML_LAT_MAX": "-4.0"})
    proc = run_py(["-c", "import collector"], bad, cwd=COLLECTOR_DIR)
    if "invalid latitude bounds" in src:
        check("collector rejects inverted latitude bounds", proc.returncode != 0, proc.stdout + proc.stderr)
    else:
        skip("collector rejects inverted latitude bounds", "validation lands with the pending training fixes")

    if hasattr(col, "load_events_catalog"):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing-events.json"
            old_events = col.EVENTS
            try:
                col.EVENTS = missing
                try:
                    col.load_events_catalog()
                    raised = False
                except SystemExit:
                    raised = True
                check("collector missing events catalog exits", raised)
            finally:
                col.EVENTS = old_events
    else:
        skip("collector events catalog helper", "helper lands with the pending training fixes")

    # ---- Wave 1.5 collector checks: partial MRMS repair, GOES bad-key isolation, status/healthcheck & alerts
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # 1. Partial MRMS slot repair preserves valid products and re-fetches only missing ones (atomic non-.npz temp)
        slot_dt = dt.datetime(2026, 6, 1, 12, 0, tzinfo=dt.timezone.utc)
        mrms_out = tdir / "live" / "2026" / "06" / "01" / "mrms" / "20260601_1200.npz"
        mrms_out.parent.mkdir(parents=True, exist_ok=True)
        nlat_c, nlon_c = 12, 16
        lat_axis = np.linspace(1.9, -1.9, nlat_c, dtype=np.float32)
        lon_axis = np.linspace(-2.9, 2.9, nlon_c, dtype=np.float32)
        nan_grid = np.full((nlat_c, nlon_c), np.nan, dtype=np.float16)
        pr_grid = np.full((nlat_c, nlon_c), 2.5, dtype=np.float16)
        pf_grid = np.ones((nlat_c, nlon_c), dtype=np.int8)
        np.savez_compressed(
            mrms_out,
            lat=lat_axis,
            lon=lon_axis,
            reflectivity=nan_grid,
            precip_rate=pr_grid,
            precip_flag=pf_grid,
            mesh=nan_grid,
            missing=np.array(["reflectivity", "mesh"]),
        )
        check("collector detects partial mrms missing products", set(col.mrms_slot_missing(mrms_out)) == {"reflectivity", "mesh"})
        check("collector flags partial mrms slot for refetch", col.mrms_slot_needs_refetch(mrms_out) is True)

        fetched_prods: list[str] = []
        old_nearest, old_read_crop = col.mrms_nearest, col.read_mrms_crop
        try:
            def _fake_nearest(prod, s, refresh=False):
                fetched_prods.append(prod)
                return (s, f"CONUS/{prod}/20260601-120000.grib2.gz")

            def _fake_read_crop(key):
                if "Reflectivity" in key:
                    return np.full((nlat_c, nlon_c), 34.0, dtype=np.float32), lat_axis, lon_axis
                return np.full((nlat_c, nlon_c), 12.0, dtype=np.float32), lat_axis, lon_axis

            col.mrms_nearest = _fake_nearest
            col.read_mrms_crop = _fake_read_crop
            rep = col.mrms_slot_save(slot_dt, mrms_out)
        finally:
            col.mrms_nearest = old_nearest
            col.read_mrms_crop = old_read_crop

        check("collector partial mrms repair completes missing products", rep is not None and rep["missing"] == [], str(rep))
        check(
            "collector partial mrms repair skips already-present products",
            set(fetched_prods) == {col.MRMS_PRODUCTS["reflectivity"], col.MRMS_PRODUCTS["mesh"]},
            str(fetched_prods),
        )
        check("collector repaired mrms slot no longer needs refetch", col.mrms_slot_needs_refetch(mrms_out) is False)
        check(
            "collector mrms atomic write leaves no temp files",
            [p.name for p in mrms_out.parent.iterdir()] == ["20260601_1200.npz"],
            str([p.name for p in mrms_out.parent.iterdir()]),
        )
        with np.load(mrms_out) as z:
            check(
                "collector partial mrms repair preserves existing precip_rate and fills reflectivity",
                abs(float(z["precip_rate"][0, 0]) - 2.5) < 1e-2 and abs(float(z["reflectivity"][0, 0]) - 34.0) < 1e-2,
            )

        # Wave 2c (#7 R8 + #6 R9) collector checks: perimeter-safe ABI bounds & <=60s anchor-time MRMS product coherence
        import goes_align as cga

        old_bounds = (col.LAT_MIN, col.LAT_MAX, col.LON_MIN, col.LON_MAX)
        try:
            col.LAT_MIN, col.LAT_MAX, col.LON_MIN, col.LON_MAX = 36.0, 40.0, -92.0, -86.0
            x_lo_p, x_hi_p, y_lo_p, y_hi_p = col._domain_abi_xy_bounds(cga.DEFAULT_GOES_EAST_PROJ_ATTRS)
            perim_lats = np.concatenate([
                np.linspace(36.0, 40.0, 25),
                np.linspace(36.0, 40.0, 25),
                np.full(25, 36.0),
                np.full(25, 40.0),
            ])
            perim_lons = np.concatenate([
                np.full(25, -92.0),
                np.full(25, -86.0),
                np.linspace(-92.0, -86.0, 25),
                np.linspace(-92.0, -86.0, 25),
            ])
            px_all, py_all = cga.latlon_to_abi_xy_arrays(perim_lats, perim_lons, cga.DEFAULT_GOES_EAST_PROJ_ATTRS)
            check(
                "Wave 2c R8 collector _domain_abi_xy_bounds encloses curved off-nadir domain perimeter without clipping",
                bool(np.all((px_all >= x_lo_p) & (px_all <= x_hi_p) & (py_all >= y_lo_p) & (py_all <= y_hi_p))),
                f"x=[{x_lo_p:.6f},{x_hi_p:.6f}] y=[{y_lo_p:.6f},{y_hi_p:.6f}]",
            )
        finally:
            col.LAT_MIN, col.LAT_MAX, col.LON_MIN, col.LON_MAX = old_bounds

        slot_coh = dt.datetime(2026, 6, 1, 13, 0, tzinfo=dt.timezone.utc)
        mrms_coh_out = tdir / "live" / "2026" / "06" / "01" / "mrms" / "20260601_1300.npz"
        old_list_day, old_rc_coh = col.mrms_list_day, col.read_mrms_crop
        try:
            t_refl_scan = dt.datetime(2026, 6, 1, 12, 58, 20, tzinfo=dt.timezone.utc)
            t_aux_coherent = dt.datetime(2026, 6, 1, 12, 58, 35, tzinfo=dt.timezone.utc)  # 15s from reflectivity
            t_aux_nominal = dt.datetime(2026, 6, 1, 13, 0, 10, tzinfo=dt.timezone.utc)   # 10s from nominal slot, 110s skew!

            def _fake_list_day(prod, day_str, refresh=False):
                if prod == col.MRMS_PRODUCTS["reflectivity"]:
                    return [(t_refl_scan, f"CONUS/{prod}/20260601-125820.grib2.gz")]
                return [
                    (t_aux_coherent, f"CONUS/{prod}/20260601-125835.grib2.gz"),
                    (t_aux_nominal, f"CONUS/{prod}/20260601-130010.grib2.gz"),
                ]

            col.mrms_list_day = _fake_list_day
            col.read_mrms_crop = lambda key: (np.full((nlat_c, nlon_c), 22.0, dtype=np.float32), lat_axis, lon_axis)
            coh_res = col.mrms_slot_save(slot_coh, mrms_coh_out)
        finally:
            col.mrms_list_day = old_list_day
            col.read_mrms_crop = old_rc_coh
        with np.load(mrms_coh_out) as zc:
            picked_map = dict(str(entry).split("=", 1) for entry in zc["products"].tolist() if "=" in str(entry))
            skew_val = float(zc["max_product_skew_s"])
            anch_str = str(zc["anchor_time_utc"])
        check(
            "Wave 2c R9 collector mrms_slot_save anchors auxiliary MRMS products within <=60s of reflectivity scan time",
            coh_res is not None
            and anch_str == "2026-06-01T12:58:20Z"
            and str(picked_map.get("precip_rate", "")).endswith("@20260601-125835")
            and skew_val <= 60.0,
            f"anchor={anch_str} picked={picked_map} skew={skew_val}",
        )

        # Verify gap_backfill uses mrms_slot_needs_refetch
        gb_src = (COLLECTOR_DIR / "gap_backfill.py").read_text(encoding="utf-8")
        check("gap_backfill uses mrms_slot_needs_refetch", "mrms_slot_needs_refetch" in gb_src)

        # 2. live_goes processes newest scans first, does NOT raise on older bad keys once newest is on disk,
        #    raises when newest scan itself fails, and caps retries at GOES_KEY_MAX_RETRIES.
        old_data, old_list_hour, old_crop = col.DATA, col.list_hour, col.crop_and_save
        saved_bad = dict(col._goes_bad_keys)
        bad_key = "noaa-goes19/ABI-L2-MCMIPC/2026/152/12/OR_ABI-L2-MCMIPC-M6_G19_s20261521211177_e20261521213561_c20261521214047.nc"
        good_key = "noaa-goes19/ABI-L2-MCMIPC/2026/152/12/OR_ABI-L2-MCMIPC-M6_G19_s20261521221177_e20261521223561_c20261521224047.nc"
        newest_bad_key = "noaa-goes19/ABI-L2-MCMIPC/2026/152/12/OR_ABI-L2-MCMIPC-M6_G19_s20261521231177_e20261521233561_c20261521234047.nc"
        now_goes = dt.datetime(2026, 6, 1, 12, 25, tzinfo=dt.timezone.utc)
        call_order: list[str] = []
        bad_attempts = 0
        older_bad_raised = False
        newest_bad_raised = False
        try:
            col.DATA = tdir / "goes_test_data"
            col._goes_bad_keys.clear()
            col.list_hour = lambda sat, ts, refresh=False: ("noaa-goes19", [bad_key, good_key] if ts.hour == 12 else [])

            def _fake_crop(k, out_file):
                nonlocal bad_attempts
                call_order.append(k)
                if k in (bad_key, newest_bad_key):
                    if k == bad_key:
                        bad_attempts += 1
                    raise OSError("synthetic corrupt netCDF block")
                out_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_file.with_name(f".{out_file.name}.tmp.{os.getpid()}")
                with open(tmp, "wb") as fh:
                    np.savez_compressed(fh, bands=np.zeros((7, 8, 8), dtype=np.float16))
                col._os_replace_retry(tmp, out_file)
                return (7, 8, 8)

            col.crop_and_save = _fake_crop
            for _ in range(col.GOES_KEY_MAX_RETRIES + 2):
                try:
                    col.live_goes(now_goes)
                except RuntimeError:
                    older_bad_raised = True
            # Now make the NEWEST scan fail -> live_goes MUST raise RuntimeError on EVERY cycle,
            # including after GOES_KEY_MAX_RETRIES quarantines that newest key while it remains missing on disk.
            newest_bad_cycles = col.GOES_KEY_MAX_RETRIES + 2
            newest_bad_raise_count = 0
            col.list_hour = lambda sat, ts, refresh=False: ("noaa-goes19", [bad_key, good_key, newest_bad_key] if ts.hour == 12 else [])
            for _ in range(newest_bad_cycles):
                try:
                    col.live_goes(dt.datetime(2026, 6, 1, 12, 35, tzinfo=dt.timezone.utc))
                except RuntimeError:
                    newest_bad_raise_count += 1
            newest_bad_raised = newest_bad_raise_count == newest_bad_cycles
        finally:
            col.DATA, col.list_hour, col.crop_and_save = old_data, old_list_hour, old_crop
            col._goes_bad_keys.clear()
            col._goes_bad_keys.update(saved_bad)

        check("collector live_goes processes newest scan before older bad key", call_order[0] == good_key, str(call_order[:2]))
        check(
            "collector live_goes ignores older bad lookback keys when newest is present and keeps raising when newest is failing or quarantined",
            bad_attempts == col.GOES_KEY_MAX_RETRIES and not older_bad_raised and newest_bad_raised,
            f"attempts={bad_attempts} older_raised={older_bad_raised} newest_raises={newest_bad_raise_count}/{newest_bad_cycles}",
        )

        # 2b. live_mrms ignores older lookback slot errors when newest slot is complete, but raises if newest fails
        old_data_m, old_slot_save = col.DATA, col.mrms_slot_save
        now_mrms = dt.datetime(2026, 6, 1, 12, 25, tzinfo=dt.timezone.utc)
        older_mrms_raised = False
        newest_mrms_raised = False
        try:
            col.DATA = tdir / "mrms_live_test"

            def _save_ok_newest_fail_old(s, out_f, refresh=False):
                if s == dt.datetime(2026, 6, 1, 12, 20, tzinfo=dt.timezone.utc):
                    out_f.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        out_f,
                        reflectivity=np.zeros((4, 4), np.float16),
                        precip_rate=np.zeros((4, 4), np.float16),
                        precip_flag=np.zeros((4, 4), np.int8),
                        mesh=np.zeros((4, 4), np.float16),
                        missing=np.array([], dtype=str),
                    )
                    return {"shape": (4, 4), "missing": [], "updated": True}
                if s == dt.datetime(2026, 6, 1, 12, 0, tzinfo=dt.timezone.utc):
                    raise OSError("synthetic older MRMS GRIB corruption")
                return None

            col.mrms_slot_save = _save_ok_newest_fail_old
            try:
                col.live_mrms(now_mrms)
                col.live_mrms(now_mrms)  # second cycle: saved==0 because newest already complete, older still fails
            except RuntimeError:
                older_mrms_raised = True

            def _fail_newest(s, out_f, refresh=False):
                if s == dt.datetime(2026, 6, 1, 12, 30, tzinfo=dt.timezone.utc):
                    raise OSError("synthetic newest MRMS failure")
                return None

            col.mrms_slot_save = _fail_newest
            try:
                col.live_mrms(dt.datetime(2026, 6, 1, 12, 35, tzinfo=dt.timezone.utc))
            except RuntimeError:
                newest_mrms_raised = True
        finally:
            col.DATA, col.mrms_slot_save = old_data_m, old_slot_save
        check(
            "collector live_mrms ignores older corrupt lookback slots when newest is complete and raises when newest fails",
            not older_mrms_raised and newest_mrms_raised,
            f"older_raised={older_mrms_raised} newest_raised={newest_mrms_raised}",
        )

        compose_txt = (COLLECTOR_DIR / "docker-compose.yml").read_text(encoding="utf-8")
        check(
            "collector docker-compose disables inherited healthcheck on both backfill services",
            compose_txt.count("disable: true") >= 2,
            f"disable_count={compose_txt.count('disable: true')}",
        )

        # 3. evaluate_collector_status, check_collector_health & HTTP webhook alert
        st_ok, rs_ok = col.evaluate_collector_status({
            "goes": {"consecutive_errors": 0},
            "mrms": {"consecutive_errors": 0},
            "asos": {"consecutive_errors": 0},
        })
        st_deg, rs_deg = col.evaluate_collector_status({
            "goes": {"consecutive_errors": 1},
            "mrms": {"consecutive_errors": 0},
            "asos": {"consecutive_errors": 0},
        })
        st_fail, rs_fail = col.evaluate_collector_status({
            "goes": {"consecutive_errors": col.HEALTHCHECK_MAX_CONSECUTIVE_ERRORS},
            "mrms": {"consecutive_errors": 0},
            "asos": {"consecutive_errors": 0},
        })
        check("collector status ok when core sources healthy", st_ok == "ok" and rs_ok == [], f"{st_ok}:{rs_ok}")
        check("collector status degraded on single transient error", st_deg == "degraded" and bool(rs_deg), f"{st_deg}:{rs_deg}")
        check("collector status failing at consecutive error cap", st_fail == "failing" and bool(rs_fail), f"{st_fail}:{rs_fail}")

        hc_root = tdir / "hc_data"
        status_path = hc_root / "live" / "_status.json"
        now_ts = dt.datetime.now(dt.timezone.utc)
        ok_missing, _ = col.check_collector_health(status_path, now=now_ts)
        check("collector healthcheck rejects missing _status.json", ok_missing is False)

        col.atomic_write_text(status_path, json.dumps({
            "updated_utc": now_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "overall_status": "starting",
            "reasons": [],
            "sources": {},
        }))
        ok_grace, _ = col.check_collector_health(status_path, now=now_ts + dt.timedelta(seconds=30))
        check("collector healthcheck allows starting state before first cycle finishes", ok_grace is True)

        col.atomic_write_text(status_path, json.dumps({
            "updated_utc": now_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "overall_status": "ok",
            "reasons": [],
            "sources": {},
        }))
        ok_fresh, _ = col.check_collector_health(status_path, now=now_ts)
        ok_stale, msg_stale = col.check_collector_health(
            status_path,
            now=now_ts + dt.timedelta(seconds=col.HEALTHCHECK_MAX_AGE_SEC + 120),
        )
        col.atomic_write_text(status_path, json.dumps({
            "updated_utc": now_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "overall_status": "failing",
            "reasons": ["goes failed 3 consecutive cycles"],
            "sources": {"goes": {"consecutive_errors": col.HEALTHCHECK_MAX_CONSECUTIVE_ERRORS}},
        }))
        ok_failing, _ = col.check_collector_health(status_path, now=now_ts)
        check("collector healthcheck passes fresh ok _status.json", ok_fresh is True)
        check("collector healthcheck rejects stale _status.json", ok_stale is False and "stale" in msg_stale, msg_stale)
        check("collector healthcheck rejects failing _status.json", ok_failing is False)

        received_http: list[dict] = []

        class _AlertHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                received_http.append({
                    "title": self.headers.get("Title"),
                    "auth": self.headers.get("Authorization"),
                    "body": self.rfile.read(length).decode("utf-8", "replace"),
                })
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args):
                return

        srv = HTTPServer(("127.0.0.1", 0), _AlertHandler)
        thr = threading.Thread(target=srv.handle_request, daemon=True)
        thr.start()
        old_url, old_tok = col.NOTIFY_URL, col.NOTIFY_TOKEN
        try:
            col.NOTIFY_URL = f"http://127.0.0.1:{srv.server_port}/weather-ml"
            col.NOTIFY_TOKEN = "YOUR_NOTIFY_TOKEN"
            sent = col.send_collector_alert("Collector degraded", "GOES transient S3 timeout", severity="error")
            thr.join(timeout=3.0)
        finally:
            col.NOTIFY_URL, col.NOTIFY_TOKEN = old_url, old_tok
            srv.server_close()
        check(
            "collector send_collector_alert delivers HTTP notification",
            sent.get("http") is True and len(received_http) == 1 and received_http[0]["title"] == "Collector degraded",
            str(received_http),
        )

        # ---- Wave 2a.4 (R4) automated MRMS storm-catalog discovery, resumable ledger, stratification & catalog merge
        import discover_storms as ds_mod

        # R4a. select_goes_satellite: operational GOES-16 vs GOES-19 cutover + S3 fallback probe
        t_pre19 = dt.datetime(2024, 7, 15, 18, 0, tzinfo=dt.timezone.utc)
        t_post19 = dt.datetime(2025, 6, 15, 18, 0, tzinfo=dt.timezone.utc)
        check(
            "Wave 2a.4 select_goes_satellite picks GOES-16 pre-cutover, GOES-19 post-cutover, and falls back when preferred bucket is empty",
            col.select_goes_satellite(t_pre19) == 16
            and col.select_goes_satellite(t_post19) == 19
            and col.select_goes_satellite(
                t_post19,
                probe_s3=True,
                list_hour_fn=lambda sat, _t: ("p", ["scan.nc"] if sat == 16 else []),
            ) == 16,
        )

        # R4b. Two-stage coarse-to-fine scanner skips fine probes on dry days, resumes from ledger, stratifies seasons/regimes, and merges cleanly
        disc_root = tdir / "storm_disc_data"
        curated_file = tdir / "curated_events.json"
        curated_file.write_text(
            json.dumps([
                {"name": "2024-06-01_curated_severe", "sat": 16, "start": "2024-06-01T12:00", "hours": 10, "label": "severe"}
            ]),
            encoding="utf-8",
        )

        # Synthetic 5-day archive across DJF, MAM, JJA, SON + 1 quiet clear-air day + 1 overlapping curated day
        synth_days = {
            "20230118": {"regime": "winter", "peak_h": 14, "span_h": 3, "site_dbz": 31.0, "dom_dbz": 33.0, "wide": True, "mesh": 0.0, "pflag": 3},
            "20240512": {"regime": "supercell", "peak_h": 20, "span_h": 2, "site_dbz": 56.0, "dom_dbz": 58.0, "wide": False, "mesh": 34.0, "pflag": 6},
            "20240601": {"regime": "overlap_curated", "peak_h": 15, "span_h": 2, "site_dbz": 48.0, "dom_dbz": 50.0, "wide": True, "mesh": 10.0, "pflag": 6},
            "20240720": {"regime": "squall_line", "peak_h": 18, "span_h": 3, "site_dbz": 44.0, "dom_dbz": 47.0, "wide": True, "mesh": 8.0, "pflag": 6},
            "20250922": {"regime": "convective", "peak_h": 19, "span_h": 1, "site_dbz": 39.0, "dom_dbz": 41.0, "wide": False, "mesh": 4.0, "pflag": 6},
            "20250923": {"regime": "quiet_dry", "peak_h": 12, "span_h": 0, "site_dbz": 0.0, "dom_dbz": 0.0, "wide": False, "mesh": 0.0, "pflag": 0},
        }
        crop_calls_by_day: dict[str, int] = {}

        def _fake_list_day(prod: str, day_dt: dt.datetime, refresh: bool = False):
            ymd = day_dt.strftime("%Y%m%d")
            if ymd not in synth_days:
                return []
            return [
                (
                    dt.datetime(day_dt.year, day_dt.month, day_dt.day, m // 60, m % 60, tzinfo=dt.timezone.utc),
                    f"{ymd}|{prod}|{m:04d}",
                )
                for m in range(0, 1440, 30)
            ]

        def _fake_nearest(prod: str, slot_dt: dt.datetime, refresh: bool = False):
            ymd = slot_dt.strftime("%Y%m%d")
            if ymd not in synth_days:
                return None, None
            m = (slot_dt.hour * 60 + slot_dt.minute) // 30 * 30
            return slot_dt, f"{ymd}|{prod}|{m:04d}"

        def _fake_read_crop(key: str):
            ymd, prod, m_str = key.split("|")
            spec = synth_days[ymd]
            hr = int(m_str) / 60.0
            in_storm = spec["span_h"] > 0 and abs(hr - spec["peak_h"]) <= (spec["span_h"] / 2.0)
            arr = np.zeros((nlat_c, nlon_c), dtype=np.float32)
            if prod == col.MRMS_PRODUCTS["reflectivity"]:
                crop_calls_by_day[ymd] = crop_calls_by_day.get(ymd, 0) + 1
                if in_storm:
                    if spec["wide"]:
                        arr[2:10, 2:14] = float(spec["dom_dbz"])  # broad footprint (>35% of 12x16 domain)
                    else:
                        arr[5:7, 7:9] = float(spec["dom_dbz"])    # compact core (<10% of domain)
                    arr[nlat_c // 2, nlon_c // 2] = float(spec["site_dbz"])
            elif prod == col.MRMS_PRODUCTS["mesh"]:
                if in_storm:
                    arr[nlat_c // 2, nlon_c // 2] = float(spec["mesh"])
            elif prod == col.MRMS_PRODUCTS["precip_flag"]:
                if in_storm:
                    arr[:, :] = float(spec["pflag"])
            return arr, lat_axis, lon_axis

        old_col_data, old_col_events = col.DATA, col.EVENTS
        try:
            col.DATA = disc_root
            col.EVENTS = curated_file
            # Run 1: cap at 2 days -> scans 2025-09-23 (quiet) + 2025-09-22 (convective) and writes resumable ledger
            res_part = ds_mod.discover_storm_catalog(
                start_date=dt.date(2023, 1, 18),
                end_date=dt.date(2025, 9, 23),
                target_events=10,
                coarse_minutes=60,
                fine_minutes=30,
                max_days_this_run=2,
                workers=2,
                probe_goes_s3=False,
                list_day_fn=_fake_list_day,
                read_crop_fn=_fake_read_crop,
                nearest_fn=_fake_nearest,
            )
            calls_after_part = dict(crop_calls_by_day)
            # Run 2: resume remaining days without re-probing already-scanned ledger days
            res_full = ds_mod.discover_storm_catalog(
                start_date=dt.date(2023, 1, 18),
                end_date=dt.date(2025, 9, 23),
                target_events=10,
                coarse_minutes=60,
                fine_minutes=30,
                max_days_this_run=None,
                workers=2,
                probe_goes_s3=False,
                list_day_fn=_fake_list_day,
                read_crop_fn=_fake_read_crop,
                nearest_fn=_fake_nearest,
            )
            merged_cat = col.load_events_catalog()
        finally:
            col.DATA, col.EVENTS = old_col_data, old_col_events

        disc_events = res_full["events"]
        disc_seasons = {ev["discovery"]["season"] for ev in disc_events}
        disc_regimes = {ev["label"] for ev in disc_events}
        sats_by_year = {ev["start"][:4]: ev["sat"] for ev in disc_events}
        check(
            "Wave 2a.4 discover_storm_catalog skips fine probes on dry days, resumes without re-probing ledger days, stratifies 4 seasons/regimes, and merges without overlapping curated events",
            res_part["newly_scanned_days_this_run"] == 2
            and len(calls_after_part) == 2
            and all(crop_calls_by_day.get(d_k) == calls_after_part[d_k] for d_k in calls_after_part)
            and crop_calls_by_day.get("20250923") == 24  # 24h / 60m = 24 coarse probes only, 0 Stage-B fine probes!
            and (crop_calls_by_day.get("20250922") or 0) > 24  # Stage-B fine probes triggered around 19Z storm!
            and disc_seasons == {"DJF", "MAM", "JJA", "SON"}
            and {"winter", "supercell", "squall_line", "convective"}.issubset(disc_regimes)
            and sats_by_year.get("2023") == 16
            and sats_by_year.get("2025") == 19
            and len(disc_events) == 4  # 2024-06-01 overlapping curated event excluded!
            and len(merged_cat) == 5
            and merged_cat[0]["name"] == "2024-06-01_curated_severe",
            f"calls={crop_calls_by_day} seasons={disc_seasons} regimes={disc_regimes} sats={sats_by_year} merged={[e['name'] for e in merged_cat]}",
        )

        # Wave 3 (R11 + §6): data contract doc, collector lockfile, hrit_ingest schema_version=2 lossless uint16 + DQF + lon_0 guard,
        #                    persistent live/_mrms_watermark.json catch-up with 1-LIST/product caching, MQTT field staleness, & clock alignment
        contract_doc = REPO / "docs" / "data-contract.md"
        col_lock = REPO / "collector" / "requirements.lock.txt"
        col_lock_lines = [
            ln.strip()
            for ln in (col_lock.read_text(encoding="utf-8").splitlines() if col_lock.is_file() else [])
            if ln.strip() and not ln.strip().startswith("#")
        ]
        check(
            "Wave 3 docs/data-contract.md and pinned collector/requirements.lock.txt exist and use strict == pins",
            contract_doc.is_file()
            and "schema_version" in contract_doc.read_text(encoding="utf-8")
            and len(col_lock_lines) >= 25
            and all("==" in ln for ln in col_lock_lines),
            f"contract={contract_doc.is_file()} lock_pkgs={len(col_lock_lines)}",
        )

        import hrit_ingest as hi_mod

        # 1. Lossless uint16 packing preserves sub-0.05 K split-window BTD (erased by float16) and masks DQF >= 2 to NaN
        raw_7b = np.full((7, 6, 8), 240.0, dtype=np.float32)
        raw_7b[0] = 0.41234
        raw_7b[4] = 228.032  # C13
        raw_7b[6] = 227.994  # C15 -> true BTD = +0.038 K (float16 rounds both 228.032 and 227.994 to 228.0 -> 0.000 K!)
        dqf_7b = np.zeros((7, 6, 8), dtype=np.uint8)
        dqf_7b[:, 0, 0] = 1    # conditionally usable -> kept
        dqf_7b[:, 1, 1] = 3    # invalid -> masked to NaN
        dqf_7b[:, 2, 2] = 255  # missing DQF sentinel -> kept
        pk_u16, pk_sc, pk_off, pk_fv, pk_dqf = hi_mod.pack_goes_float_bands(raw_7b, dqf=dqf_7b)
        unpacked_7b = hi_mod.unpack_goes_npz(
            {
                "bands_packed": pk_u16,
                "band_scales": pk_sc,
                "band_offsets": pk_off,
                "band_fill_values": pk_fv,
                "dqf": pk_dqf,
            }
        )
        fp16_btd = float(np.float16(228.032).astype(np.float32) - np.float16(227.994).astype(np.float32))
        u16_btd = float(unpacked_7b[4, 3, 3] - unpacked_7b[6, 3, 3])
        check(
            "Wave 3 R11 lossless uint16 GOES packing preserves 0.038 K split-window BTD within <=0.006 K (vs 0.000 K in float16) and masks DQF>=2",
            pk_u16.dtype == np.uint16
            and pk_dqf.dtype == np.uint8
            and abs(fp16_btd) < 1e-6
            and abs(u16_btd - 0.038) <= 0.006
            and bool(np.isfinite(unpacked_7b[:, 0, 0]).all())
            and bool(np.isnan(unpacked_7b[:, 1, 1]).all())
            and bool(np.isfinite(unpacked_7b[:, 2, 2]).all()),
            f"u16_btd={u16_btd:.4f} fp16_btd={fp16_btd:.4f}",
        )

        # 1b. Signed int16 ABI CMI (`_Unsigned=true`, `_FillValue=-1`) must pack without OverflowError
        signed_plane = np.array(
            [
                [28000, -1, 40000 - 65536],
                [0, 12345, -1],
            ],
            dtype=np.int16,
        )
        packed_signed, sc_signed, off_signed, fv_signed = hi_mod.pack_abi_integer_band(
            signed_plane,
            scale_factor=np.float32(0.005),
            add_offset=np.float32(100.0),
            fill_value=np.int16(-1),
            unsigned=True,
        )
        unpacked_signed = hi_mod.unpack_goes_npz(
            {
                "bands_packed": np.stack([packed_signed] * 7, axis=0),
                "band_scales": np.full(7, sc_signed, dtype=np.float32),
                "band_offsets": np.full(7, off_signed, dtype=np.float32),
                "band_fill_values": np.full(7, fv_signed, dtype=np.uint16),
            }
        )
        expect_valid = signed_plane.view(np.uint16).astype(np.float32) * np.float32(0.005) + np.float32(100.0)
        check(
            "Wave 3 R11 signed int16 ABI _FillValue=-1 packs as uint16 65535, fill pixels unpack to NaN, and valid counts round-trip",
            packed_signed.dtype == np.uint16
            and int(fv_signed) == 65535
            and int(packed_signed[0, 1]) == 65535
            and int(packed_signed[0, 2]) == 40000
            and bool(np.isnan(unpacked_signed[0, 0, 1]))
            and bool(np.isnan(unpacked_signed[0, 1, 2]))
            and abs(float(unpacked_signed[0, 0, 0]) - float(expect_valid[0, 0])) < 1e-4
            and abs(float(unpacked_signed[0, 0, 2]) - float(expect_valid[0, 2])) < 1e-4
            and abs(float(unpacked_signed[0, 1, 1]) - float(expect_valid[1, 1])) < 1e-4,
            f"fill={int(fv_signed)} packed={packed_signed.tolist()} unpacked={unpacked_signed[0].tolist()}",
        )

        # 2. Geostationary projection origin lon_0 guard rejects pre-operational checkout drift (-89.5 deg vs -75.2 deg)
        checkout_rejected = False
        try:
            hi_mod.validate_goes_projection_origin(
                {"longitude_of_projection_origin": -89.5},
                expected_lon0=-75.2,
                max_drift_deg=2.5,
                allow_checkout=False,
            )
        except ValueError:
            checkout_rejected = True
        checkout_allowed = hi_mod.validate_goes_projection_origin(
            {"longitude_of_projection_origin": -89.5},
            expected_lon0=-75.2,
            max_drift_deg=2.5,
            allow_checkout=True,
        )
        check(
            "Wave 3 R11 validate_goes_projection_origin rejects -89.5 deg checkout scan unless allow_checkout=True",
            checkout_rejected and abs(checkout_allowed - (-89.5)) < 1e-6,
        )

        # 3. Metadata-timestamped SatDump HRIT / MCMIPF NetCDF ingest + HRIT-vs-CMI comparison
        try:
            import xarray as xr

            w3_nc_dir = tdir / "w3_hrit"
            w3_nc_dir.mkdir(parents=True, exist_ok=True)
            proj_def = hi_mod.goes_align.DEFAULT_GOES_EAST_PROJ_ATTRS
            x0, x1, y0, y1 = hi_mod.domain_abi_xy_bounds(
                proj_def, (col.LAT_MIN, col.LAT_MAX, col.LON_MIN, col.LON_MAX)
            )
            nc_x = np.linspace(x0 - 4e-4, x1 + 4e-4, 32, dtype=np.float32)
            nc_y = np.linspace(y1 + 4e-4, y0 - 4e-4, 24, dtype=np.float32)
            data_vars = {
                "goes_imager_projection": xr.DataArray(np.int32(0), attrs=dict(proj_def)),
            }
            for bi_k, (b_nm, d_nm) in enumerate(zip(hi_mod.HRIT_BANDS, hi_mod.DQF_BANDS)):
                sc_b, off_b = (0.00031746, -0.05) if b_nm == "CMI_C02" else (0.038, 130.0)
                phys_val = 0.32 if b_nm == "CMI_C02" else (255.0 - 4.0 * bi_k)
                q_u16 = np.full((24, 32), int(round((phys_val - off_b) / sc_b)), dtype=np.uint16)
                # Domain crop starts near yi=1, xi=5 on this synthetic 24x32 grid.
                q_u16[2, 6] = np.uint16(65535)  # native ABI fill, stored as signed int16 -1
                q_plane = np.ascontiguousarray(q_u16).view(np.int16)
                dqf_plane = np.zeros((24, 32), dtype=np.uint8)
                dqf_plane[1, 5] = 2
                data_vars[b_nm] = xr.DataArray(
                    q_plane,
                    dims=("y", "x"),
                    attrs={
                        "scale_factor": np.float32(sc_b),
                        "add_offset": np.float32(off_b),
                        "_FillValue": np.int16(-1),
                        "_Unsigned": "true",
                    },
                )
                data_vars[d_nm] = xr.DataArray(dqf_plane, dims=("y", "x"))
            ds_synth = xr.Dataset(
                data_vars=data_vars,
                coords={"y": ("y", nc_y), "x": ("x", nc_x)},
                attrs={
                    "time_coverage_start": "2026-06-15T18:01:22.4Z",
                    "time_coverage_end": "2026-06-15T18:03:58.9Z",
                    "platform_ID": "G19",
                    "scene_id": "Full Disk",
                },
            )
            raw_nc_path = w3_nc_dir / "satdump_unlabeled_capture.nc"
            ds_synth.to_netcdf(raw_nc_path, engine="h5netcdf")
            ing_out = hi_mod.ingest_local_goes_file(
                raw_nc_path,
                w3_nc_dir / "goes_out",
                domain_bounds=(col.LAT_MIN, col.LAT_MAX, col.LON_MIN, col.LON_MAX),
            )
            with np.load(ing_out) as z_ing:
                ing_sv = int(z_ing["schema_version"])
                ing_start = str(z_ing["scan_start_utc"])
                ing_plat = str(z_ing["platform_id"])
                ing_unp = hi_mod.unpack_goes_npz(z_ing)
            # Build simulated 8-bit HRIT companion .npz and verify compare_hrit_vs_cmi_pair
            sim_8b = hi_mod.simulate_hrit_quantization(np.nan_to_num(ing_unp, nan=240.0), bit_depth=8)
            p_sim, sc_sim, off_sim, fv_sim, dqf_sim = hi_mod.pack_goes_float_bands(sim_8b)
            hrit_sim_npz = w3_nc_dir / "goes_out" / "20260615_1800_hrit8.npz"
            with np.load(ing_out) as z_orig:
                sim_payload = {k: z_orig[k] for k in z_orig.files}
            sim_payload.update({"bands_packed": p_sim, "band_scales": sc_sim, "band_offsets": off_sim, "band_fill_values": fv_sim, "dqf": dqf_sim})
            hi_mod.atomic_save_goes_npz(hrit_sim_npz, sim_payload)
            cmp_rep = hi_mod.compare_hrit_vs_cmi_pair(hrit_sim_npz, ing_out)
            check(
                "Wave 3 R11 ingest_local_goes_file derives 20260615_1800.npz from metadata timestamps (Z-suffixed) and compare_hrit_vs_cmi_pair scores BTDs",
                ing_out.name == "20260615_1800.npz"
                and ing_sv == 2
                and ing_start == "2026-06-15T18:01:22Z"
                and ing_plat == "G19"
                and bool(np.isnan(ing_unp[:, 0, 0]).all())
                and bool(np.isnan(ing_unp[:, 1, 1]).all())
                and (cmp_rep["brightness_temp_diffs"]["C13_minus_C15"]["rmse"] is not None)
                and float(cmp_rep["brightness_temp_diffs"]["C13_minus_C15"]["rmse"]) < 1.5,
                f"out={ing_out.name} sv={ing_sv} start={ing_start} btd_rmse={cmp_rep['brightness_temp_diffs']['C13_minus_C15']['rmse']}",
            )
        except ImportError as exc:
            skip("Wave 3 R11 xarray/h5netcdf NetCDF ingest test", f"missing optional package: {exc.name}")

        # 4. Persistent MRMS watermark >3h catch-up + at most 1 S3 LIST per product/day per cycle
        old_data_wm = col.DATA
        old_list_mrms = col.mrms_list_day
        old_read_mrms = col.read_mrms_crop
        try:
            wm_root = tdir / "w3_mrms_wm"
            col.DATA = wm_root
            col._mrms_listing_cache.clear()
            now_wm = dt.datetime(2026, 6, 20, 18, 5, tzinfo=dt.timezone.utc)
            # Watermark was 6 hours ago (12:00Z on same UTC day -> tests >3h catch-up without daily gap scan)
            col._save_mrms_watermark(
                {
                    "updated_utc": "2026-06-20T12:05:00Z",
                    "last_complete_slot_utc": "2026-06-20T12:00:00Z",
                    "last_daily_gap_scan_day": "2026-06-20",
                }
            )
            s3_list_calls: list[tuple[str, str]] = []

            def _mock_list_day(product: str, day_dt, refresh: bool = False):
                day_str = day_dt.strftime("%Y%m%d") if hasattr(day_dt, "strftime") else str(day_dt)
                ck = (product, day_str)
                if refresh or ck not in col._mrms_listing_cache:
                    s3_list_calls.append(ck)
                    base_d = dt.datetime.strptime(day_str, "%Y%m%d").replace(tzinfo=dt.timezone.utc)
                    col._mrms_listing_cache[ck] = [
                        (base_d + dt.timedelta(minutes=10 * i), f"CONUS/{product}/{day_str}-{10 * i // 60:02d}{10 * i % 60:02d}00.grib2.gz")
                        for i in range(144)
                    ]
                return col._mrms_listing_cache[ck]

            def _mock_read_crop(s3_key: str):
                la = np.linspace(col.LAT_MAX, col.LAT_MIN, 5, dtype=np.float32)
                lo = np.linspace(col.LON_MIN, col.LON_MAX, 6, dtype=np.float32)
                return np.full((5, 6), 12.0, dtype=np.float32), la, lo

            col.mrms_list_day = _mock_list_day
            col.read_mrms_crop = _mock_read_crop
            col.live_mrms(now_wm)
            wm_after = col._load_mrms_watermark()
            cyc_mrms = dict(col._last_cycle_details.get("mrms") or {})
        finally:
            col.DATA = old_data_wm
            col.mrms_list_day = old_list_mrms
            col.read_mrms_crop = old_read_mrms
            col._mrms_listing_cache.clear()
        check(
            "Wave 3 §6 live_mrms recovers 6h (37 slots) from persistent _mrms_watermark.json with <=1 S3 LIST per product/day",
            cyc_mrms.get("window_slots") == 37
            and cyc_mrms.get("saved") == 37
            and len(s3_list_calls) == len(col.MRMS_PRODUCTS)
            and wm_after.get("last_complete_slot_utc") == "2026-06-20T18:00:00Z",
            f"cyc={cyc_mrms} list_calls={len(s3_list_calls)} wm={wm_after}",
        )

        # 4b. Live MRMS must see files published between cycles even when the S3
        # client caches directory listings unless refresh=True. Status must not
        # report MRMS ok while recent window slots are missing.
        class _CachedListingFS:
            def __init__(self) -> None:
                self.objects: dict[str, list[str]] = {}
                self.dircache: dict[str, list[str]] = {}
                self.list_calls: list[tuple[str, bool]] = []

            def put_slot(self, slot_dt: dt.datetime) -> None:
                for product in col.MRMS_PRODUCTS.values():
                    prefix = f"{col.MRMS_BUCKET}/CONUS/{product}/{slot_dt:%Y%m%d}/"
                    key = f"{prefix}MRMS_{product}_{slot_dt:%Y%m%d}-{slot_dt:%H%M%S}.grib2.gz"
                    bucket = self.objects.setdefault(prefix, [])
                    if key not in bucket:
                        bucket.append(key)

            def ls(self, prefix: str, refresh: bool = False, **_kwargs):
                pref = prefix if str(prefix).endswith("/") else f"{prefix}/"
                self.list_calls.append((pref, bool(refresh)))
                if not refresh and pref in self.dircache:
                    cached = list(self.dircache[pref])
                    if not cached:
                        raise FileNotFoundError(pref)
                    return cached
                keys = list(self.objects.get(pref, []))
                self.dircache[pref] = keys
                if not keys:
                    raise FileNotFoundError(pref)
                return keys

        def _synth_crop(_key: str):
            la = np.linspace(col.LAT_MAX, col.LAT_MIN, 5, dtype=np.float32)
            lo = np.linspace(col.LON_MIN, col.LON_MAX, 6, dtype=np.float32)
            return np.full((5, 6), 8.0, dtype=np.float32), la, lo

        old_data_live = col.DATA
        old_fs_fn = col.fs
        old_read_live = col.read_mrms_crop
        old_log = col.log
        fake_fs = _CachedListingFS()
        live_logs: list[str] = []
        try:
            live_root = tdir / "mrms_live_listing"
            col.DATA = live_root
            col.fs = lambda: fake_fs
            col.read_mrms_crop = _synth_crop
            col.log = lambda *a: live_logs.append(" ".join(str(x) for x in a))
            col._mrms_listing_cache.clear()

            cycle1_now = dt.datetime(2026, 6, 21, 12, 25, tzinfo=dt.timezone.utc)
            cycle1_latest = dt.datetime(2026, 6, 21, 12, 20, tzinfo=dt.timezone.utc)
            slot = cycle1_latest - dt.timedelta(hours=3)
            while slot <= cycle1_latest:
                fake_fs.put_slot(slot)
                slot += dt.timedelta(minutes=10)
            col._save_mrms_watermark(
                {
                    "updated_utc": "2026-06-21T12:15:00Z",
                    "last_complete_slot_utc": "2026-06-21T12:10:00Z",
                    "last_daily_gap_scan_day": "2026-06-21",
                }
            )
            col.live_mrms(cycle1_now)
            cycle1_details = dict(col._last_cycle_details.get("mrms") or {})
            cycle1_lists = len(fake_fs.list_calls)
            newest_cycle1 = live_root / "live" / "2026" / "06" / "21" / "mrms" / "20260621_1220.npz"
            check(
                "live_mrms cycle 1 saves the current complete window",
                newest_cycle1.is_file() and int(cycle1_details.get("missing_slots", -1)) == 0,
                f"details={cycle1_details} exists={newest_cycle1.is_file()}",
            )

            cycle2_now = dt.datetime(2026, 6, 21, 12, 35, tzinfo=dt.timezone.utc)
            new_slot = dt.datetime(2026, 6, 21, 12, 30, tzinfo=dt.timezone.utc)
            fake_fs.put_slot(new_slot)
            live_logs.clear()
            col.live_mrms(cycle2_now)
            cycle2_details = dict(col._last_cycle_details.get("mrms") or {})
            new_out = live_root / "live" / "2026" / "06" / "21" / "mrms" / "20260621_1230.npz"
            cycle2_lists = fake_fs.list_calls[cycle1_lists:]
            check(
                "live_mrms saves a slot published between cycles despite s3fs listing cache",
                new_out.is_file() and int(cycle2_details.get("saved", 0)) >= 1 and int(cycle2_details.get("missing_slots", -1)) == 0,
                f"details={cycle2_details} exists={new_out.is_file()} logs={live_logs}",
            )
            check(
                "live_mrms refreshes each MRMS product/day listing at most once per cycle",
                0 < len(cycle2_lists) <= len(col.MRMS_PRODUCTS) * 2
                and all(refresh for _pref, refresh in cycle2_lists),
                f"cycle2_lists={cycle2_lists}",
            )

            cycle3_now = dt.datetime(2026, 6, 21, 12, 45, tzinfo=dt.timezone.utc)
            live_logs.clear()
            col.live_mrms(cycle3_now)
            cycle3_details = dict(col._last_cycle_details.get("mrms") or {})
            already_msg = any("already complete" in line for line in live_logs)
            st_missing, rs_missing = col.evaluate_collector_status({
                "goes": {"consecutive_errors": 0, "status": "ok"},
                "mrms": {"consecutive_errors": 0, "status": "degraded", "details": cycle3_details},
                "asos": {"consecutive_errors": 0, "status": "ok"},
            })
            check(
                "live_mrms does not claim slots are complete when the newest published files are absent",
                int(cycle3_details.get("missing_slots", 0)) >= 1
                and bool(cycle3_details.get("latest_missing"))
                and not already_msg
                and any("missing or incomplete" in line for line in live_logs),
                f"details={cycle3_details} logs={live_logs}",
            )
            check(
                "collector status is degraded when recent MRMS slots are missing",
                st_missing == "degraded" and any("mrms missing slots" in r for r in rs_missing),
                f"{st_missing}:{rs_missing} details={cycle3_details}",
            )
        finally:
            col.DATA = old_data_live
            col.fs = old_fs_fn
            col.read_mrms_crop = old_read_live
            col.log = old_log
            col._mrms_listing_cache.clear()

        # 5. MQTT per-sensor staleness expiry + CallbackAPIVersion.VERSION2 preference + deterministic clock-aligned sleep
        old_data_mq = col.DATA
        try:
            mq_root = tdir / "w3_mqtt"
            col.DATA = mq_root
            with col._station_lock:
                col._station["event"] = "2026-06-20T18:10:00Z"
                col._station["fields"] = {
                    "eventDate": "2026-06-20T18:10:00Z",
                    "windSpeed": 19.5,           # stale (>1800s old)
                    "temperatureOutdoor": 73.2,  # fresh
                }
                col._station["field_ts"] = {
                    "eventDate": 3000.0,
                    "windSpeed": 100.0,
                    "temperatureOutdoor": 2995.0,
                }
                col._station["written"] = set()
            col._station_flush("2026-06-20T18:10:00Z", now_mono=3000.0)
            st_jsonl = mq_root / "live" / "2026" / "06" / "20" / "local_station.jsonl"
            st_rec = json.loads(st_jsonl.read_text(encoding="utf-8").splitlines()[-1])
        finally:
            col.DATA = old_data_mq

        class _FakeMqttV2:
            class CallbackAPIVersion:
                VERSION1 = "v1"
                VERSION2 = "v2"

            def __init__(self):
                self.used = None

            def Client(self, api_ver=None, client_id=""):
                self.used = (api_ver, client_id)
                return self.used

        fake_mq = _FakeMqttV2()
        _cli_obj, api_v_num = col._create_mqtt_client(fake_mq, "test-cid")
        sleep_aligned = col.next_clock_aligned_sleep_sec(
            dt.datetime(2026, 6, 20, 12, 3, 0, tzinfo=dt.timezone.utc),
            interval_sec=600,
            offset_sec=90,
            min_sleep_sec=5.0,
        )
        sleep_near_mark = col.next_clock_aligned_sleep_sec(
            dt.datetime(2026, 6, 20, 12, 11, 28, tzinfo=dt.timezone.utc),
            interval_sec=600,
            offset_sec=90,
            min_sleep_sec=5.0,
        )
        check(
            "Wave 3 §6 MQTT station expires stale offline sensor fields, prefers paho VERSION2, and aligns live sleep to 10-min UTC marks",
            "windSpeed" not in st_rec
            and abs(float(st_rec.get("temperatureOutdoor", 0.0)) - 73.2) < 1e-6
            and api_v_num == 2
            and fake_mq.used == ("v2", "test-cid")
            and abs(sleep_aligned - 510.0) < 1e-3
            and abs(sleep_near_mark - 602.0) < 1e-3,
            f"rec={st_rec} api={api_v_num} sleep={(sleep_aligned, sleep_near_mark)}",
        )

        # 5b. Wave 4 P2 F6 (MRMS auxiliary product aging) & F10 (persistent background MQTT publisher + topic opt-out)
        aux_p = tdir / "w4_mrms_aux" / "20260620_1000.npz"
        aux_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            aux_p,
            schema_version=np.int32(2),
            reflectivity=np.full((4, 4), 19.0, dtype=np.float16),
            precip_rate=np.zeros((4, 4), dtype=np.float16),
            precip_flag=np.zeros((4, 4), dtype=np.int8),
            mesh=np.full((4, 4), np.nan, dtype=np.float16),
            lat=np.linspace(col.LAT_MAX, col.LAT_MIN, 4, dtype=np.float32),
            lon=np.linspace(col.LON_MIN, col.LON_MAX, 4, dtype=np.float32),
            missing=np.array(["mesh"], dtype=str),
        )
        refl_miss_p = tdir / "w4_mrms_aux" / "20260620_1010.npz"
        np.savez_compressed(
            refl_miss_p,
            schema_version=np.int32(2),
            reflectivity=np.full((4, 4), np.nan, dtype=np.float16),
            precip_rate=np.zeros((4, 4), dtype=np.float16),
            precip_flag=np.zeros((4, 4), dtype=np.int8),
            mesh=np.zeros((4, 4), dtype=np.float16),
            lat=np.linspace(col.LAT_MAX, col.LAT_MIN, 4, dtype=np.float32),
            lon=np.linspace(col.LON_MIN, col.LON_MAX, 4, dtype=np.float32),
            missing=np.array(["reflectivity"], dtype=str),
        )
        sl_f6 = dt.datetime(2026, 6, 20, 10, 0, tzinfo=dt.timezone.utc)
        check(
            "Wave 4 P2 F6 mrms_slot_needs_refetch ages out missing auxiliary products after MRMS_AUX_RETRY_MINUTES while never aging out missing reflectivity",
            col.mrms_slot_needs_refetch(aux_p) is True
            and col.mrms_slot_needs_refetch(aux_p, slot=sl_f6, now=sl_f6 + dt.timedelta(minutes=45), aux_retry_minutes=90) is True
            and col.mrms_slot_needs_refetch(aux_p, slot=sl_f6, now=sl_f6 + dt.timedelta(minutes=95), aux_retry_minutes=90) is False
            and col.mrms_slot_needs_refetch(refl_miss_p, slot=sl_f6, now=sl_f6 + dt.timedelta(minutes=180), aux_retry_minutes=90) is True,
            "mrms_slot_needs_refetch aux aging mismatch",
        )

        class _W4PubInfo:
            rc = 0

        class _W4PubClient:
            def __init__(self, cid=""):
                self.cid = cid
                self.connected = True
                self.on_connect = None
                self.on_disconnect = None
                self.connects = 0
                self.pubs = 0

            def username_pw_set(self, u, p=None):
                pass

            def reconnect_delay_set(self, min_delay=1, max_delay=120):
                pass

            def connect_async(self, h, p, keepalive=60):
                self.connects += 1

            def loop_start(self):
                if self.connected and self.on_connect is not None:
                    self.on_connect(self, None, None, 0)

            def loop_stop(self):
                pass

            def disconnect(self):
                pass

            def is_connected(self):
                return self.connected

            def publish(self, topic, payload="", qos=0, retain=False):
                if not self.connected:
                    raise RuntimeError("unconnected publish")
                self.pubs += 1
                return _W4PubInfo()

        class _W4MqttMod:
            def __init__(self):
                self.clients = []

            def Client(self, client_id=""):
                c = _W4PubClient(client_id)
                self.clients.append(c)
                return c

        old_mq_host = col.MQTT_HOST
        col._reset_mqtt_publisher()
        try:
            col.MQTT_HOST = "mqtt-broker.example.lan"
            w4_mq = _W4MqttMod()
            r_opt_out = col._publish_mqtt_message("none", {"x": 1}, mqtt_mod=w4_mq)
            r_pub1 = col._publish_mqtt_message("weather-ml/heartbeat/collector", {"c": 1}, retain=True, mqtt_mod=w4_mq)
            r_pub2 = col._publish_mqtt_message("weather-ml/heartbeat/collector", {"c": 2}, retain=True, mqtt_mod=w4_mq)
            w4_mq.clients[0].connected = False
            if w4_mq.clients[0].on_disconnect is not None:
                w4_mq.clients[0].on_disconnect(w4_mq.clients[0], None, 1)
            r_disconn = col._publish_mqtt_message("weather-ml/heartbeat/collector", {"c": 3}, retain=True, mqtt_mod=w4_mq)
        finally:
            col._reset_mqtt_publisher()
            col.MQTT_HOST = old_mq_host
        check(
            "Wave 4 P2 F10 _publish_mqtt_message reuses one persistent client, skips unconnected publishes cleanly, and honors topic opt-out",
            (not r_opt_out)
            and r_pub1
            and r_pub2
            and (not r_disconn)
            and len(w4_mq.clients) == 1
            and w4_mq.clients[0].connects == 1
            and w4_mq.clients[0].pubs == 2,
            f"clients={len(w4_mq.clients)} res={(r_opt_out, r_pub1, r_pub2, r_disconn)}",
        )


def test_acars_wx_logger() -> None:
    """ACARS/VDL2 weather logger: format parsers, schema, daily UTC files, idempotency."""
    proc = run_py([str(REPO / "scripts" / "test_acars_wx_logger.py")], apply_synth_env())
    check("acars wx logger tests", proc.returncode == 0, (proc.stdout + proc.stderr)[-800:])


def test_privacy_check() -> None:
    """Privacy checker unit tests plus a full-tree audit when git is available."""
    proc = run_py([str(REPO / "scripts" / "test_privacy_check.py")], apply_synth_env())
    output = proc.stdout + proc.stderr
    if "skipped: git unavailable" in output:
        print("skipped: git unavailable")
    check("privacy checker tests", proc.returncode == 0, output[-800:])


# ---------------------------------------------------------------- trainer
def _import_trainer():
    for k, v in SYNTH.items():
        os.environ[k] = v
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(TRAINER_SRC))
    import numpy as np
    import wm_config as cfg
    import train_weather as tw
    import infer_live as inf
    import grid_nexrad as grid
    return np, cfg, tw, inf, grid


def test_trainer() -> None:
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        raise Failure("trainer tests need numpy")

    np, cfg, tw, inf, grid = _import_trainer()

    check("trainer imports", True)
    li, lj = tw.site_box_indices()
    check("trainer site box non-empty", len(li) > 0 and len(lj) > 0, f"{len(li)}x{len(lj)}")
    check("trainer grid matches config", tw.NLAT == cfg.NLAT and tw.NLON == cfg.NLON)
    check("trainer nexrad grid axes", grid.LATS.shape == (cfg.NLAT,) and grid.LONS.shape == (cfg.NLON,))
    check("trainer latitude axis descends", bool(np.all(np.diff(grid.LATS) < 0)))
    check("trainer longitude axis ascends", bool(np.all(np.diff(grid.LONS) > 0)))

    y = np.array([0.0, 12.5, 35.0, 55.0, np.nan], dtype=float)
    m = tw.reg_metrics(y, y)
    check("persistence baseline zero error", m.get("n") == 4 and m.get("mae") == 0.0 and m.get("rmse") == 0.0, str(m))
    shifted = tw.reg_metrics(y, y + 2.0)
    check("persistence baseline finite error", math.isfinite(shifted["mae"]) and abs(shifted["mae"] - 2.0) < 1e-9, str(shifted))
    perfect = tw.csi(np.array([40.0, 10.0, 36.0]), np.array([41.0, 5.0, 35.0]), thr=35.0)
    check("csi perfect separation", perfect["csi"] == 1.0, str(perfect))
    miss = tw.csi(np.array([40.0]), np.array([10.0]), thr=35.0)
    check("csi missed event", miss["csi"] == 0.0 and miss["misses"] == 1, str(miss))

    if hasattr(tw, "normalize_goes_stack"):
        mean = np.full(7, 270.0, dtype=np.float32)
        std = np.full(7, 20.0, dtype=np.float32)
        frames = {}
        for o in tw.HIST_OFFSETS:
            a = np.full((7, 8, 8), 270.0, dtype=np.float32)
            a[0, 0, 0] = np.nan
            a[3, 1, 1] = 290.0
            frames[o] = a
        z = tw.normalize_goes_stack(frames, mean, std)
        check("goes stack shape", z.shape == (4 * 7, 8, 8), str(z.shape))
        check("goes stack finite", bool(np.isfinite(z).all()))
        check("goes nan becomes zero z-score", abs(float(z[0, 0, 0])) < 1e-6, str(z[0, 0, 0]))
        check("goes normalized bounded", float(np.max(np.abs(z))) < 8.0, str(float(np.max(np.abs(z)))))
        buggy = (0.0 - 270.0) / 20.0
        check("goes nan is not the -13 sigma fill", abs(float(z[0, 0, 0]) - buggy) > 5.0, str(buggy))
        check("goes finite pixel standardized", abs(float(z[3, 1, 1]) - 1.0) < 1e-5, str(z[3, 1, 1]))
    else:
        skip("normalize_goes_stack", "helper lands with the pending training fixes")

    try:
        import pandas as pd
    except ImportError:
        skip("surface station deltas", "pandas not installed")
        pd = None
    if pd is not None:
        t = dt.datetime(2026, 1, 1, 12, 0, 0)
        rows = [
            {"station": "AAAA", "valid": t - dt.timedelta(minutes=60), "tmpf": 40.0, "dwpf": 30.0, "relh": 50.0, "sknt": 5.0, "gust": 8.0, "alti": 30.0, "vsby": 10.0},
            {"station": "AAAA", "valid": t - dt.timedelta(minutes=5), "tmpf": 42.0, "dwpf": 31.0, "relh": 52.0, "sknt": 6.0, "gust": 9.0, "alti": 30.1, "vsby": 10.0},
            {"station": "BBBB", "valid": t - dt.timedelta(minutes=5), "tmpf": 80.0, "dwpf": 60.0, "relh": 70.0, "sknt": 4.0, "gust": 4.0, "alti": 29.9, "vsby": 8.0},
        ]
        surf = pd.DataFrame(rows)
        feats = tw.surface_features(surf, None, t)
        trend = feats.get("sfc_tmpf_trend1h")
        check("surface trend finite", trend is not None and math.isfinite(float(trend)), str(trend))
        src = Path(tw.__file__).read_text(encoding="utf-8")
        if 'groupby("station")' in src:
            check("per-station tmpf delta", abs(float(trend) - 2.0) < 1e-6, f"expected 2.0, got {trend}")
        else:
            check("surface trend bounded", abs(float(trend)) < 80.0, str(trend))

        local = pd.DataFrame(
            {
                "valid": [t - dt.timedelta(minutes=60), t - dt.timedelta(minutes=5)],
                "temperatureOutdoor": [50.0, 53.0],
                "dewpoint": [40.0, 41.0],
                "humidityOutdoor": [60.0, 61.0],
                "barometricPressureRelative": [30.0, 29.9],
                "windSpeed": [3.0, 4.0],
                "windGust": [5.0, 6.0],
                "rainHourly": [0.0, 0.0],
                "solarRadiation": [100.0, 120.0],
            }
        )
        lfeats = tw.surface_features(None, local, t)
        lt = lfeats.get("local_temp_trend1h")
        check("local temp trend finite", lt is not None and math.isfinite(float(lt)), str(lt))
        check("local temp trend reasonable", abs(float(lt)) < 30.0, str(lt))

    check("anomaly threshold positive", float(inf.LARGE_ERR_DBZ) > 0)

    def large(pred, act):
        return abs(pred - act) > inf.LARGE_ERR_DBZ

    def false_alarm(pred, act):
        return pred >= 35 and act < 10

    def missed(pred, act):
        return act >= 35 and pred < 15

    check("+60 large error detected", large(50.0, 20.0) is True)
    check("+60 large error quiet", large(22.0, 20.0) is False)
    check("+60 false alarm detected", false_alarm(40.0, 5.0) is True)
    check("+60 missed storm detected", missed(5.0, 45.0) is True)
    infer_src = Path(inf.__file__).read_text(encoding="utf-8")
    if 'if "stage2_refl" in srec and h == 30:' in infer_src:
        skip("stage2 +60 anomaly checks", "scoring change lands with the pending training fixes")
    else:
        check("stage2 anomaly checks include +60", 'if "stage2_refl" in srec:' in infer_src)

    from pathlib import PurePosixPath, PureWindowsPath

    shallow = PureWindowsPath(r"W:\historical\20250501\goes\sample.nc")
    shallow_tag = tw.cache_path_tag(shallow)
    illegal = set('<>:"/\\|?*')
    check(
        "windows drive root excluded from cache tag",
        ":" not in shallow_tag and not (set(shallow_tag) & illegal),
        shallow_tag,
    )
    check(
        "windows shallow cache tag keeps event directories",
        shallow_tag == "historical_20250501_goes",
        shallow_tag,
    )
    live = PureWindowsPath(r"W:\live\2026\12\27\goes\sample.nc")
    live_tag = tw.cache_path_tag(live)
    check("windows live cache tag stays year-month-day", live_tag == "2026_12_27_goes", live_tag)
    unc = PureWindowsPath(r"\\fileserver\share\historical\20250501\goes\sample.nc")
    unc_tag = tw.cache_path_tag(unc)
    check(
        "unc share root excluded from cache tag",
        unc_tag == "historical_20250501_goes" and not (set(unc_tag) & illegal),
        unc_tag,
    )
    posix = PurePosixPath("/historical/20250501/goes/sample.nc")
    posix_tag = tw.cache_path_tag(posix)
    check("posix root excluded from cache tag", posix_tag == "historical_20250501_goes", posix_tag)
    goes_name = f"v2_{tw._GOES_CFG_HASH}_{shallow_tag}_{tw._safe_cache_component(shallow.stem)}.npy"
    check(
        "windows shallow goes cache filename is legal",
        goes_name.endswith("_historical_20250501_goes_sample.npy") and not (set(goes_name) & illegal),
        goes_name,
    )

    try:
        import torch
    except ImportError:
        skip("stage2 unet forward", "torch not installed")
        torch = None
    if torch is not None:
        torch.manual_seed(0)
        UNet = tw.build_unet()
        model = UNet()
        model.eval()
        x = torch.zeros(1, 28, 32, 32)
        with torch.no_grad():
            yhat = model(x)
        check("unet output shape", tuple(yhat.shape) == (1, 3, 32, 32), str(tuple(yhat.shape)))
        check("unet output finite", bool(torch.isfinite(yhat).all()))
        check("unet output bounded", float(yhat.abs().max()) < 50.0, str(float(yhat.abs().max())))
        xr = torch.randn(1, 28, 32, 32) * 0.5
        with torch.no_grad():
            yr = model(xr)
        check("unet random input finite", bool(torch.isfinite(yr).all()))
        check("unet random input bounded", float(yr.abs().max()) < 100.0, str(float(yr.abs().max())))

    # ---- Wave 1 checks: shared Stage 1 feature contract, splits, clamping, pruning, anomalies
    synth_frames = {o: np.full((7, tw.OUT_H, tw.OUT_W), 275.0, dtype=np.float16) for o in tw.HIST_OFFSETS}
    t_now = dt.datetime(2026, 6, 1, 18, 0, 0)
    row_empty = tw.build_feature_row(synth_frames, None, None, t_now, None, None)
    row_alias = inf.build_stage1_row(synth_frames, None, None, t_now, None, None)
    check(
        "shared stage1 row emits all canonical columns when sensors absent",
        list(row_empty.keys()) == tw.STAGE1_FEATURE_COLUMNS and len(tw.STAGE1_FEATURE_COLUMNS) >= 124,
        str(len(row_empty)),
    )
    check(
        "infer_live build_stage1_row delegates identically to train_weather",
        list(row_alias.keys()) == list(row_empty.keys())
        and all(
            (math.isnan(row_alias[k]) and math.isnan(row_empty[k])) or abs(row_alias[k] - row_empty[k]) < 1e-9
            for k in row_empty
        ),
    )
    check(
        "surface_features pre-populates sfc_* and local_* keys as NaN",
        all(k in row_empty and math.isnan(row_empty[k]) for k in ("sfc_tmpf", "sfc_gust", "local_temp", "local_pres_trend1h")),
    )

    k1 = inf.anomaly_key("stale_mrms", t0=None, now=dt.datetime(2026, 6, 1, 10, 15))
    k2 = inf.anomaly_key("stale_mrms", t0=None, now=dt.datetime(2026, 6, 1, 11, 15))
    ks = inf.anomaly_key("stale_mrms", t0=dt.datetime(2026, 6, 1, 10, 0), horizon=30)
    check("timeless anomaly key buckets by UTC hour", k1 != k2 and "run_hour:2026-06-01T10" in k1, f"{k1} vs {k2}")
    check("slot anomaly key stays slot-scoped", ks == "stale_mrms|2026-06-01T10:00:00Z|30", ks)

    wm_eval = tw.full_refl_eval(
        np.array([0.0, 0.0, 25.0, 40.0]),
        np.array([0.0, 1.0, 24.0, 36.0]),
        np.array([0.0, 0.0, 20.0, 30.0]),
    )
    check("wet_only subset counts only >=20 dBZ cases", wm_eval["wet_only"]["n"] == 2, str(wm_eval["wet_only"]))
    check("wet_only csi35 computed", wm_eval["wet_only"]["csi35"]["hits"] == 1, str(wm_eval["wet_only"]["csi35"]))

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # 1. live_day_surface_files prefers surface_asos_daily.csv over 144 snapshots
        day_dir = tdir / "live" / "2026" / "06" / "01"
        day_dir.mkdir(parents=True)
        (day_dir / "surface_asos_0000.csv").write_text("station,valid,tmpf\nAAAA,2026-06-01 00:00,70\n", encoding="utf-8")
        (day_dir / "surface_asos_0010.csv").write_text("station,valid,tmpf\nAAAA,2026-06-01 00:10,70\n", encoding="utf-8")
        (day_dir / "surface_asos_daily.csv").write_text("station,valid,tmpf\nAAAA,2026-06-01 00:10,70\n", encoding="utf-8")
        picked = tw.live_day_surface_files(day_dir)
        check("live_day_surface_files prefers daily csv", picked == [day_dir / "surface_asos_daily.csv"], str(picked))

        # 2. cached_radar clamps sub-zero clear-air dBZ (-8.5) to 0.0 when torch is available
        if torch is not None:
            old_fc = tw.FRAME_CACHE
            try:
                tw.FRAME_CACHE = tdir / "frame_cache"
                rpath = tdir / "mrms" / "20260601_1200.npz"
                rpath.parent.mkdir(parents=True)
                neg_grid = np.full((tw.NLAT, tw.NLON), -8.5, dtype=np.float16)
                np.savez_compressed(rpath, reflectivity=neg_grid)
                cr = tw.cached_radar(rpath, "mrms")
                check("cached_radar clamps negative clear-air dBZ to 0.0", float(cr["site_refl_max"]) == 0.0, str(cr["site_refl_max"]))
            finally:
                tw.FRAME_CACHE = old_fc

        # 3. stratified split + persisted fixed benchmark across growing live days
        fake_samples = []
        fake_radar = {}
        base_t = dt.datetime(2025, 5, 1, 0, 0)
        for gi, (gname, gkind, peak) in enumerate([
            ("ev_storm_a", "historical", 42.0),
            ("ev_storm_b", "historical", 48.0),
            ("ev_storm_c", "historical", 36.0),
            ("ev_storm_d", "historical", 52.0),
            ("live_2026-06-01", "live", 0.0),
            ("live_2026-06-02", "live", 0.0),
            ("live_2026-06-03", "live", 0.0),
        ]):
            for si in range(4):
                rp = Path(f"/synth/{gname}/{si}.npz")
                fake_radar[(rp, "mrms")] = {"site_refl_max": np.float32(peak)}
                fake_samples.append({
                    "group": gname,
                    "kind": gkind,
                    "t": base_t + dt.timedelta(days=gi * 5, minutes=si * 10),
                    "radar_src": "mrms",
                    "goes": {},
                    "radar": {0: rp, 30: rp, 60: rp},
                })
        ckpt_tmp = tdir / "ckpts"
        tr1, va1, bm1, _note1, skind1 = tw.split_samples(fake_samples, radar_arr=fake_radar, ckpt_dir=ckpt_tmp, persist_benchmark=True)
        tr_g = {s["group"] for s in tr1}
        va_g = {s["group"] for s in va1}
        bm_g = {s["group"] for s in bm1}
        check("stratified split kind", skind1 == "stratified_event_day", skind1)
        check("stratified splits pairwise disjoint", not (tr_g & va_g) and not (tr_g & bm_g) and not (va_g & bm_g))
        check("val includes storm group", any(g.startswith("ev_storm_") for g in va_g), str(va_g))
        check("benchmark includes storm group", any(g.startswith("ev_storm_") for g in bm_g), str(bm_g))
        check("train includes live day", any(g.startswith("live_") for g in tr_g), str(tr_g))

        # Add a new live day and verify benchmark_groups.json keeps benchmark identical
        rp_new = Path("/synth/live_2026-06-04/0.npz")
        fake_radar[(rp_new, "mrms")] = {"site_refl_max": np.float32(0.0)}
        fake_samples_day2 = [*fake_samples, {
            "group": "live_2026-06-04",
            "kind": "live",
            "t": base_t + dt.timedelta(days=50),
            "radar_src": "mrms",
            "goes": {},
            "radar": {0: rp_new, 30: rp_new, 60: rp_new},
        }]
        _tr2, _va2, bm2, _note2, _skind2 = tw.split_samples(fake_samples_day2, radar_arr=fake_radar, ckpt_dir=ckpt_tmp, persist_benchmark=True)
        check("persisted benchmark stays fixed as live days grow", {s["group"] for s in bm2} == bm_g, f"{bm_g} vs {{s['group'] for s in bm2}}")

        # 3b. benchmark_groups.json stays pinned even when dry-only unless reseed_benchmark=True
        ckpt_pin = tdir / "ckpts_pin"
        tw.atomic_write_json(ckpt_pin / "benchmark_groups.json", {"groups": ["live_2026-06-02"]})
        _trp, _vap, bmp, _notep, _ = tw.split_samples(
            fake_samples, radar_arr=fake_radar, ckpt_dir=ckpt_pin, persist_benchmark=True, reseed_benchmark=False
        )
        check(
            "dry benchmark_groups.json stays pinned without --reseed-benchmark",
            {s["group"] for s in bmp} == {"live_2026-06-02"},
            str({s["group"] for s in bmp}),
        )
        _trr, _var, bmr, _noter, _ = tw.split_samples(
            fake_samples, radar_arr=fake_radar, ckpt_dir=ckpt_pin, persist_benchmark=True, reseed_benchmark=True
        )
        reseeded_doc = __import__("json").loads((ckpt_pin / "benchmark_groups.json").read_text(encoding="utf-8"))
        check(
            "reseed_benchmark re-selects storm benchmark and records previous_groups",
            any(s["group"].startswith("ev_storm_") for s in bmr)
            and reseeded_doc.get("previous_groups") == ["live_2026-06-02"],
            str(reseeded_doc),
        )

        # 3c. reseed/prune must not keep incumbent train/val groups, and unknown provenance refuses reseed
        ckpt_leg = tdir / "ckpts_legacy_reseed"
        ckpt_leg.mkdir(parents=True, exist_ok=True)
        (ckpt_leg / "s1").mkdir()
        (ckpt_leg / "s2.pt").write_bytes(b"x")
        tw.atomic_write_json(
            ckpt_leg / "current.json",
            {
                "run_id": "legacy_r1",
                "stage1_dir": "s1",
                "stage2_best": "s2.pt",
                "train_groups": ["ev_storm_a", "ev_storm_b", "live_2026-06-01"],
                "val_groups": ["ev_storm_c"],
            },
        )
        tw.atomic_write_json(ckpt_leg / "benchmark_groups.json", {"groups": ["ev_storm_a", "live_2026-06-02"]})
        _trl, _val, bml, _notel, _ = tw.split_samples(
            fake_samples, radar_arr=fake_radar, ckpt_dir=ckpt_leg, persist_benchmark=True, reseed_benchmark=True
        )
        bml_g = {s["group"] for s in bml}
        check(
            "legacy current.json top-level train/val groups are excluded from --reseed-benchmark",
            bml_g and not (bml_g & {"ev_storm_a", "ev_storm_b", "ev_storm_c", "live_2026-06-01"}),
            str(bml_g),
        )

        ckpt_unk = tdir / "ckpts_unknown_reseed"
        ckpt_unk.mkdir(parents=True, exist_ok=True)
        (ckpt_unk / "s1").mkdir()
        (ckpt_unk / "s2.pt").write_bytes(b"x")
        tw.atomic_write_json(ckpt_unk / "current.json", {"run_id": "unk", "stage1_dir": "s1", "stage2_best": "s2.pt"})
        tw.atomic_write_json(ckpt_unk / "benchmark_groups.json", {"groups": ["live_2026-06-02"]})
        before_unk = (ckpt_unk / "benchmark_groups.json").read_text(encoding="utf-8")
        _tru, _vau, bmu, _noteu, _ = tw.split_samples(
            fake_samples, radar_arr=fake_radar, ckpt_dir=ckpt_unk, persist_benchmark=True, reseed_benchmark=True
        )
        check(
            "reseed with unknown incumbent provenance keeps the existing benchmark file",
            {s["group"] for s in bmu} == {"live_2026-06-02"}
            and (ckpt_unk / "benchmark_groups.json").read_text(encoding="utf-8") == before_unk,
            str({s["group"] for s in bmu}),
        )

        ckpt_fb = tdir / "ckpts_reseed_fallback"
        ckpt_fb.mkdir(parents=True, exist_ok=True)
        (ckpt_fb / "s1").mkdir()
        (ckpt_fb / "s2.pt").write_bytes(b"x")
        tw.atomic_write_json(
            ckpt_fb / "current.json",
            {
                "run_id": "fb",
                "stage1_dir": "s1",
                "stage2_best": "s2.pt",
                "train_groups": ["ev_storm_a", "ev_storm_b", "ev_storm_c", "live_2026-06-01", "live_2026-06-02"],
                "val_groups": ["live_2026-06-03"],
            },
        )
        tw.atomic_write_json(ckpt_fb / "benchmark_groups.json", {"groups": ["ev_storm_a", "ev_storm_d"]})
        _trf, _vaf, bmf, _notef, _ = tw.split_samples(
            fake_samples, radar_arr=fake_radar, ckpt_dir=ckpt_fb, persist_benchmark=True, reseed_benchmark=True
        )
        bmf_g = {s["group"] for s in bmf}
        saved_fb = __import__("json").loads((ckpt_fb / "benchmark_groups.json").read_text(encoding="utf-8"))
        check(
            "reseed fallback drops leaked incumbent training groups instead of preserving them",
            "ev_storm_a" not in bmf_g and "ev_storm_a" not in (saved_fb.get("groups") or []),
            str({"bench": sorted(bmf_g), "saved": saved_fb}),
        )

        ckpt_pr = tdir / "ckpts_prune_all"
        ckpt_pr.mkdir(parents=True, exist_ok=True)
        (ckpt_pr / "s1").mkdir()
        (ckpt_pr / "s2.pt").write_bytes(b"x")
        tw.atomic_write_json(
            ckpt_pr / "current.json",
            {
                "run_id": "pr",
                "stage1_dir": "s1",
                "stage2_best": "s2.pt",
                "train_groups": ["ev_storm_a", "ev_storm_b"],
                "val_groups": ["live_2026-06-01"],
            },
        )
        tw.atomic_write_json(ckpt_pr / "benchmark_groups.json", {"groups": ["ev_storm_a", "ev_storm_b"]})
        _trp2, _vap2, bmp2, notep2, _ = tw.split_samples(
            fake_samples, radar_arr=fake_radar, ckpt_dir=ckpt_pr, persist_benchmark=True
        )
        bmp2_g = {s["group"] for s in bmp2}
        check(
            "prune removes an all-leaked benchmark and does not keep those groups beside grown clean ones",
            "ev_storm_a" not in bmp2_g and "ev_storm_b" not in bmp2_g,
            str(bmp2_g),
        )
        warn_clean = tw.benchmark_bootstrap_warning(bmp2_g or ["only"], set(), min_groups=tw.PROMOTION_BOOTSTRAP_MIN_GROUPS)
        check(
            "clean benchmark below the paired-bootstrap minimum is surfaced",
            (len(bmp2_g) >= tw.PROMOTION_BOOTSTRAP_MIN_GROUPS and warn_clean is None)
            or (warn_clean is not None and "clean_benchmark_below_bootstrap_min" in warn_clean)
            or (len(bmp2_g) < tw.PROMOTION_BOOTSTRAP_MIN_GROUPS and "clean_benchmark_below_bootstrap_min" in notep2),
            str({"bench": sorted(bmp2_g), "note": notep2, "warn": warn_clean}),
        )

        # 4. prune_run_dirs never deletes active or rollback run_ids
        runs_dir = ckpt_tmp / "runs"
        for rid in ("20260101_050000", "20260102_050000", "20260103_050000", "20260104_050000",
                    "20260105_050000", "20260106_050000", "20260107_050000",
                    "20260107_060000_smoke", "20260107_070000_smoke", "20260107_080000_smoke"):
            (runs_dir / rid).mkdir(parents=True, exist_ok=True)
        tw.atomic_write_json(ckpt_tmp / "current.json", {"run_id": "20260101_050000", "previous_run_id": "20260102_050000"})
        tw.prune_run_dirs(ckpt_tmp, keep_full=3, keep_smoke=1)
        remaining = {p.name for p in runs_dir.iterdir()}
        check(
            "prune_run_dirs protects active and previous_run_id",
            "20260101_050000" in remaining and "20260102_050000" in remaining and len([x for x in remaining if x.endswith("_smoke")]) == 1,
            str(sorted(remaining)),
        )

        # 5. prune_stale_frame_cache removes superseded prefixes (v1_/v3_) and old .tmp files only
        fc_tmp = tdir / "fc_prune"
        (fc_tmp / "goes").mkdir(parents=True)
        (fc_tmp / "radar").mkdir(parents=True)
        keep_g = fc_tmp / "goes" / f"{tw.GOES_CACHE_PREFIX}keep.npy"
        stale_g = fc_tmp / "goes" / "v1_deadbeef_stale.npy"
        keep_r = fc_tmp / "radar" / f"{tw.RADAR_CACHE_PREFIX}keep.npz"
        stale_r = fc_tmp / "radar" / "v3_deadbeef_stale.npz"
        old_tmp = fc_tmp / "radar" / f"{tw.RADAR_CACHE_PREFIX}part.npz.tmp111.npz"
        fresh_tmp = fc_tmp / "radar" / f"{tw.RADAR_CACHE_PREFIX}part.npz.tmp222.npz"
        for fp in (keep_g, stale_g, keep_r, stale_r, old_tmp, fresh_tmp):
            fp.write_bytes(b"synthetic-cache-payload")
        old_ts = dt.datetime.now().timestamp() - 7200.0
        os.utime(old_tmp, (old_ts, old_ts))
        pruned_fc = tw.prune_stale_frame_cache(fc_tmp, min_tmp_age_s=3600.0)
        check(
            "prune_stale_frame_cache removes stale prefixes and aged tmp files",
            pruned_fc["files_removed"] == 3
            and keep_g.exists()
            and keep_r.exists()
            and fresh_tmp.exists()
            and not stale_g.exists()
            and not stale_r.exists()
            and not old_tmp.exists(),
            str(pruned_fc),
        )

        # 6. promote_staged_run writes current.json + active_summary.json with split provenance and cleans stale boosters
        ckpt_prom = tdir / "ckpts_prom"
        run_d = ckpt_prom / "runs" / "20260201_050000"
        (run_d / "stage1_lgbm").mkdir(parents=True)
        (run_d / "stage2_unet").mkdir(parents=True)
        (ckpt_prom / "stage1_lgbm").mkdir(parents=True)
        (ckpt_prom / "stage1_lgbm" / "obsolete_prob.txt").write_text("stale", encoding="utf-8")
        (run_d / "stage1_lgbm" / "y_refl_30.txt").write_text("booster", encoding="utf-8")
        (run_d / "stage1_lgbm" / "feature_columns.json").write_text("[]", encoding="utf-8")
        (run_d / "stage1_lgbm" / "schema_meta.json").write_text("{}", encoding="utf-8")
        (run_d / "stage2_unet" / "best.pt").write_bytes(b"pt")
        tw.promote_staged_run(
            "20260201_050000",
            run_d,
            "20260131_050000",
            split_info={"train_groups": ["g_tr"], "val_groups": ["g_va"], "benchmark_groups": ["g_bm"]},
            summary_obj={"run_id": "20260201_050000", "is_active_production": True, "promotion": {"promoted": True}},
            ckpt_root=ckpt_prom,
        )
        resolved_prom = tw.resolve_active_checkpoints(ckpt_prom)
        check(
            "promote_staged_run records split provenance and active_summary.json",
            resolved_prom["source"] == "current.json"
            and resolved_prom["has_split_provenance"] is True
            and resolved_prom["benchmark_groups"] == ["g_bm"]
            and (ckpt_prom / "active_summary.json").is_file()
            and not (ckpt_prom / "stage1_lgbm" / "obsolete_prob.txt").exists(),
            str(resolved_prom),
        )

        # 7. Wave 1.1: 10-min lagged MRMS trend span normalization, Platt calibration, err_block NaN guard, Stage 2 wet_only alignment
        row_span20 = tw.build_feature_row(
            synth_frames, None, None, t_now, {"site_refl_max": 30.0}, {"site_refl_max": 20.0}, radar_trend_span_min=20.0
        )
        row_span30 = inf.build_stage1_row(
            synth_frames, None, None, t_now, {"site_refl_max": 30.0}, {"site_refl_max": 20.0}, radar_trend_span_min=30.0
        )
        check(
            "lagged 20-min radar delta scales to 30-min rate",
            abs(float(row_span20["radar_site_refl_trend30"]) - 15.0) < 1e-6
            and abs(float(row_span30["radar_site_refl_trend30"]) - 10.0) < 1e-6,
            f"20m->{row_span20['radar_site_refl_trend30']} 30m->{row_span30['radar_site_refl_trend30']}",
        )

        p_raw = np.array([0.05, 0.20, 0.50, 0.85], dtype=float)
        p_id = tw.apply_platt_calibration(p_raw, {"a": 1.0, "b": 0.0})
        p_cal = tw.apply_platt_calibration(p_raw, {"a": 1.15, "b": -0.75})
        check("platt identity preserves raw probabilities", bool(np.allclose(p_id, p_raw)))
        check(
            "platt calibration stays bounded and monotonic",
            bool(np.all((p_cal >= 0.0) & (p_cal <= 1.0)) and np.all(np.diff(p_cal) > 0)),
            str(p_cal),
        )
        check(
            "stage1 exceedance classifiers drop balanced class_weight distortion",
            'class_weight="balanced"' not in Path(tw.__file__).read_text(encoding="utf-8"),
        )

        eb_nan = inf.err_block(12.0, 10.0, float("nan"))
        check(
            "err_block guards non-finite persistence",
            eb_nan["abs_err"] == 2.0 and eb_nan["persist_abs_err"] is None and eb_nan["t0_actual"] is None,
            str(eb_nan),
        )

        if torch is not None:
            UNet = tw.build_unet()
            m_s2 = UNet()
            m_s2.eval()
            g_p = Path("/synth/s2_wet/goes.npz")
            r0_p = Path("/synth/s2_wet/r0.npz")
            rt_p = Path("/synth/s2_wet/rt.npz")
            g_dict = {g_p: np.full((7, tw.OUT_H, tw.OUT_W), 270.0, dtype=np.float16)}
            r0_grid = np.zeros((tw.OUT_H, tw.OUT_W), dtype=np.float16)
            r0_grid[:10, :12] = np.float16(30.0)  # >= 20 dBZ at t0
            rt_grid = np.full((tw.OUT_H, tw.OUT_W), 5.0, dtype=np.float16)  # < 20 dBZ at t+30 (decayed storm)
            r_dict = {
                (r0_p, "mrms"): {"refl": r0_grid},
                (rt_p, "mrms"): {"refl": rt_grid},
            }
            s_sub = [{
                "group": "g_wet",
                "kind": "historical",
                "t": t_now,
                "radar_src": "mrms",
                "goes": {o: g_p for o in tw.HIST_OFFSETS},
                "radar": {0: r0_p, 30: rt_p, 60: rt_p},
            }]
            ev_s2, _ = tw.evaluate_stage2_model(
                m_s2, s_sub, g_dict, r_dict,
                np.full(7, 270.0, np.float32), np.full(7, 15.0, np.float32),
                device=torch.device("cpu"), batch_size=2,
            )
            pb_s2 = tw.stage2_persistence_baselines(s_sub, lambda s, lead: r_dict.get((s["radar"].get(lead), s["radar_src"])))
            n_mod_wet = ev_s2["refl_p30"]["wet_only"]["n_pixels"]
            n_per_wet = pb_s2["persistence_baseline_refl_p30"]["wet_only"]["n_pixels"]
            check(
                "stage2 model and persistence share identical wet_only pixel mask",
                n_mod_wet == 120 and n_per_wet == 120,
                f"model={n_mod_wet} persist={n_per_wet}",
            )
            if pd is not None:
                miss_cand = tw.decide_promotion(
                    smoke=False,
                    no_promote=False,
                    force_promote=False,
                    cand_s1_bundle={"models": {"y_refl_30": object()}, "feat_cols": [], "direct_feat_cols": [], "prob_models": {}},
                    cand_s2_metrics={"finite": True, "refl_p30": {}},
                    eval_df=pd.DataFrame(),
                    eval_samples=s_sub,
                    goes_arr=g_dict,
                    radar_arr=r_dict,
                    device=torch.device("cpu"),
                    workers=0,
                    active_info=resolved_prom,
                    eval_groups=["g_bm"],
                    eval_split="benchmark",
                )
                check(
                    "decide_promotion rejects missing candidate evaluation metrics",
                    miss_cand["promoted"] is False and miss_cand["reason"] == "sanity_failed_missing_candidate_metrics",
                    str(miss_cand),
                )

        # ---- Wave 1.5 trainer, scoring, notify & ops checks
        import json
        import re
        import shutil
        import socket
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        # 8. Windows os.replace retry helper & dotfile/.tmp rejection
        real_replace = os.replace
        flaky_calls = 0
        retry_target = tdir / "retry_atomic.json"
        try:
            def _flaky_replace(src_p, dst_p):
                nonlocal flaky_calls
                flaky_calls += 1
                if flaky_calls < 3:
                    raise PermissionError("synthetic Windows file lock")
                return real_replace(src_p, dst_p)

            os.replace = _flaky_replace
            tw.atomic_write_json(retry_target, {"ok": True})
        finally:
            os.replace = real_replace
        check(
            "atomic_write_json retries transient PermissionError on os.replace",
            flaky_calls == 3 and json.loads(retry_target.read_text(encoding="utf-8")) == {"ok": True},
            f"calls={flaky_calls}",
        )
        check(
            "goes_slot and radar_slot reject dotfile and .tmp artifacts",
            tw.goes_slot(".OR_ABI-L2-MCMIPC-M6_G19_s20260010001177.npz.tmp.99") is None
            and tw.goes_slot("OR_ABI-L2-MCMIPC-M6_G19_s20260010001177.npz.tmp.99") is None
            and tw.radar_slot(".20260601_1200.npz") is None
            and tw.radar_slot("20260601_1200.npz.tmp.99") is None,
        )

        # 9. Radar coverage validity: missing reflectivity vs clear-air dry vs radar outage + cache mtime invalidation
        if torch is not None:
            old_fc2 = tw.FRAME_CACHE
            try:
                tw.FRAME_CACHE = tdir / "frame_cache_w15"
                m_dir = tdir / "mrms_w15"
                m_dir.mkdir(parents=True, exist_ok=True)
                nan_full = np.full((tw.NLAT, tw.NLON), np.nan, dtype=np.float16)
                zero_pr = np.zeros((tw.NLAT, tw.NLON), dtype=np.float16)

                # Partial MRMS slot where reflectivity was missing -> must be NaN / invalid, NEVER 0.0 dBZ
                p_part = m_dir / "20260601_1300.npz"
                np.savez_compressed(p_part, reflectivity=nan_full, precip_rate=zero_pr, missing=np.array(["reflectivity"]))
                cr_part = tw.cached_radar(p_part, "mrms")
                check(
                    "cached_radar marks partial mrms missing reflectivity as NaN (not 0 dBZ)",
                    not tw.is_site_radar_valid(cr_part)
                    and math.isnan(float(cr_part["site_refl_max"]))
                    and float(cr_part["site_refl_valid"]) == 0.0
                    and bool(np.isnan(cr_part["refl"]).all()),
                    str({k: cr_part.get(k) for k in ("site_refl_max", "site_refl_valid", "refl_missing")}),
                )
                check(
                    "infer_live refl_for_compare keeps invalid radar frame all-NaN",
                    bool(np.isnan(inf.refl_for_compare(cr_part)).all()),
                )

                # Repair the partial MRMS file in place -> mtime invalidates stale cache entry automatically
                repaired_refl = np.full((tw.NLAT, tw.NLON), 32.0, dtype=np.float16)
                np.savez_compressed(p_part, reflectivity=repaired_refl, precip_rate=zero_pr, missing=np.array([], dtype=str))
                bump_ts = p_part.stat().st_mtime + 5.0
                os.utime(p_part, (bump_ts, bump_ts))
                cr_rep = tw.cached_radar(p_part, "mrms")
                check(
                    "cached_radar invalidates cache when repaired mrms file has newer mtime",
                    tw.is_site_radar_valid(cr_rep) and abs(float(cr_rep["site_refl_max"]) - 32.0) < 0.5,
                    str(cr_rep.get("site_refl_max")),
                )

                # Covered clear-air dry MRMS slot (-99 reflectivity -> NaN, finite precip_rate=0) -> valid 0.0 dBZ
                p_dry = m_dir / "20260601_1310.npz"
                np.savez_compressed(p_dry, reflectivity=nan_full, precip_rate=zero_pr, missing=np.array([], dtype=str))
                cr_dry = tw.cached_radar(p_dry, "mrms")
                check(
                    "cached_radar keeps covered clear-air dry mrms slot valid at 0.0 dBZ",
                    tw.is_site_radar_valid(cr_dry)
                    and float(cr_dry["site_refl_max"]) == 0.0
                    and float(cr_dry["site_refl_valid"]) == 1.0,
                    str({k: cr_dry.get(k) for k in ("site_refl_max", "site_refl_valid")}),
                )

                # True radar outage (-999 reflectivity -> NaN and -3/-999 precip_rate/precip_flag -> NaN/-3) -> invalid NaN
                p_out = m_dir / "20260601_1320.npz"
                out_pflag = np.full((tw.NLAT, tw.NLON), -3, dtype=np.int16)
                np.savez_compressed(
                    p_out,
                    reflectivity=nan_full,
                    precip_rate=nan_full,
                    precip_flag=out_pflag,
                    missing=np.array([], dtype=str),
                )
                cr_out = tw.cached_radar(p_out, "mrms")
                check(
                    "cached_radar marks no-coverage radar outage as invalid NaN",
                    not tw.is_site_radar_valid(cr_out) and math.isnan(float(cr_out["site_refl_max"])),
                    str({k: cr_out.get(k) for k in ("site_refl_max", "site_refl_valid")}),
                )
            finally:
                tw.FRAME_CACHE = old_fc2

        # 10. Strict causal <= t0 surface cutoffs (reject t+3m ASOS and t+1m local lookahead)
        if pd is not None:
            t_cut = dt.datetime(2026, 6, 1, 15, 0, 0)
            surf_lookahead = pd.DataFrame([
                {"station": "AAAA", "valid": t_cut - dt.timedelta(minutes=10), "tmpf": 60.0, "dwpf": 50.0, "relh": 70.0, "sknt": 5.0, "gust": 8.0, "alti": 30.0, "vsby": 10.0},
                {"station": "AAAA", "valid": t_cut + dt.timedelta(minutes=3), "tmpf": 99.0, "dwpf": 80.0, "relh": 95.0, "sknt": 40.0, "gust": 55.0, "alti": 29.1, "vsby": 1.0},
            ])
            local_lookahead = pd.DataFrame({
                "valid": [t_cut - dt.timedelta(minutes=4), t_cut + dt.timedelta(minutes=1)],
                "temperatureOutdoor": [61.0, 95.0],
                "dewpoint": [51.0, 82.0],
                "humidityOutdoor": [68.0, 99.0],
                "barometricPressureRelative": [30.02, 29.20],
                "windSpeed": [4.0, 45.0],
                "windGust": [6.0, 60.0],
                "rainHourly": [0.0, 2.5],
                "solarRadiation": [300.0, 0.0],
            })
            cf = tw.surface_features(surf_lookahead, local_lookahead, t_cut)
            check(
                "surface_features enforces strict causal <= t0 cutoff on ASOS and local station",
                abs(float(cf["sfc_tmpf"]) - 60.0) < 1e-6 and abs(float(cf["local_temp"]) - 61.0) < 1e-6,
                f"sfc_tmpf={cf['sfc_tmpf']} local_temp={cf['local_temp']}",
            )

        # 11. Shared persistence selector + training t0-10m lag simulation preserving 126-column schema
        fake_r_by_off = {
            0: {"site_refl_max": float("nan"), "site_refl_valid": 0.0, "refl_missing": 1},  # partial t0
            -10: {"site_refl_max": 28.0, "site_refl_valid": 1.0, "site_prate_max": 2.0},
            -40: {"site_refl_max": 18.0, "site_refl_valid": 1.0, "site_prate_max": 0.5},
        }
        sel_res = tw.select_persistence_radar(lambda off: fake_r_by_off.get(off), prefer_lag_min=0, allow_lag10_fallback=True)
        check(
            "select_persistence_radar skips invalid t0 and anchors 30-min trend to t0-40m",
            sel_res["lag_min"] == 10 and sel_res["rm30_offset_min"] == -40 and sel_res["trend_span_min"] == 30.0,
            str(sel_res),
        )
        check(
            "oof platt calibrator aligns tree count with classifier without 200-tree cap",
            "min(200," not in Path(tw.__file__).read_text(encoding="utf-8"),
        )
        if pd is not None:
            g_lag = Path("/synth/lag/goes.npz")
            r_lag0 = Path("/synth/lag/r0.npz")
            r_lag10 = Path("/synth/lag/rm10.npz")
            r_lag30 = Path("/synth/lag/rm30.npz")
            r_lag40 = Path("/synth/lag/rm40.npz")
            r_tgt = Path("/synth/lag/rt.npz")
            g_map = {g_lag: np.full((7, tw.OUT_H, tw.OUT_W), 272.0, dtype=np.float16)}
            r_map = {
                (r_lag0, "mrms"): {"site_refl_max": np.float32(30.0), "site_refl_valid": np.float32(1.0), "site_prate_max": np.float32(2.0)},
                (r_lag10, "mrms"): {"site_refl_max": np.float32(22.0), "site_refl_valid": np.float32(1.0), "site_prate_max": np.float32(1.0)},
                (r_lag30, "mrms"): {"site_refl_max": np.float32(15.0), "site_refl_valid": np.float32(1.0), "site_prate_max": np.float32(0.5)},
                (r_lag40, "mrms"): {"site_refl_max": np.float32(12.0), "site_refl_valid": np.float32(1.0), "site_prate_max": np.float32(0.2)},
                (r_tgt, "mrms"): {"site_refl_max": np.float32(35.0), "site_refl_valid": np.float32(1.0), "site_prate_max": np.float32(3.0)},
            }
            lag_samples = [
                {
                    "group": "ev_lag",
                    "kind": "historical",
                    "t": t_now + dt.timedelta(minutes=10 * i),
                    "radar_src": "mrms",
                    "goes": {o: g_lag for o in tw.HIST_OFFSETS},
                    "radar": {-40: r_lag40, -30: r_lag30, -10: r_lag10, 0: r_lag0, 30: r_tgt, 60: r_tgt},
                }
                for i in range(24)
            ]
            df_lag = tw.featurize_samples(
                lag_samples, g_map, r_map, {"ev_lag": (None, None)},
                simulate_lag10_prob=0.35, rng=np.random.default_rng(42),
            )
            lags_seen = set(df_lag["_radar_lag_min"].dropna().astype(int).tolist())
            feat_cols_present = [c for c in df_lag.columns if not c.startswith(("y_", "_")) and c not in ("group", "kind", "radar_src", "t")]
            check(
                "featurize lag simulation mixes lag-0 and lag-10 rows across canonical Wave 2a.2 schema without doy_sin/doy_cos",
                lags_seen == {0, 10}
                and feat_cols_present == tw.STAGE1_FEATURE_COLUMNS
                and len(feat_cols_present) == 180
                and "doy_sin" not in feat_cols_present
                and "doy_cos" not in feat_cols_present,
                f"lags={lags_seen} ncols={len(feat_cols_present)}",
            )

        # 12. Stage 2 nexrad_gridded wet_only pixel parity when t0 has uncovered NaN pixels & tightened bootstrap gate
        if torch is not None:
            UNet = tw.build_unet()
            m_nx = UNet()
            m_nx.eval()
            g_nx = Path("/synth/nx_wet/goes.npz")
            r0_nx = Path("/synth/nx_wet/r0.npz")
            rt_nx = Path("/synth/nx_wet/rt.npz")
            r0_nx_grid = np.full((tw.OUT_H, tw.OUT_W), np.nan, dtype=np.float16)
            r0_nx_grid[:, : tw.OUT_W // 2] = np.float16(0.0)  # only left half inside radar range at t0
            rt_nx_grid = np.full((tw.OUT_H, tw.OUT_W), 26.0, dtype=np.float16)  # >= 20 dBZ across whole grid at t+30
            r_nx_dict = {
                (r0_nx, "nexrad_gridded"): {"refl": r0_nx_grid, "site_refl_valid": np.float32(1.0), "site_refl_max": np.float32(0.0)},
                (rt_nx, "nexrad_gridded"): {"refl": rt_nx_grid, "site_refl_valid": np.float32(1.0), "site_refl_max": np.float32(26.0)},
            }
            s_nx = [{
                "group": "g_nexrad",
                "kind": "historical",
                "t": t_now,
                "radar_src": "nexrad_gridded",
                "goes": {o: g_nx for o in tw.HIST_OFFSETS},
                "radar": {0: r0_nx, 30: rt_nx, 60: rt_nx},
            }]
            ev_nx, _ = tw.evaluate_stage2_model(
                m_nx, s_nx, {g_nx: np.full((7, tw.OUT_H, tw.OUT_W), 270.0, np.float16)}, r_nx_dict,
                np.full(7, 270.0, np.float32), np.full(7, 15.0, np.float32),
                device=torch.device("cpu"), batch_size=1,
            )
            pb_nx = tw.stage2_persistence_baselines(s_nx, lambda s, lead: r_nx_dict.get((s["radar"].get(lead), s["radar_src"])))
            expected_paired_px = tw.OUT_H * (tw.OUT_W // 2)
            expected_unpaired_px = tw.OUT_H * (tw.OUT_W - tw.OUT_W // 2)
            check(
                "stage2 nexrad_gridded overall and wet_only pixel counts match persistence and separate all_target vs unpaired pixels",
                ev_nx["refl_p30"]["n_pixels"] == pb_nx["persistence_baseline_refl_p30"]["n_pixels"] == expected_paired_px
                and ev_nx["refl_p30"]["wet_only"]["n_pixels"] == pb_nx["persistence_baseline_refl_p30"]["wet_only"]["n_pixels"] == expected_paired_px
                and ev_nx["refl_p30"].get("all_target_n_pixels") == tw.OUT_H * tw.OUT_W
                and ev_nx["refl_p30"].get("unpaired_n_pixels") == expected_unpaired_px,
                f"model={ev_nx['refl_p30']} persist={pb_nx['persistence_baseline_refl_p30']}",
            )

            if pd is not None:
                inc_s1_dummy = tdir / "legacy_inc_s1"
                inc_s1_dummy.mkdir(parents=True, exist_ok=True)
                inc_s2_dummy = tdir / "legacy_inc_s2.pt"
                inc_s2_dummy.write_bytes(b"placeholder-legacy-pt")
                legacy_active = {
                    "source": "legacy",
                    "run_id": None,
                    "has_split_provenance": False,
                    "train_groups": [],
                    "val_groups": [],
                    "benchmark_groups": [],
                    "stage1_dir": inc_s1_dummy,
                    "stage2_best": inc_s2_dummy,
                }

                class _ZeroBooster:
                    def predict(self, x):
                        return np.zeros(len(x), dtype=float)

                fake_s1_bundle = {
                    "models": {"y_refl_30": _ZeroBooster()},
                    "direct_models": {"y_refl_30": _ZeroBooster()},
                    "feat_cols": ["radar_site_max_t0"],
                    "direct_feat_cols": ["goes_c13_site_t0"],
                    "target_mode": "residual",
                    "prob_models": {},
                    "prob_calibrators": {},
                    "prob_thresholds": {},
                }
                # Missing persistence baseline (radar_site_max_t0 is NaN, only direct fallback predicts) must reject bootstrap
                df_no_pers = pd.DataFrame([{"radar_site_max_t0": np.nan, "goes_c13_site_t0": 270.0, "y_refl_30": 15.0}])
                rej_nopers = tw.decide_promotion(
                    smoke=False,
                    no_promote=False,
                    force_promote=False,
                    cand_s1_bundle=fake_s1_bundle,
                    cand_s2_metrics={"finite": True, "refl_p30": {"rmse": 4.0}},
                    eval_df=df_no_pers,
                    eval_samples=s_nx,
                    goes_arr={g_nx: np.full((7, tw.OUT_H, tw.OUT_W), 270.0, np.float16)},
                    radar_arr=r_nx_dict,
                    device=torch.device("cpu"),
                    workers=0,
                    active_info=legacy_active,
                    eval_groups=["g_nexrad"],
                    eval_split="benchmark",
                )
                check(
                    "decide_promotion bootstrap rejects None persistence baseline",
                    rej_nopers["promoted"] is False and "missing_stage1_persistence_baseline" in str(rej_nopers["reason"]),
                    str(rej_nopers),
                )

                # High Stage 2 RMSE (18.0 dBZ, previously under 25.0 cap) must be rejected by tightened Stage 2 bootstrap gate
                df_valid_pers = pd.DataFrame([
                    {"radar_site_max_t0": 10.0, "goes_c13_site_t0": 270.0, "y_refl_30": 10.0},
                    {"radar_site_max_t0": 25.0, "goes_c13_site_t0": 255.0, "y_refl_30": 25.0},
                ])
                r_dict_valid = {
                    (r0_p, "mrms"): {"refl": r0_grid, "site_refl_valid": np.float32(1.0), "site_refl_max": np.float32(30.0)},
                    (rt_p, "mrms"): {"refl": rt_grid, "site_refl_valid": np.float32(1.0), "site_refl_max": np.float32(5.0)},
                }
                rej_s2_high = tw.decide_promotion(
                    smoke=False,
                    no_promote=False,
                    force_promote=False,
                    cand_s1_bundle=fake_s1_bundle,
                    cand_s2_metrics={"finite": True, "refl_p30": {"rmse": 18.0}},
                    eval_df=df_valid_pers,
                    eval_samples=s_sub,
                    goes_arr=g_dict,
                    radar_arr=r_dict_valid,
                    device=torch.device("cpu"),
                    workers=0,
                    active_info=legacy_active,
                    eval_groups=["g_wet"],
                    eval_split="benchmark",
                )
                check(
                    "decide_promotion bootstrap rejects Stage 2 RMSE above tightened bound",
                    rej_s2_high["promoted"] is False and "stage2_refl_p30_rmse 18.000 > bootstrap_limit" in str(rej_s2_high["reason"]),
                    str(rej_s2_high),
                )

        # 13. Legacy checkpoint backup on first pre-current.json promotion
        ckpt_leg = tdir / "ckpts_legacy_backup"
        (ckpt_leg / "stage1_lgbm").mkdir(parents=True)
        (ckpt_leg / "stage2_unet").mkdir(parents=True)
        (ckpt_leg / "stage1_lgbm" / "y_refl_30.txt").write_text("legacy-s1-booster", encoding="utf-8")
        (ckpt_leg / "stage2_unet" / "best.pt").write_bytes(b"legacy-s2-weights")
        new_run_d = ckpt_leg / "runs" / "20260602_050000"
        (new_run_d / "stage1_lgbm").mkdir(parents=True)
        (new_run_d / "stage2_unet").mkdir(parents=True)
        (new_run_d / "stage1_lgbm" / "y_refl_30.txt").write_text("new-s1-booster", encoding="utf-8")
        (new_run_d / "stage2_unet" / "best.pt").write_bytes(b"new-s2-weights")
        tw.promote_staged_run(
            "20260602_050000",
            new_run_d,
            None,
            split_info={"train_groups": ["g1"], "val_groups": ["g2"], "benchmark_groups": ["g3"]},
            summary_obj={"run_id": "20260602_050000", "is_active_production": True},
            ckpt_root=ckpt_leg,
        )
        backup_dir = ckpt_leg / "legacy_pre_promotion_backup"
        cur_leg_doc = json.loads((ckpt_leg / "current.json").read_text(encoding="utf-8"))
        check(
            "promote_staged_run snapshots pre-current.json legacy checkpoints before overwriting",
            (backup_dir / "stage1_lgbm" / "y_refl_30.txt").read_text(encoding="utf-8") == "legacy-s1-booster"
            and (backup_dir / "stage2_unet" / "best.pt").read_bytes() == b"legacy-s2-weights"
            and cur_leg_doc.get("legacy_backup_dir") == "legacy_pre_promotion_backup",
            str(cur_leg_doc),
        )

        ckpt_leg_fail = tdir / "ckpts_legacy_backup_fail"
        (ckpt_leg_fail / "stage1_lgbm").mkdir(parents=True)
        (ckpt_leg_fail / "stage2_unet").mkdir(parents=True)
        (ckpt_leg_fail / "stage1_lgbm" / "y_refl_30.txt").write_text("legacy-s1-booster", encoding="utf-8")
        (ckpt_leg_fail / "stage2_unet" / "best.pt").write_bytes(b"legacy-s2-weights")
        fail_run_d = ckpt_leg_fail / "runs" / "20260602_060000"
        (fail_run_d / "stage1_lgbm").mkdir(parents=True)
        (fail_run_d / "stage2_unet").mkdir(parents=True)
        (fail_run_d / "stage1_lgbm" / "y_refl_30.txt").write_text("new-s1-booster", encoding="utf-8")
        (fail_run_d / "stage2_unet" / "best.pt").write_bytes(b"new-s2-weights")
        orig_be_copy = tw._best_effort_atomic_copy
        try:
            def _fail_backup_copy(src: Path, dst: Path) -> str | None:
                if "legacy_pre_promotion_backup" in str(dst):
                    return "simulated_backup_copy_error"
                return orig_be_copy(src, dst)

            tw._best_effort_atomic_copy = _fail_backup_copy
            tw.promote_staged_run(
                "20260602_060000",
                fail_run_d,
                None,
                split_info={"train_groups": ["g1"], "val_groups": ["g2"], "benchmark_groups": ["g3"]},
                summary_obj={"run_id": "20260602_060000", "is_active_production": True},
                ckpt_root=ckpt_leg_fail,
            )
        finally:
            tw._best_effort_atomic_copy = orig_be_copy
        cur_fail_doc = json.loads((ckpt_leg_fail / "current.json").read_text(encoding="utf-8"))
        check(
            "promote_staged_run omits legacy_backup_dir when backup file copy fails",
            cur_fail_doc.get("run_id") == "20260602_060000" and "legacy_backup_dir" not in cur_fail_doc,
            str(cur_fail_doc),
        )

        # 14. Paired skill aggregation (_agg and _agg_prob) excludes unpaired no-radar rows from skill ratio
        paired_rows = [
            {"e": 2.0, "p": 4.0, "stage1_prob": {"prob_refl20_30": {"prob": 0.8, "actual_exceeded": True, "brier": 0.04, "persist_brier": 0.16}}},
            {"e": 4.0, "p": 8.0, "stage1_prob": {"prob_refl20_30": {"prob": 0.6, "actual_exceeded": True, "brier": 0.16, "persist_brier": 0.36}}},
            {"e": 20.0, "p": None, "stage1_prob": {"prob_refl20_30": {"prob": 0.1, "actual_exceeded": True, "brier": 0.81, "persist_brier": None}}},
        ]
        agg_res = inf._agg(paired_rows, lambda r: r["e"], lambda r: r["p"])
        check(
            "infer_live _agg computes skill strictly on paired finite subset (n_paired)",
            agg_res["n_paired"] == 2
            and agg_res["model_n"] == 3
            and agg_res["persistence_n"] == 2
            and abs(agg_res["mae"] - 3.0) < 1e-6
            and abs(agg_res["persistence_mae"] - 6.0) < 1e-6
            and abs(agg_res["mae_skill_vs_persistence"] - 0.5) < 1e-6
            and abs(agg_res["unpaired_model_mae"] - (26.0 / 3.0)) < 1e-6,
            str(agg_res),
        )
        prob_res = inf._agg_prob(paired_rows, "prob_refl20_30")
        check(
            "infer_live _agg_prob pairs Brier skill against persistence on identical sample subset",
            prob_res["n_paired"] == 2
            and prob_res["model_n"] == 3
            and abs(prob_res["brier"] - 0.10) < 1e-6
            and abs(prob_res["persistence_brier"] - 0.26) < 1e-6
            and abs(prob_res["brier_skill_vs_persistence"] - (1.0 - 0.10 / 0.26)) < 1e-6
            and "unpaired_model_brier" in prob_res,
            str(prob_res),
        )

        # 15. notify.py heartbeat + HTTP + pure-stdlib MQTT v3.1.1 + PowerShell wrapper static invariants
        import notify as wm_notify

        notify_http_reqs: list[dict] = []

        class _NotifyHttpHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                notify_http_reqs.append({
                    "component": self.headers.get("X-WeatherML-Component"),
                    "title": self.headers.get("Title"),
                    "body": self.rfile.read(ln).decode("utf-8", "replace"),
                })
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args):
                return

        nsrv = HTTPServer(("127.0.0.1", 0), _NotifyHttpHandler)
        nthr = threading.Thread(target=nsrv.handle_request, daemon=True)
        nthr.start()

        mqtt_packets: list[bytes] = []
        msock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        msock.bind(("127.0.0.1", 0))
        msock.listen(2)
        mport = msock.getsockname()[1]

        def _fake_mqtt_broker():
            try:
                msock.settimeout(3.0)
                conn, _ = msock.accept()
                with conn:
                    conn.settimeout(2.0)
                    first = conn.recv(256)
                    mqtt_packets.append(first)
                    conn.sendall(b"\x20\x02\x00\x00")  # CONNACK accepted
                    rest = conn.recv(1024)
                    mqtt_packets.append(rest)
            except Exception:
                pass

        mthr = threading.Thread(target=_fake_mqtt_broker, daemon=True)
        mthr.start()

        old_root_env = os.environ.get("WEATHER_ML_ROOT")
        old_nurl_env = os.environ.get("WEATHER_ML_NOTIFY_URL")
        try:
            os.environ["WEATHER_ML_ROOT"] = str(tdir / "notify_root")
            os.environ["WEATHER_ML_NOTIFY_URL"] = f"http://127.0.0.1:{nsrv.server_port}/alerts"
            hb_file = wm_notify.record_heartbeat("training", status="ok", exit_code=0, details={"run_id": "synth"})
            sent_n = wm_notify.send_alert("Training test alert", "Stage 2 sanity check", component="training", severity="error")
            mqtt_ok = wm_notify._publish_mqtt_stdlib("127.0.0.1", mport, "weather-ml/alerts/training", b'{"ok":true}', retain=False)
            nthr.join(timeout=3.0)
            mthr.join(timeout=3.0)
        finally:
            nsrv.server_close()
            msock.close()
            if old_root_env is None:
                os.environ.pop("WEATHER_ML_ROOT", None)
            else:
                os.environ["WEATHER_ML_ROOT"] = old_root_env
            if old_nurl_env is None:
                os.environ.pop("WEATHER_ML_NOTIFY_URL", None)
            else:
                os.environ["WEATHER_ML_NOTIFY_URL"] = old_nurl_env

        check(
            "notify record_heartbeat writes atomic heartbeat json",
            hb_file is not None and hb_file.is_file() and json.loads(hb_file.read_text(encoding="utf-8")).get("status") == "ok",
        )
        check(
            "notify send_alert delivers HTTP notification",
            sent_n.get("http") is True and len(notify_http_reqs) == 1 and notify_http_reqs[0]["component"] == "training",
            str(notify_http_reqs),
        )
        check(
            "notify stdlib MQTT v3.1.1 publisher completes CONNECT/CONNACK/PUBLISH handshake",
            mqtt_ok is True and len(mqtt_packets) >= 2 and b"weather-ml/alerts/training" in mqtt_packets[1],
        )

        # 16. Long-running live PID (>4 h) lock check + inference alert deduplication & 6 h cooldown
        old_lock_path = inf.LOCK
        try:
            test_lock = tdir / "long_running_train.lock"
            inf.LOCK = test_lock
            test_lock.write_text(f"{os.getpid()}\n", encoding="ascii")
            five_h_ago = time.time() - 5 * 3600
            os.utime(test_lock, (five_h_ago, five_h_ago))
            try:
                import psutil as _ps_chk  # noqa: F401
                has_psutil = True
            except ImportError:
                has_psutil = False
            if has_psutil:
                lr_active, lr_msg = inf.training_running()
                check(
                    "infer_live training_running keeps >4h lock active while verified owner PID is alive",
                    lr_active is True and str(os.getpid()) in lr_msg,
                    lr_msg,
                )
            else:
                skip("infer_live training_running >4h live PID check", "psutil not installed")
            test_lock.write_text("2147483640\n", encoding="ascii")
            os.utime(test_lock, (five_h_ago, five_h_ago))
            dead_active, dead_msg = inf.training_running()
            check(
                "infer_live training_running clears >4h lock when owner PID is dead",
                dead_active is False,
                dead_msg,
            )
        finally:
            inf.LOCK = old_lock_path

        dedup_alerts: list[dict] = []
        orig_send_alert = wm_notify.send_alert
        orig_inf_anoms = list(inf._RUN_ANOMALIES)
        old_dedup_root = os.environ.get("WEATHER_ML_ROOT")
        try:
            os.environ["WEATHER_ML_ROOT"] = str(tdir / "dedup_hb_root")
            inf._RUN_ANOMALIES.clear()

            def _capture_alert(*args, **kwargs):
                dedup_alerts.append({"args": args, "kwargs": kwargs})
                return {"http": True, "mqtt": False}

            wm_notify.send_alert = _capture_alert
            base_t = dt.datetime(2026, 6, 3, 12, 0, tzinfo=dt.timezone.utc)
            s1 = inf._record_inference_heartbeat_and_maybe_alert(
                "failed", ["share_unreachable"], {"forecasts_written": 0}, now=base_t,
            )
            s2 = inf._record_inference_heartbeat_and_maybe_alert(
                "failed", ["share_unreachable"], {"forecasts_written": 0}, now=base_t + dt.timedelta(hours=1),
            )
            s3 = inf._record_inference_heartbeat_and_maybe_alert(
                "failed", ["share_unreachable"], {"forecasts_written": 0}, now=base_t + dt.timedelta(hours=7),
            )
            s4 = inf._record_inference_heartbeat_and_maybe_alert(
                "ok", [], {"forecasts_written": 1}, now=base_t + dt.timedelta(hours=8),
            )
            s5 = inf._record_inference_heartbeat_and_maybe_alert(
                "failed", ["share_unreachable"], {"forecasts_written": 0}, now=base_t + dt.timedelta(hours=9),
            )
            check(
                "infer_live deduplicates persistent failure alerts within 6h cooldown and resets on recovery",
                (s1, s2, s3, s4, s5) == (True, False, True, False, True) and len(dedup_alerts) == 3,
                f"flags={(s1, s2, s3, s4, s5)} count={len(dedup_alerts)}",
            )
        finally:
            wm_notify.send_alert = orig_send_alert
            inf._RUN_ANOMALIES.clear()
            inf._RUN_ANOMALIES.extend(orig_inf_anoms)
            if old_dedup_root is None:
                os.environ.pop("WEATHER_ML_ROOT", None)
            else:
                os.environ["WEATHER_ML_ROOT"] = old_dedup_root

        # Static checks on PowerShell wrappers (prevent regression of masked exit codes & orphaned lock handling)
        daily_ps1 = (TRAINER_SRC / "run_daily_training.ps1").read_text(encoding="utf-8")
        try_body = daily_ps1.split("\ntry {", 1)[1].split("\ncatch {", 1)[0]
        early_returns = re.findall(r"(?m)^\s*return\b|;\s*return\b", try_body)
        check(
            "run_daily_training.ps1 has no early return inside try block (prevents masked exit codes)",
            len(early_returns) == 0 and daily_ps1.rstrip().endswith("exit $exitCode"),
            str(early_returns),
        )
        check(
            "run_daily_training.ps1 persists lmstudio_restore.json before lms unload --all",
            daily_ps1.index("lmstudio_restore.json") < daily_ps1.index("unload --all"),
        )
        load_env_ps1_text = (TRAINER_SRC / "load_env.ps1").read_text(encoding="utf-8")
        night_ps1 = (TRAINER_SRC / "run_lmstudio_night.ps1").read_text(encoding="utf-8")
        env_example = (REPO / "trainer" / ".env.example").read_text(encoding="utf-8")
        check(
            "load_env.ps1 shares overnight-window helpers and schedule-aware orphan repair",
            "function Test-WeatherMlLmStudioOvernightWindow" in load_env_ps1_text
            and "WEATHER_ML_LMSTUDIO_NIGHT_START" in load_env_ps1_text
            and "WEATHER_ML_LMSTUDIO_NIGHT_END" in load_env_ps1_text
            and "Test-WeatherMlLmStudioShouldKeepLoaded" in load_env_ps1_text
            and "clearing lock/manifest without reloading models" in load_env_ps1_text,
        )
        check(
            "run_lmstudio_night.ps1 loads the configured model with no TTL and skips outside the overnight window",
            (TRAINER_SRC / "run_lmstudio_night.ps1").is_file()
            and "Test-WeatherMlLmStudioScheduleEnabled" in night_ps1
            and "Test-WeatherMlLmStudioOvernightWindow" in night_ps1
            and "server start" in night_ps1
            and "--port" not in night_ps1
            and "--bind" not in night_ps1
            and "load $Model --yes" in night_ps1
            and "--ttl" not in night_ps1
            and "training lock held" in night_ps1,
            night_ps1[:500],
        )
        check(
            "trainer/.env.example documents WEATHER_ML_LMSTUDIO_SCHEDULE and overnight window bounds",
            "WEATHER_ML_LMSTUDIO_SCHEDULE=1" in env_example
            and "WEATHER_ML_LMSTUDIO_NIGHT_START=22:00" in env_example
            and "WEATHER_ML_LMSTUDIO_NIGHT_END=05:00" in env_example,
        )
        check(
            "run_daily_training.ps1 unloads immediately after the lock when the schedule flag is on and restores only overnight",
            "Test-WeatherMlLmStudioScheduleEnabled" in daily_ps1
            and daily_ps1.index("[System.IO.FileMode]::CreateNew")
            < daily_ps1.index("unloading models immediately after taking the training lock")
            < daily_ps1.index("--check-retrain-needed")
            and "Test-WeatherMlLmStudioShouldKeepLoaded" in daily_ps1
            and "leaving models unloaded until the night task" in daily_ps1,
        )
        check(
            "run_daily_training.ps1 restores LM Studio via Repair-WeatherMlOrphanedLock before atomically creating lock",
            daily_ps1.index("Repair-WeatherMlOrphanedLock") < daily_ps1.index("[System.IO.FileMode]::CreateNew"),
        )
        hourly_ps1 = (TRAINER_SRC / "run_hourly_inference.ps1").read_text(encoding="utf-8")
        check(
            "run_hourly_inference.ps1 verifies lock PID, recovers orphaned locks, and avoids duplicate alerts",
            "Get-WeatherMlLockState" in hourly_ps1
            and "Repair-WeatherMlOrphanedLock" in hourly_ps1
            and "pythonHandledHeartbeat" in hourly_ps1,
        )
        reg_ps1 = (REPO / "trainer" / "tasks" / "register_tasks.ps1").read_text(encoding="utf-8")
        check(
            "watchdog_training_lock.ps1 exists and is registered in register_tasks.ps1",
            (TRAINER_SRC / "watchdog_training_lock.ps1").is_file() and "WeatherML-LockWatchdog" in reg_ps1,
        )
        hidden_launcher = REPO / "trainer" / "tasks" / "run_hidden.py"
        hidden_src = hidden_launcher.read_text(encoding="utf-8") if hidden_launcher.is_file() else ""
        check(
            "register_tasks.ps1 starts DailyTrain, HourlyInfer, LockWatchdog, and LMStudioNight through pythonw.exe and run_hidden.py",
            hidden_launcher.is_file()
            and "pythonw.exe" in reg_ps1
            and "run_hidden.py" in reg_ps1
            and "-Execute 'powershell.exe'" not in reg_ps1
            and '-Execute "powershell.exe"' not in reg_ps1
            and "run_daily_training.ps1" in reg_ps1
            and "run_hourly_inference.ps1" in reg_ps1
            and "watchdog_training_lock.ps1" in reg_ps1
            and "run_lmstudio_night.ps1" in reg_ps1
            and "WeatherML-LMStudioNight" in reg_ps1
            and "-At '22:00'" in reg_ps1
            and "-WorkingDirectory $RepoTrainer" in reg_ps1,
            reg_ps1,
        )
        check(
            "run_hidden.py hides the PowerShell console, returns the script exit code, and kills the process tree on stop",
            "CREATE_NO_WINDOW" in hidden_src
            and "JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE" in hidden_src
            and "CREATE_SUSPENDED" in hidden_src
            and "ExitProcess" in hidden_src
            and "pythonw.exe" in hidden_src,
            hidden_src[:400],
        )
        if os.name == "nt":
            with tempfile.TemporaryDirectory() as hidden_td:
                hidden_dir = Path(hidden_td)
                exit7 = hidden_dir / "exit7.ps1"
                exit7.write_text("exit 7\r\n", encoding="utf-8")
                ran = subprocess.run(
                    [sys.executable, str(hidden_launcher), str(exit7)],
                    capture_output=True,
                    text=True,
                )
                check(
                    "run_hidden.py propagates the PowerShell script exit code",
                    ran.returncode == 7,
                    f"rc={ran.returncode} stderr={ran.stderr!r}",
                )
                missing = subprocess.run(
                    [sys.executable, str(hidden_launcher), str(hidden_dir / "missing.ps1")],
                    capture_output=True,
                    text=True,
                )
                check(
                    "run_hidden.py returns 2 when the PowerShell script is missing",
                    missing.returncode == 2,
                    f"rc={missing.returncode}",
                )
        else:
            skip("run_hidden.py live Windows launcher", "Windows only")

        # 17. Live Windows PowerShell execution tests for lock liveness, watchdog recovery & daily startup repair
        ps_exe = (
            shutil.which("powershell.exe") or shutil.which("powershell") or shutil.which("pwsh")
            if os.name == "nt"
            else None
        )
        if ps_exe is None:
            skip("live Windows PowerShell lock/watchdog execution", "Windows PowerShell host only")
        else:
            ps_root = tdir / "ps_exec_root"
            (ps_root / "cache").mkdir(parents=True, exist_ok=True)
            (ps_root / "logs").mkdir(parents=True, exist_ok=True)
            empty_env = ps_root / "empty.env"
            empty_env.write_text("# isolated empty env for PowerShell tests\n", encoding="utf-8")
            fake_lms_log = ps_root / "fake_lms_calls.log"
            fake_lms_cmd = ps_root / "fake_lms.cmd"
            fake_lms_state = ps_root / "fake_lms_state.json"
            fake_lms_state.write_text("[]\n", encoding="utf-8")
            fake_lms_cmd.write_text(
                "@echo off\r\n"
                "echo %*>> \"%WEATHER_ML_FAKE_LMS_LOG%\"\r\n"
                "if \"%~1\"==\"ps\" (\r\n"
                "  if exist \"%WEATHER_ML_FAKE_LMS_STATE%\" (\r\n"
                "    type \"%WEATHER_ML_FAKE_LMS_STATE%\"\r\n"
                "  ) else (\r\n"
                "    echo []\r\n"
                "  )\r\n"
                "  exit /b 0\r\n"
                ")\r\n"
                "if \"%~1\"==\"unload\" (\r\n"
                "  echo []> \"%WEATHER_ML_FAKE_LMS_STATE%\"\r\n"
                "  exit /b 0\r\n"
                ")\r\n"
                "if \"%~1\"==\"load\" (\r\n"
                "  > \"%WEATHER_ML_FAKE_LMS_STATE%\" echo [{\"modelKey\":\"%~2\",\"identifier\":\"%~2\"}]\r\n"
                "  exit /b 0\r\n"
                ")\r\n"
                "if \"%~1\"==\"server\" if \"%~2\"==\"status\" (\r\n"
                "  echo { \"running\": true, \"port\": 1234 }\r\n"
                "  exit /b 0\r\n"
                ")\r\n"
                "if \"%~1\"==\"daemon\" if \"%~2\"==\"status\" (\r\n"
                "  echo daemon is running\r\n"
                "  exit /b 0\r\n"
                ")\r\n"
                "exit /b 0\r\n",
                encoding="ascii",
            )
            ps_env = os.environ.copy()
            ps_env["WEATHER_ML_ENV_FILE"] = str(empty_env)
            ps_env["WEATHER_ML_ROOT"] = str(ps_root)
            ps_env["WEATHER_ML_PYTHON"] = sys.executable
            ps_env["WEATHER_ML_LMS_BIN"] = str(fake_lms_cmd)
            ps_env["WEATHER_ML_FAKE_LMS_LOG"] = str(fake_lms_log)
            ps_env["WEATHER_ML_FAKE_LMS_STATE"] = str(fake_lms_state)
            ps_env.pop("WEATHER_ML_DATA_ROOT", None)
            ps_env.pop("WEATHER_ML_DATA_ROOT_FALLBACK", None)
            ps_env.pop("WEATHER_ML_NOTIFY_URL", None)
            ps_env.pop("WEATHER_ML_MQTT_HOST", None)
            ps_env.pop("MQTT_HOST", None)
            ps_env.pop("WEATHER_ML_LMSTUDIO_SCHEDULE", None)
            ps_env.pop("WEATHER_ML_LMSTUDIO_NIGHT_START", None)
            ps_env.pop("WEATHER_ML_LMSTUDIO_NIGHT_END", None)
            ps_env.pop("WEATHER_ML_LMSTUDIO_FALLBACK_MODEL", None)

            # 17a. Get-WeatherMlLockState keeps >4h live python PID active and flags dead PID orphaned
            ps_lock = ps_root / "cache" / "train.lock"
            ps_lock.write_text(f"{os.getpid()}\n", encoding="ascii")
            five_h_ago = time.time() - 5 * 3600
            os.utime(ps_lock, (five_h_ago, five_h_ago))
            load_env_ps1 = str(TRAINER_SRC / "load_env.ps1")
            probe_cmd = [
                ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                f". '{load_env_ps1}'; Get-WeatherMlLockState -LockFile '{ps_lock}' -MaxHours 4.0 | ConvertTo-Json -Compress",
            ]
            pr_live = subprocess.run(probe_cmd, env=ps_env, capture_output=True, text=True, timeout=30)
            live_state = json.loads(pr_live.stdout.strip().splitlines()[-1]) if pr_live.returncode == 0 and pr_live.stdout.strip() else {}
            check(
                "PowerShell Get-WeatherMlLockState keeps >4h lock Active when owner python PID is alive",
                pr_live.returncode == 0
                and live_state.get("Active") is True
                and live_state.get("Orphaned") is False
                and live_state.get("Reason") == "active_long_running",
                f"rc={pr_live.returncode} out={pr_live.stdout!r} err={pr_live.stderr!r}",
            )

            ps_lock.write_text(f"{os.getpid()}\nstarted_unix={int(time.time() - 86400)}\n", encoding="ascii")
            pr_reused = subprocess.run(probe_cmd, env=ps_env, capture_output=True, text=True, timeout=30)
            reused_state = json.loads(pr_reused.stdout.strip().splitlines()[-1]) if pr_reused.returncode == 0 and pr_reused.stdout.strip() else {}
            check(
                "PowerShell Get-WeatherMlLockState detects same-name PID reuse when process postdates started_unix",
                pr_reused.returncode == 0
                and reused_state.get("Active") is False
                and reused_state.get("Orphaned") is True
                and str(reused_state.get("Reason") or "").startswith("pid_reused_newer_process:"),
                f"rc={pr_reused.returncode} out={pr_reused.stdout!r} err={pr_reused.stderr!r}",
            )

            # 17b. watchdog_training_lock.ps1 reloads LM Studio from lmstudio_restore.json and deletes orphaned lock
            ps_lock.write_text("2147483640\n", encoding="ascii")
            ps_restore = ps_root / "cache" / "lmstudio_restore.json"
            ps_restore.write_text(
                json.dumps({"models": [{"key": "synth/watchdog-llm", "identifier": None, "contextLength": 8192}]}),
                encoding="utf-8",
            )
            wd_res = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "watchdog_training_lock.ps1")],
                env=ps_env, capture_output=True, text=True, timeout=45,
            )
            lms_calls_wd = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            wd_hb_path = ps_root / "logs" / "heartbeat_lock_watchdog.json"
            wd_hb = json.loads(wd_hb_path.read_text(encoding="utf-8")) if wd_hb_path.is_file() else {}
            check(
                "PowerShell watchdog_training_lock.ps1 restores LM Studio model and clears orphaned lock",
                wd_res.returncode == 0
                and not ps_lock.exists()
                and not ps_restore.exists()
                and "load synth/watchdog-llm --yes --context-length 8192" in lms_calls_wd
                and wd_hb.get("status") == "recovered",
                f"rc={wd_res.returncode} lms={lms_calls_wd!r} hb={wd_hb}",
            )

            # 17c. run_daily_training.ps1 restores LM Studio from orphaned lock before deleting it & preserves exit code 3
            fake_lms_log.unlink(missing_ok=True)
            ps_lock.write_text("2147483640\n", encoding="ascii")
            ps_restore.write_text(
                json.dumps({"models": [{"key": "synth/daily-orphan-llm", "identifier": None, "contextLength": 4096}]}),
                encoding="utf-8",
            )
            daily_res = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "run_daily_training.ps1")],
                env=ps_env, capture_output=True, text=True, timeout=45,
            )
            lms_calls_daily = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell run_daily_training.ps1 restores LM Studio from orphaned lock and returns unmasked exit code 3",
                daily_res.returncode == 3
                and not ps_lock.exists()
                and not ps_restore.exists()
                and "load synth/daily-orphan-llm --yes --context-length 4096" in lms_calls_daily,
                f"rc={daily_res.returncode} lms={lms_calls_daily!r} err={daily_res.stderr!r}",
            )

            # 17d. Live PowerShell Get-WeatherMlLogDir and watchdog_training_lock.ps1 honor WEATHER_ML_LOGS override (PR #7 nitpick #5)
            custom_ps_logs = ps_root / "custom_ps_logs_override"
            ps_env_logs = dict(ps_env)
            ps_env_logs["WEATHER_ML_LOGS"] = str(custom_ps_logs)
            pr_logdir = subprocess.run(
                [
                    ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                    f". '{load_env_ps1}'; Get-WeatherMlLogDir",
                ],
                env=ps_env_logs, capture_output=True, text=True, timeout=30,
            )
            resolved_ps_logdir = pr_logdir.stdout.strip().splitlines()[-1].strip() if pr_logdir.returncode == 0 and pr_logdir.stdout.strip() else ""
            ps_lock.write_text("2147483640\n", encoding="ascii")
            wd_logs_res = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "watchdog_training_lock.ps1")],
                env=ps_env_logs, capture_output=True, text=True, timeout=45,
            )
            check(
                "PowerShell Get-WeatherMlLogDir and watchdog_training_lock.ps1 write heartbeats under custom WEATHER_ML_LOGS",
                pr_logdir.returncode == 0
                and Path(resolved_ps_logdir).resolve() == custom_ps_logs.resolve()
                and wd_logs_res.returncode == 0
                and (custom_ps_logs / "heartbeat_lock_watchdog.json").is_file(),
                f"resolved={resolved_ps_logdir!r} rc={wd_logs_res.returncode} err={wd_logs_res.stderr!r}",
            )

            def _hhmm(moment: dt.datetime) -> str:
                return moment.strftime("%H:%M")

            now_local = dt.datetime.now()
            day_start = _hhmm(now_local + dt.timedelta(hours=2))
            day_end = _hhmm(now_local + dt.timedelta(hours=3))
            night_start = _hhmm(now_local - dt.timedelta(hours=1))
            night_end = _hhmm(now_local + dt.timedelta(hours=1))

            overnight_probe = [
                ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                (
                    f". '{load_env_ps1}'; "
                    "$r = @(); "
                    "$r += [string](Test-WeatherMlLmStudioOvernightWindow -Now ([datetime]'2026-06-10 21:59:00')); "
                    "$r += [string](Test-WeatherMlLmStudioOvernightWindow -Now ([datetime]'2026-06-10 22:00:00')); "
                    "$r += [string](Test-WeatherMlLmStudioOvernightWindow -Now ([datetime]'2026-06-11 04:59:00')); "
                    "$r += [string](Test-WeatherMlLmStudioOvernightWindow -Now ([datetime]'2026-06-11 05:00:00')); "
                    "$r -join ','"
                ),
            ]
            pr_window = subprocess.run(overnight_probe, env=ps_env, capture_output=True, text=True, timeout=30)
            window_line = pr_window.stdout.strip().splitlines()[-1].strip() if pr_window.returncode == 0 and pr_window.stdout.strip() else ""
            check(
                "PowerShell overnight window defaults treat 22:00 inclusive and 05:00 exclusive",
                pr_window.returncode == 0 and window_line == "False,True,True,False",
                f"rc={pr_window.returncode} out={pr_window.stdout!r} err={pr_window.stderr!r}",
            )

            # 17e. schedule flag off: watchdog still reloads (already covered by 17b). Night script is a no-op.
            fake_lms_log.unlink(missing_ok=True)
            night_off = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "run_lmstudio_night.ps1")],
                env=ps_env, capture_output=True, text=True, timeout=45,
            )
            lms_calls_night_off = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell run_lmstudio_night.ps1 is a no-op when WEATHER_ML_LMSTUDIO_SCHEDULE is unset",
                night_off.returncode == 0 and "load " not in lms_calls_night_off,
                f"rc={night_off.returncode} lms={lms_calls_night_off!r} err={night_off.stderr!r}",
            )

            # 17f. schedule flag on + daytime: watchdog clears orphaned lock without reloading
            fake_lms_log.unlink(missing_ok=True)
            ps_env_day = dict(ps_env)
            ps_env_day["WEATHER_ML_LMSTUDIO_SCHEDULE"] = "1"
            ps_env_day["WEATHER_ML_LMSTUDIO_NIGHT_START"] = day_start
            ps_env_day["WEATHER_ML_LMSTUDIO_NIGHT_END"] = day_end
            ps_lock.write_text("2147483640\n", encoding="ascii")
            ps_restore.write_text(
                json.dumps({"models": [{"key": "synth/daytime-orphan-llm", "identifier": None, "contextLength": 2048}]}),
                encoding="utf-8",
            )
            wd_day = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "watchdog_training_lock.ps1")],
                env=ps_env_day, capture_output=True, text=True, timeout=45,
            )
            lms_calls_wd_day = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell watchdog clears orphaned lock without reloading LM Studio during the daytime schedule",
                wd_day.returncode == 0
                and not ps_lock.exists()
                and not ps_restore.exists()
                and "load synth/daytime-orphan-llm" not in lms_calls_wd_day,
                f"rc={wd_day.returncode} lms={lms_calls_wd_day!r} err={wd_day.stderr!r}",
            )

            # 17g. schedule flag on + overnight: watchdog still restores
            fake_lms_log.unlink(missing_ok=True)
            ps_env_night = dict(ps_env)
            ps_env_night["WEATHER_ML_LMSTUDIO_SCHEDULE"] = "1"
            ps_env_night["WEATHER_ML_LMSTUDIO_NIGHT_START"] = night_start
            ps_env_night["WEATHER_ML_LMSTUDIO_NIGHT_END"] = night_end
            ps_lock.write_text("2147483640\n", encoding="ascii")
            ps_restore.write_text(
                json.dumps({"models": [{"key": "synth/night-orphan-llm", "identifier": None, "contextLength": 2048}]}),
                encoding="utf-8",
            )
            wd_night = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "watchdog_training_lock.ps1")],
                env=ps_env_night, capture_output=True, text=True, timeout=45,
            )
            lms_calls_wd_night = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell watchdog restores LM Studio from orphaned lock inside the overnight schedule window",
                wd_night.returncode == 0
                and not ps_lock.exists()
                and not ps_restore.exists()
                and "load synth/night-orphan-llm --yes --context-length 2048" in lms_calls_wd_night,
                f"rc={wd_night.returncode} lms={lms_calls_wd_night!r} err={wd_night.stderr!r}",
            )

            # 17h. daily training with schedule on unloads after the lock and does not reload during the day
            fake_lms_log.unlink(missing_ok=True)
            fake_lms_state.write_text(
                json.dumps([{"modelKey": "synth/day-loaded-llm", "identifier": "synth/day-loaded-llm", "contextLength": 4096}]),
                encoding="utf-8",
            )
            daily_sched = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "run_daily_training.ps1")],
                env=ps_env_day, capture_output=True, text=True, timeout=60,
            )
            lms_calls_daily_sched = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell run_daily_training.ps1 unloads after the lock and skips daytime reload when the schedule flag is on",
                daily_sched.returncode == 3
                and not ps_lock.exists()
                and not ps_restore.exists()
                and "unload --all" in lms_calls_daily_sched
                and "load synth/day-loaded-llm" not in lms_calls_daily_sched,
                f"rc={daily_sched.returncode} lms={lms_calls_daily_sched!r} err={daily_sched.stderr!r}",
            )

            fake_lms_log.unlink(missing_ok=True)
            fake_lms_state.write_text(
                json.dumps([{"modelKey": "synth/night-loaded-llm", "identifier": "synth/night-loaded-llm", "contextLength": 4096}]),
                encoding="utf-8",
            )
            daily_night = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "run_daily_training.ps1")],
                env=ps_env_night, capture_output=True, text=True, timeout=60,
            )
            lms_calls_daily_night = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell run_daily_training.ps1 restores LM Studio in finally when a scheduled run ends overnight",
                daily_night.returncode == 3
                and "unload --all" in lms_calls_daily_night
                and "load synth/night-loaded-llm --yes" in lms_calls_daily_night,
                f"rc={daily_night.returncode} lms={lms_calls_daily_night!r} err={daily_night.stderr!r}",
            )

            # 17i. night loader: skip daytime, skip held lock, load overnight with no TTL, idempotent if already loaded
            fake_lms_log.unlink(missing_ok=True)
            night_day = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "run_lmstudio_night.ps1")],
                env=ps_env_day, capture_output=True, text=True, timeout=45,
            )
            lms_calls_night_day = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell run_lmstudio_night.ps1 skips when started outside the overnight window",
                night_day.returncode == 0 and "load " not in lms_calls_night_day,
                f"rc={night_day.returncode} lms={lms_calls_night_day!r} err={night_day.stderr!r}",
            )

            fake_lms_log.unlink(missing_ok=True)
            ps_lock.write_text(f"{os.getpid()}\n", encoding="ascii")
            night_locked = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "run_lmstudio_night.ps1")],
                env=ps_env_night, capture_output=True, text=True, timeout=45,
            )
            lms_calls_night_locked = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell run_lmstudio_night.ps1 skips when the training lock is held",
                night_locked.returncode == 0
                and ps_lock.exists()
                and "load " not in lms_calls_night_locked,
                f"rc={night_locked.returncode} lms={lms_calls_night_locked!r} err={night_locked.stderr!r}",
            )
            ps_lock.unlink(missing_ok=True)

            fake_lms_log.unlink(missing_ok=True)
            ps_env_night_model = dict(ps_env_night)
            ps_env_night_model["WEATHER_ML_LMSTUDIO_FALLBACK_MODEL"] = "synth/night-llm"
            night_load = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "run_lmstudio_night.ps1")],
                env=ps_env_night_model, capture_output=True, text=True, timeout=45,
            )
            lms_calls_night_load = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell run_lmstudio_night.ps1 starts the existing server if needed and loads the model with no TTL",
                night_load.returncode == 0
                and "load synth/night-llm --yes" in lms_calls_night_load
                and "--ttl" not in lms_calls_night_load
                and "--port" not in lms_calls_night_load
                and "--bind" not in lms_calls_night_load,
                f"rc={night_load.returncode} lms={lms_calls_night_load!r} err={night_load.stderr!r} out={night_load.stdout!r}",
            )

            fake_lms_log.unlink(missing_ok=True)
            fake_lms_state.write_text(
                json.dumps([{"modelKey": "synth/night-llm", "identifier": "synth/night-llm"}]),
                encoding="utf-8",
            )
            ps_env_night_loaded = dict(ps_env_night_model)
            night_idem = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TRAINER_SRC / "run_lmstudio_night.ps1")],
                env=ps_env_night_loaded, capture_output=True, text=True, timeout=45,
            )
            lms_calls_night_idem = fake_lms_log.read_text(encoding="utf-8") if fake_lms_log.is_file() else ""
            check(
                "PowerShell run_lmstudio_night.ps1 is idempotent when the configured model is already loaded",
                night_idem.returncode == 0 and "load synth/night-llm" not in lms_calls_night_idem,
                f"rc={night_idem.returncode} lms={lms_calls_night_idem!r} err={night_idem.stderr!r}",
            )

        # 18. Wave 2a.1 semi-Lagrangian radar advection baseline (motion recovery, lag-10 extrapolation, pixel parity, paired rollup)
        import advection as wm_adv

        gh, gw = tw.OUT_H, tw.OUT_W
        yy_g, xx_g = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")

        def _gauss_cell(cy: float, cx: float, amp: float = 48.0, sigma: float = 9.0) -> np.ndarray:
            d2 = (yy_g - cy) ** 2 + (xx_g - cx) ** 2
            arr = amp * np.exp(-0.5 * d2 / (sigma * sigma))
            return np.where(arr >= 1.0, arr, 0.0).astype(np.float32)

        # Cell moves ENE: vy = -0.20 px/min (northward), vx = +0.40 px/min (eastward)
        cy0, cx0 = gh * 0.55, gw * 0.42
        vy_true, vx_true = -0.20, 0.40
        g_m20 = _gauss_cell(cy0 - vy_true * 20.0, cx0 - vx_true * 20.0)
        g_t0 = _gauss_cell(cy0, cx0)
        g_p30 = _gauss_cell(cy0 + vy_true * 30.0, cx0 + vx_true * 30.0)

        mot = wm_adv.estimate_radar_motion(g_m20, g_t0, 20.0, km_per_px_y=2.0, km_per_px_x=2.0)
        check(
            "advection estimate_radar_motion recovers ENE storm velocity with high correlation quality",
            abs(float(mot["mean_vy_px_per_min"]) - vy_true) < 0.06
            and abs(float(mot["mean_vx_px_per_min"]) - vx_true) < 0.06
            and float(mot["u_east_kmh"]) > 0.0
            and float(mot["v_north_kmh"]) > 0.0
            and float(mot["quality"]) > 0.75,
            str({k: v for k, v in mot.items() if k not in ("vy", "vx")}),
        )
        g_adv30 = wm_adv.advect_grid(g_t0, mot["vy"], mot["vx"], 30.0, clip_min=0.0, clip_max=85.0)
        adv_rmse = float(np.sqrt(np.mean((g_adv30 - g_p30) ** 2)))
        pers_rmse = float(np.sqrt(np.mean((g_t0 - g_p30) ** 2)))
        check(
            "advection advect_grid beats persistence by >3x RMSE on moving convective cell",
            adv_rmse < 2.0 and pers_rmse > 3.0 * adv_rmse,
            f"adv_rmse={adv_rmse:.3f} pers_rmse={pers_rmse:.3f}",
        )

        # Lag-10 causal extrapolation (r0 at t0-10m, r_prev at t0-30m -> extrapolates 30+10=40m into site box)
        rs_b, cs_b = tw.resized_site_box_slices()
        box_cy = 0.5 * ((rs_b.start or 0) + (rs_b.stop or gh))
        left_edge = float(cs_b.start or 0)
        # Place cell well west of site box western edge at t0-10m (0 dBZ in site box), arriving inside site box +40m later
        vx_approach = 0.75  # +30 px over (30 + 10) = 40 min
        g_lag_m30 = _gauss_cell(box_cy, left_edge - 40.0, amp=50.0, sigma=4.5)
        g_lag_m10 = _gauss_cell(box_cy, left_edge - 25.0, amp=50.0, sigma=4.5)
        r_lag_m30 = {
            "refl": g_lag_m30.astype(np.float16),
            "site_refl_valid": np.float32(1.0),
            "site_refl_max": np.float32(float(np.max(g_lag_m30[rs_b, cs_b]))),
        }
        r_lag_m10 = {
            "refl": g_lag_m10.astype(np.float16),
            "site_refl_valid": np.float32(1.0),
            "site_refl_max": np.float32(float(np.max(g_lag_m10[rs_b, cs_b]))),
        }
        adv_lag_fc = wm_adv.forecast_advection_from_radar(
            r_lag_m10,
            r_lag_m30,
            dt_motion_min=20.0,
            lag_min=10,
            horizons=(30, 60),
            site_box_slices=(rs_b, cs_b),
            km_per_px_y=2.0,
            km_per_px_x=2.0,
        )
        check(
            "advection forecast_advection_from_radar extrapolates h+lag_min to catch approaching storm under 10-min radar lag",
            float(r_lag_m10["site_refl_max"]) < 5.0
            and float(adv_lag_fc["site"]["site_refl_max_30"] or 0.0) > 40.0,
            f"persist_lag10={float(r_lag_m10['site_refl_max']):.2f} adv_30={adv_lag_fc['site']['site_refl_max_30']}",
        )

        # Stationary / clear-air identity preserves exact native site_refl_max_t0 without downsampling bias
        r_clear = {
            "refl": np.zeros((gh, gw), dtype=np.float16),
            "site_refl_valid": np.float32(1.0),
            "site_refl_max": np.float32(3.5),
        }
        adv_clear = wm_adv.forecast_advection_from_radar(
            r_clear, r_clear, dt_motion_min=10.0, lag_min=0, horizons=(30,),
            site_box_slices=(rs_b, cs_b), km_per_px_y=2.0, km_per_px_x=2.0,
        )
        check(
            "advection stationary clear-air fallback preserves exact native site_refl_max_t0",
            adv_clear["motion"]["speed_kmh"] == 0.0
            and abs(float(adv_clear["site"]["site_refl_max_30"]) - 3.5) < 1e-5,
            str(adv_clear),
        )

        # Internal NaN range-hole border test (PR #7 nitpick #6): oob_mode='zero' must NOT pin unshifted t0 echoes along NaN borders
        g_hole = np.zeros((gh, gw), dtype=np.float32)
        g_hole[60:80, 70:90] = np.nan
        g_hole[62:78, 90:97] = 48.0  # convective core immediately downwind (east) of the NaN range hole
        out_hole = wm_adv.advect_grid(
            g_hole,
            np.zeros((gh, gw), dtype=np.float32),
            np.full((gh, gw), 0.50, dtype=np.float32),  # +15 px east over 30 min -> departure points for cols 90..96 fall inside NaN hole!
            30.0,
            clip_min=0.0,
            clip_max=85.0,
        )
        check(
            "advection oob_mode='zero' tapers departure points entering internal NaN range holes to 0 dBZ instead of pinning t0 ghost echoes",
            np.array_equal(np.isnan(out_hole), np.isnan(g_hole))
            and float(np.nanmax(out_hole[62:78, 90:97])) == 0.0
            and float(np.nanmax(out_hole[62:78, 104:113])) > 40.0,
            f"border_max={float(np.nanmax(out_hole[62:78, 90:97])):.2f} shifted_max={float(np.nanmax(out_hole[62:78, 104:113])):.2f}",
        )

        # Stage 2 nexrad_gridded NaN range-mask pixel parity between persistence and advection baselines
        if torch is not None:
            ab_nx = tw.stage2_advection_baselines(s_nx, lambda s, lead: r_nx_dict.get((s["radar"].get(lead), s["radar_src"])))
            check(
                "stage2 advection baseline matches persistence pixel counts under nexrad_gridded NaN range mask",
                ab_nx["advection_baseline_refl_p30"]["n_pixels"] == pb_nx["persistence_baseline_refl_p30"]["n_pixels"]
                and ab_nx["advection_baseline_refl_p30"]["wet_only"]["n_pixels"] == pb_nx["persistence_baseline_refl_p30"]["wet_only"]["n_pixels"],
                f"adv={ab_nx['advection_baseline_refl_p30']} pers={pb_nx['persistence_baseline_refl_p30']}",
            )

        # Mixed pre-Wave-2a.1 (no advection) and post-Wave-2a.1 rows pair skill strictly on n_paired_advection
        mixed_adv_rows = [
            {"e": 10.0, "p": 12.0, "a": None},
            {"e": 14.0, "p": 16.0, "a": None},
            {"e": 2.0, "p": 8.0, "a": 4.0},
            {"e": 4.0, "p": 10.0, "a": 6.0},
        ]
        agg_adv = inf._agg(mixed_adv_rows, lambda r: r["e"], lambda r: r["p"], lambda r: r["a"])
        check(
            "infer_live _agg pairs model-vs-advection and advection-vs-persistence strictly on n_paired_advection",
            agg_adv["n_paired"] == 4
            and agg_adv["n_paired_advection"] == 2
            and abs(agg_adv["advection_mae"] - 5.0) < 1e-6
            and abs(agg_adv["mae_skill_vs_advection"] - (1.0 - 3.0 / 5.0)) < 1e-6
            and abs(agg_adv["advection_mae_skill_vs_persistence"] - (1.0 - 5.0 / 9.0)) < 1e-6,
            str(agg_adv),
        )

        # 19. PR #5 & PR #6 review follow-ups
        # 19a. Slot-tagged (t0_utc) persistent error anomalies respect 6 h cooldown while new anomaly kinds alert immediately
        slot_dedup_alerts: list[dict] = []
        orig_sa_19 = wm_notify.send_alert
        orig_anoms_19 = list(inf._RUN_ANOMALIES)
        old_root_19 = os.environ.get("WEATHER_ML_ROOT")
        old_logs_19 = os.environ.get("WEATHER_ML_LOGS")
        try:
            custom_logs_dir = tdir / "custom_logs_override"
            os.environ["WEATHER_ML_ROOT"] = str(tdir / "slot_dedup_root")
            os.environ["WEATHER_ML_LOGS"] = str(custom_logs_dir)
            check(
                "notify _logs_dir honors WEATHER_ML_LOGS override",
                wm_notify._logs_dir() == custom_logs_dir,
                str(wm_notify._logs_dir()),
            )
            wm_notify.send_alert = lambda *a, **kw: (slot_dedup_alerts.append({"a": a, "kw": kw}) or {"http": True})
            bt19 = dt.datetime(2026, 6, 4, 12, 0, tzinfo=dt.timezone.utc)

            inf._RUN_ANOMALIES[:] = [{"kind": "feature_schema_mismatch", "severity": "error", "t0_utc": "2026-06-04T12:00:00Z"}]
            a1 = inf._record_inference_heartbeat_and_maybe_alert("degraded", ["stage1_prediction_missing"], {}, now=bt19)

            # Next hour: new t0_utc, same persistent feature_schema_mismatch -> must suppress within 6 h cooldown
            inf._RUN_ANOMALIES[:] = [{"kind": "feature_schema_mismatch", "severity": "error", "t0_utc": "2026-06-04T13:00:00Z"}]
            a2 = inf._record_inference_heartbeat_and_maybe_alert(
                "degraded", ["stage1_prediction_missing"], {}, now=bt19 + dt.timedelta(hours=1)
            )

            # Hour +2: distinct new error anomaly kind appears -> must alert immediately despite cooldown
            inf._RUN_ANOMALIES[:] = [{"kind": "model_error", "severity": "error", "t0_utc": "2026-06-04T14:00:00Z"}]
            a3 = inf._record_inference_heartbeat_and_maybe_alert(
                "degraded", ["stage1_prediction_missing"], {}, now=bt19 + dt.timedelta(hours=2)
            )

            # Hour +3: same model_error with newer t0_utc -> suppressed
            inf._RUN_ANOMALIES[:] = [{"kind": "model_error", "severity": "error", "t0_utc": "2026-06-04T15:00:00Z"}]
            a4 = inf._record_inference_heartbeat_and_maybe_alert(
                "degraded", ["stage1_prediction_missing"], {}, now=bt19 + dt.timedelta(hours=3)
            )

            # Hour +9 (>6 h since last alert at +2 h): reminder alert fires
            inf._RUN_ANOMALIES[:] = [{"kind": "model_error", "severity": "error", "t0_utc": "2026-06-04T21:00:00Z"}]
            a5 = inf._record_inference_heartbeat_and_maybe_alert(
                "degraded", ["stage1_prediction_missing"], {}, now=bt19 + dt.timedelta(hours=9)
            )
            check(
                "infer_live deduplicates slot-tagged (t0_utc) persistent error anomalies and alerts on new anomaly kinds",
                (a1, a2, a3, a4, a5) == (True, False, True, False, True)
                and len(slot_dedup_alerts) == 3
                and (custom_logs_dir / "heartbeat_inference.json").is_file(),
                f"flags={(a1, a2, a3, a4, a5)} alerts={len(slot_dedup_alerts)}",
            )
        finally:
            wm_notify.send_alert = orig_sa_19
            inf._RUN_ANOMALIES[:] = orig_anoms_19
            if old_root_19 is None:
                os.environ.pop("WEATHER_ML_ROOT", None)
            else:
                os.environ["WEATHER_ML_ROOT"] = old_root_19
            if old_logs_19 is None:
                os.environ.pop("WEATHER_ML_LOGS", None)
            else:
                os.environ["WEATHER_ML_LOGS"] = old_logs_19

        load_ps1_txt = (TRAINER_SRC / "load_env.ps1").read_text(encoding="utf-8")
        watchdog_ps1_txt = (TRAINER_SRC / "watchdog_training_lock.ps1").read_text(encoding="utf-8")
        check(
            "PowerShell wrappers honor WEATHER_ML_LOGS via Get-WeatherMlLogDir",
            "Get-WeatherMlLogDir" in load_ps1_txt
            and "Get-WeatherMlLogDir" in daily_ps1
            and "Get-WeatherMlLogDir" in hourly_ps1
            and "Get-WeatherMlLogDir" in watchdog_ps1_txt,
        )

        # 19b. Partial legacy_pre_promotion_backup without _backup_complete.json is retried and completed cleanly
        ckpt_part = tdir / "ckpts_partial_backup_retry"
        (ckpt_part / "stage1_lgbm").mkdir(parents=True)
        (ckpt_part / "stage2_unet").mkdir(parents=True)
        (ckpt_part / "stage1_lgbm" / "y_refl_30.txt").write_text("full-legacy-s1", encoding="utf-8")
        (ckpt_part / "stage2_unet" / "best.pt").write_bytes(b"full-legacy-s2")
        # Simulate crashed incomplete prior backup folder lacking _backup_complete.json and missing stage2_unet/best.pt
        inc_bdir = ckpt_part / "legacy_pre_promotion_backup"
        (inc_bdir / "stage1_lgbm").mkdir(parents=True)
        (inc_bdir / "stage1_lgbm" / "partial_only.txt").write_text("half-written", encoding="utf-8")
        retry_run_d = ckpt_part / "runs" / "20260604_050000"
        (retry_run_d / "stage1_lgbm").mkdir(parents=True)
        (retry_run_d / "stage2_unet").mkdir(parents=True)
        (retry_run_d / "stage1_lgbm" / "y_refl_30.txt").write_text("new-s1", encoding="utf-8")
        (retry_run_d / "stage2_unet" / "best.pt").write_bytes(b"new-s2")
        tw.promote_staged_run(
            "20260604_050000",
            retry_run_d,
            None,
            split_info={"train_groups": ["g1"], "val_groups": ["g2"], "benchmark_groups": ["g3"]},
            summary_obj={"run_id": "20260604_050000", "is_active_production": True},
            ckpt_root=ckpt_part,
        )
        cur_part_doc = json.loads((ckpt_part / "current.json").read_text(encoding="utf-8"))
        check(
            "promote_staged_run retries incomplete partial legacy_pre_promotion_backup, cleans stale files, and writes _backup_complete.json",
            (inc_bdir / "_backup_complete.json").is_file()
            and not (inc_bdir / "stage1_lgbm" / "partial_only.txt").exists()
            and (inc_bdir / "stage2_unet" / "best.pt").read_bytes() == b"full-legacy-s2"
            and cur_part_doc.get("legacy_backup_dir") == "legacy_pre_promotion_backup",
            str(cur_part_doc),
        )

        # 19c. Same-name PID reuse detection via started_unix timestamp in train.lock
        old_lock_19 = inf.LOCK
        try:
            reuse_lock = tdir / "pid_reuse_train.lock"
            inf.LOCK = reuse_lock
            try:
                import psutil as _ps19
                my_ctime = int(_ps19.Process(os.getpid()).create_time())
                # Lock acquired 1 hour BEFORE current process started -> must be flagged as PID reuse!
                reuse_lock.write_text(f"{os.getpid()}\nstarted_unix={my_ctime - 3600}\n", encoding="ascii")
                ru_active, ru_msg = inf.training_running()
                check(
                    "infer_live training_running detects same-name PID reuse when process postdates started_unix",
                    ru_active is False and "pid_reused_newer_process" in ru_msg,
                    ru_msg,
                )
            except ImportError:
                skip("infer_live PID-reuse started_unix check", "psutil not installed")
        finally:
            inf.LOCK = old_lock_19

        # 19d. Advection diagnostic speed cap (<= 135.0 km/h) & non-smearing domain-boundary exit/inflow
        # Create two frames with a multi-tile echo jump right at the 135 km/h cap + asymmetric shear
        fast_f0 = _gauss_cell(gh * 0.45, gw * 0.35, amp=55.0, sigma=14.0) + 0.8 * _gauss_cell(gh * 0.65, gw * 0.40, amp=50.0, sigma=12.0)
        # Over dt=10 min at 2.5 km/px, 9 px = 22.5 km -> 135 km/h; add gradient asymmetry to exercise hybrid_trec cap
        fast_f1 = _gauss_cell(gh * 0.45 - 5.5, gw * 0.35 + 7.5, amp=55.0, sigma=14.0) + 0.8 * _gauss_cell(gh * 0.65 - 6.0, gw * 0.40 + 8.0, amp=50.0, sigma=12.0)
        mot_fast = wm_adv.estimate_radar_motion(fast_f0, fast_f1, 10.0, km_per_px_y=2.5, km_per_px_x=2.5, max_speed_kmh=135.0)
        max_pt_spd = float(mot_fast["speed_kmh"])
        if isinstance(mot_fast["vy"], np.ndarray):
            pt_kmh = np.sqrt((mot_fast["vy"] * 2.5 * 60.0) ** 2 + (mot_fast["vx"] * 2.5 * 60.0) ** 2)
            max_pt_spd = max(max_pt_spd, float(np.max(pt_kmh)))
        check(
            "advection estimate_radar_motion caps diagnostic speed_kmh and flow field at max_speed_kmh (135 km/h)",
            float(mot_fast["speed_kmh"]) <= 135.0 + 1e-3 and max_pt_spd <= 135.05 and float(mot_fast["speed_kmh"]) > 90.0,
            f"speed_kmh={mot_fast['speed_kmh']} max_pt_spd={max_pt_spd:.3f} method={mot_fast['method']}",
        )

        # Upwind non-smearing & downwind exit test
        upwind_cell = _gauss_cell(gh * 0.5, 2.0, amp=50.0, sigma=3.0)
        adv_inflow = wm_adv.advect_grid(upwind_cell, 0.0, 1.0, 25.0, clip_min=0.0, clip_max=85.0)
        downwind_cell = _gauss_cell(gh * 0.5, float(gw - 6), amp=50.0, sigma=3.0)
        adv_exit = wm_adv.advect_grid(downwind_cell, 0.0, 1.0, 25.0, clip_min=0.0, clip_max=85.0)
        orig_exit_mass = float(np.sum(downwind_cell))
        rem_exit_mass = float(np.sum(adv_exit))
        check(
            "advection advect_grid eliminates upwind boundary smearing and lets exiting storms leave domain cleanly",
            float(np.max(adv_inflow[:, :12])) < 0.5
            and rem_exit_mass < 0.02 * orig_exit_mass
            and bool(np.isfinite(adv_exit).all()),
            f"upwind_edge_max={float(np.max(adv_inflow[:, :12])):.3f} exit_mass_ratio={rem_exit_mass / max(orig_exit_mass, 1e-6):.4f}",
        )

        # 19e. Live forecast_slot isolates unexpected advection exceptions without aborting Stage 1/2 forecasts
        orig_adv_fn = wm_adv.forecast_advection_from_radar
        orig_inf_anoms_e = list(inf._RUN_ANOMALIES)
        orig_inf_exist_e = None if inf._EXISTING_ANOMALIES is None else set(inf._EXISTING_ANOMALIES)
        old_inf_anoms_path = inf.ANOMALIES
        old_inf_preds_path = inf.PREDS
        try:
            inf.ANOMALIES = tdir / "adv_err_anomalies.jsonl"
            inf.PREDS = tdir / "adv_err_preds"
            inf._RUN_ANOMALIES.clear()
            inf._EXISTING_ANOMALIES = None
            t0_adv_err = dt.datetime(2026, 6, 5, 12, 0)
            g_dir_err = tdir / "adv_err_live" / "goes"
            m_dir_err = tdir / "adv_err_live" / "mrms"
            goes_map_err: dict[dt.datetime, Path] = {}
            mrms_map_err: dict[dt.datetime, Path] = {}
            for off_m in (-30, -20, -10, 0):
                sl_t = t0_adv_err + dt.timedelta(minutes=off_m)
                _write_synth_slot(g_dir_err, m_dir_err, sl_t, tw.NLAT, tw.NLON, 25.0, 2.0)
                doy_sl = sl_t.timetuple().tm_yday
                goes_map_err[sl_t] = g_dir_err / f"OR_ABI-L2-MCMIPC-M6_G19_s{sl_t.year:04d}{doy_sl:03d}{sl_t.hour:02d}{sl_t.minute:02d}150.npz"
                mrms_map_err[sl_t] = m_dir_err / f"{sl_t:%Y%m%d_%H%M}.npz"

            class _DummyModels:
                s1_bundle = None
                s1 = {}
                feat_cols: list[str] = []
                s2 = None
                g_mean = np.full(7, 270.0, np.float32)
                g_std = np.full(7, 15.0, np.float32)
                refl_scale = tw.REFL_SCALE
                prate_scale = tw.PRATE_SCALE
                meta = {"model_version": "dummy@test"}

            def _boom_advection(*_a, **_kw):
                raise RuntimeError("synthetic optical flow explosion")

            wm_adv.forecast_advection_from_radar = _boom_advection
            fc_err_rec = inf.forecast_slot(t0_adv_err, goes_map_err, mrms_map_err, None, None, _DummyModels(), "realtime")
            adv_err_kinds = [a.get("kind") for a in inf._RUN_ANOMALIES]
            check(
                "infer_live forecast_slot catches unexpected advection failure, sets advection_as_issued.available=False, and marks run degraded",
                fc_err_rec is not None
                and (fc_err_rec.get("advection_as_issued") or {}).get("available") is False
                and "synthetic optical flow explosion" in str((fc_err_rec.get("advection_as_issued") or {}).get("error"))
                and "advection_baseline_error" in adv_err_kinds
                and "advection_baseline_error" in inf.DEGRADED_ANOMALY_KINDS,
                str(fc_err_rec.get("advection_as_issued") if fc_err_rec else None),
            )
        finally:
            wm_adv.forecast_advection_from_radar = orig_adv_fn
            inf._RUN_ANOMALIES[:] = orig_inf_anoms_e
            inf._EXISTING_ANOMALIES = orig_inf_exist_e
            inf.ANOMALIES = old_inf_anoms_path
            inf.PREDS = old_inf_preds_path

        # 20. Wave 2a.2 (R3): Upstream radar boxes, concentric distance rings, motion/advection features,
        #     advection_residual training/fallback cascade, and zero-downtime doy_sin/doy_cos retirement
        # 20a. Canonical schema contract & intentional schema_hash bump
        w2a2_hash = tw.stage1_schema_hash(tw.STAGE1_FEATURE_COLUMNS)
        check(
            "Wave 2a.2 Stage 1 canonical schema has 180 cols (121 direct), drops doy_sin/doy_cos, and bumps schema_hash",
            len(tw.STAGE1_FEATURE_COLUMNS) == 180
            and len(tw.STAGE1_DIRECT_FEATURE_COLUMNS) == 121
            and "doy_sin" not in tw.STAGE1_FEATURE_COLUMNS
            and "doy_cos" not in tw.STAGE1_FEATURE_COLUMNS
            and all(not c.startswith("radar_") for c in tw.STAGE1_DIRECT_FEATURE_COLUMNS)
            and w2a2_hash != "55ea800a13e24067",
            f"ncols={len(tw.STAGE1_FEATURE_COLUMNS)} direct={len(tw.STAGE1_DIRECT_FEATURE_COLUMNS)} hash={w2a2_hash}",
        )

        # 20b. Upstream directional box stats, concentric distance rings, 30-min trends, and NaN coverage guard
        box_slices_20, _ring_masks_20 = tw._radar_geometry_masks()
        rs_w, cs_w, _nw = box_slices_20["west"]
        rs_nw, cs_nw, _nnw = box_slices_20["northwest"]
        w_cy = 0.5 * ((rs_w.start or 0) + (rs_w.stop or gh))
        w_cx = 0.5 * ((cs_w.start or 0) + (cs_w.stop or gw))
        west_prev_grid = _gauss_cell(w_cy, w_cx, amp=30.0, sigma=8.0)
        west_now_grid = _gauss_cell(w_cy, w_cx, amp=52.0, sigma=8.0)
        # Mask >80% of northwest box as uncovered NaN (simulating range-ring boundary)
        west_now_grid[rs_nw, cs_nw] = np.nan
        r_up_prev = {"refl": west_prev_grid.astype(np.float16), "site_refl_max": np.float32(0.0), "site_refl_valid": np.float32(1.0)}
        r_up_now = {"refl": west_now_grid.astype(np.float16), "site_refl_max": np.float32(0.0), "site_refl_valid": np.float32(1.0)}
        row_up = tw.build_feature_row(synth_frames, None, None, t_now, r_up_now, r_up_prev, radar_trend_span_min=30.0)
        check(
            "Wave 2a.2 upstream west box and concentric outer distance ring detect approaching storm while site is 0 dBZ and uncovered box emits NaN",
            row_up["radar_site_max_t0"] == 0.0
            and row_up["radar_site_frac20_t0"] == 0.0
            and row_up["radar_west_max_t0"] > 48.0
            and row_up["radar_west_frac20_t0"] > 0.05
            and row_up["radar_west_frac35_t0"] > 0.02
            and row_up["radar_west_max_trend30"] > 18.0
            and row_up["radar_ring_110_175km_max_t0"] > 45.0
            and row_up["radar_ring_0_25km_max_t0"] < 1.0
            and math.isnan(row_up["radar_northwest_max_t0"]),
            f"west_max={row_up['radar_west_max_t0']:.2f} trend={row_up['radar_west_max_trend30']:.2f} ring110={row_up['radar_ring_110_175km_max_t0']:.2f} nw={row_up['radar_northwest_max_t0']}",
        )

        # 20c. Motion vector & semi-Lagrangian advected site projection features under 10-min radar lag + train/serve parity
        rs_s20, cs_s20 = tw.resized_site_box_slices()
        s_cy = 0.5 * ((rs_s20.start or 0) + (rs_s20.stop or gh))
        s_left = float(cs_s20.start or 0)
        # Storm moving eastward at +0.75 px/min: at t0-10m sits 24 px west of site box (site = 0 dBZ); over 30+10=40m shifts +30 px into site box!
        g_m_prev = _gauss_cell(s_cy, s_left - 31.5, amp=50.0, sigma=6.0)
        g_m_now = _gauss_cell(s_cy, s_left - 24.0, amp=50.0, sigma=6.0)
        r_m_prev = {
            "refl": g_m_prev.astype(np.float16),
            "prate": np.clip((g_m_prev - 15.0) * 0.4, 0.0, None).astype(np.float16),
            "site_refl_max": np.float32(float(np.max(g_m_prev[rs_s20, cs_s20]))),
            "site_prate_max": np.float32(float(np.max(np.clip((g_m_prev[rs_s20, cs_s20] - 15.0) * 0.4, 0.0, None)))),
            "site_refl_valid": np.float32(1.0),
        }
        r_m_now = {
            "refl": g_m_now.astype(np.float16),
            "prate": np.clip((g_m_now - 15.0) * 0.4, 0.0, None).astype(np.float16),
            "site_refl_max": np.float32(float(np.max(g_m_now[rs_s20, cs_s20]))),
            "site_prate_max": np.float32(float(np.max(np.clip((g_m_now[rs_s20, cs_s20] - 15.0) * 0.4, 0.0, None)))),
            "site_refl_valid": np.float32(1.0),
        }
        row_mot_tw = tw.build_feature_row(
            synth_frames, None, None, t_now, r_m_now, r_m_prev, radar_trend_span_min=10.0, radar_lag_min=10
        )
        row_mot_inf = inf.build_stage1_row(
            synth_frames, None, None, t_now, r_m_now, r_m_prev, radar_trend_span_min=10.0, radar_lag_min=10
        )
        check(
            "Wave 2a.2 build_feature_row populates optical-flow velocity and advected site projections identically in train and live inference",
            row_mot_tw["radar_lag_min"] == 10.0
            and row_mot_tw["radar_site_max_t0"] < 3.0
            and row_mot_tw["radar_motion_u_east_kmh"] > 40.0
            and row_mot_tw["radar_motion_quality"] > 0.5
            and row_mot_tw["radar_advect_site_refl_30"] > 35.0
            and row_mot_tw["radar_advect_delta_refl_30"] > 32.0
            and all(
                (math.isnan(row_mot_tw[k]) and math.isnan(row_mot_inf[k])) or abs(row_mot_tw[k] - row_mot_inf[k]) < 1e-6
                for k in tw.STAGE1_FEATURE_COLUMNS
            ),
            f"u_east={row_mot_tw['radar_motion_u_east_kmh']:.1f} adv30={row_mot_tw['radar_advect_site_refl_30']:.2f} delta30={row_mot_tw['radar_advect_delta_refl_30']:.2f}",
        )

        # 20d. advection_residual Stage 1 anchor & continuous fallback cascade (advection -> persistence -> direct no-radar)
        try:
            import lightgbm as lgb
            import pandas as pd

            rng_20 = np.random.default_rng(2026)
            rows_20 = []
            for k in range(36):
                base_r = dict(row_empty)
                adv_v = float(rng_20.uniform(0.0, 50.0))
                pers_v = float(rng_20.uniform(0.0, 15.0))
                base_r["radar_site_max_t0"] = pers_v
                base_r["radar_advect_site_refl_30"] = adv_v
                base_r["radar_advect_delta_refl_30"] = adv_v - pers_v
                base_r["goes_c13_site_mean_t0"] = 280.0 - 0.8 * adv_v
                base_r["y_refl_30"] = max(0.0, adv_v + 1.5)
                rows_20.append(base_r)
            df_tr20 = pd.DataFrame(rows_20)
            anch_20 = tw._stage1_anchor_series(df_tr20, "y_refl_30", "advection_residual")
            reg_20 = lgb.LGBMRegressor(n_estimators=25, learning_rate=0.08, num_leaves=7, min_child_samples=4, random_state=7, verbose=-1)
            reg_20.fit(df_tr20[tw.STAGE1_FEATURE_COLUMNS], df_tr20["y_refl_30"].to_numpy() - anch_20)
            dir_20 = lgb.LGBMRegressor(n_estimators=25, learning_rate=0.08, num_leaves=7, min_child_samples=4, random_state=7, verbose=-1)
            dir_20.fit(df_tr20[tw.STAGE1_DIRECT_FEATURE_COLUMNS], df_tr20["y_refl_30"].to_numpy())
            bundle_20 = {
                "feat_cols": list(tw.STAGE1_FEATURE_COLUMNS),
                "direct_feat_cols": list(tw.STAGE1_DIRECT_FEATURE_COLUMNS),
                "schema_hash": w2a2_hash,
                "target_mode": "advection_residual",
                "prob_thresholds": {},
                "prob_calibrators": {},
                "models": {"y_refl_30": reg_20.booster_},
                "direct_models": {"y_refl_30": dir_20.booster_},
                "prob_models": {},
            }
            # Row 0: online approaching storm (persist=0, advect=46 -> prediction should track ~47.5 dBZ)
            # Row 1: advection unavailable (advect=NaN, persist=26 -> falls back to persistence anchor)
            # Row 2: radar completely offline (advect=NaN, persist=NaN -> falls back to satellite direct_models)
            r_case0 = dict(row_empty); r_case0["radar_site_max_t0"] = 0.0; r_case0["radar_advect_site_refl_30"] = 46.0; r_case0["goes_c13_site_mean_t0"] = 240.0
            r_case1 = dict(row_empty); r_case1["radar_site_max_t0"] = 26.0; r_case1["radar_advect_site_refl_30"] = np.nan; r_case1["goes_c13_site_mean_t0"] = 255.0
            r_case2 = dict(row_empty); r_case2["radar_site_max_t0"] = np.nan; r_case2["radar_advect_site_refl_30"] = np.nan; r_case2["goes_c13_site_mean_t0"] = 245.0
            p_cascade, _ = tw.predict_stage1_df(bundle_20, pd.DataFrame([r_case0, r_case1, r_case2]))
            pc = p_cascade["y_refl_30"]
            check(
                "Wave 2a.2 advection_residual Stage 1 bundle anchors on advection and cascades cleanly to persistence and direct no-radar fallback",
                len(pc) == 3
                and bool(np.isfinite(pc).all())
                and float(pc[0]) > 40.0
                and 15.0 < float(pc[1]) < 40.0
                and float(pc[2]) >= 0.0,
                f"preds={pc.tolist()}",
            )

            # 20e. Zero-downtime pre-Wave-2a.2 (doy_sin/doy_cos) serving & incumbent evaluation + pre-marker legacy backup protection
            legacy_126_cols = [c for c in tw.STAGE1_FEATURE_COLUMNS if c in ("hour_sin", "hour_cos") or not c.startswith("radar_")] + [
                "doy_sin",
                "doy_cos",
                "radar_site_max_t0",
                "radar_site_prate_max_t0",
                "radar_site_refl_trend30",
            ]
            legacy_dir_cols = [c for c in legacy_126_cols if not c.startswith("radar_")]
            df_leg_tr = df_tr20.assign(**tw.compute_legacy_doy_features(t_now))
            leg_reg = lgb.LGBMRegressor(n_estimators=10, num_leaves=5, min_child_samples=4, random_state=3, verbose=-1)
            leg_reg.fit(df_leg_tr[legacy_126_cols], df_leg_tr["y_refl_30"].to_numpy() - df_leg_tr["radar_site_max_t0"].to_numpy())
            legacy_bundle = {
                "feat_cols": legacy_126_cols,
                "direct_feat_cols": legacy_dir_cols,
                "schema_hash": tw.stage1_schema_hash(legacy_126_cols),
                "target_mode": "residual",
                "prob_thresholds": {},
                "prob_calibrators": {},
                "models": {"y_refl_30": leg_reg.booster_},
                "direct_models": {},
                "prob_models": {},
            }
            supplied_live_row = tw.supply_legacy_stage1_row(legacy_bundle, row_mot_tw, t_now)
            untouched_new_row = tw.supply_legacy_stage1_row(bundle_20, row_mot_tw, t_now)
            df_with_helper = pd.DataFrame([
                {
                    **row_mot_tw,
                    "_legacy_doy_sin": tw.compute_legacy_doy_features(t_now)["doy_sin"],
                    "_legacy_doy_cos": tw.compute_legacy_doy_features(t_now)["doy_cos"],
                    "y_refl_30": 35.0,
                }
            ])
            leg_preds_eval, _ = tw.predict_stage1_df(legacy_bundle, df_with_helper)
            bogus_bundle = {**legacy_bundle, "feat_cols": [*legacy_126_cols[:-1], "truly_absent_bogus_col"], "schema_hash": None}
            check(
                "Wave 2a.2 retired doy_sin/doy_cos shim serves pre-Wave-2a.2 bundles with zero downtime while rejecting genuine schema drift",
                tw.check_stage1_schema(legacy_bundle, supplied_live_row.keys()) == []
                and "doy_sin" not in untouched_new_row
                and "doy_sin" not in df_with_helper.columns
                and bool(np.isfinite(leg_preds_eval["y_refl_30"]).all())
                and "truly_absent_bogus_col" in tw.check_stage1_schema(
                    bogus_bundle, tw.supply_legacy_stage1_row(bogus_bundle, row_mot_tw, t_now).keys()
                ),
            )
        except ImportError:
            skip("Wave 2a.2 LightGBM advection_residual & legacy doy compatibility tests", "lightgbm not installed")

        # 20f. Pre-PR-#7 complete legacy_pre_promotion_backup (lacking _backup_complete.json) is preserved & backfilled without overwriting
        ckpt_pre7 = tdir / "ckpts_pre7_complete_backup"
        (ckpt_pre7 / "stage1_lgbm").mkdir(parents=True)
        (ckpt_pre7 / "stage2_unet").mkdir(parents=True)
        (ckpt_pre7 / "stage1_lgbm" / "feature_columns.json").write_text('["post_prom_col"]', encoding="utf-8")
        (ckpt_pre7 / "stage1_lgbm" / "y_refl_30.txt").write_text("post-prom-s1-should-not-overwrite-orig", encoding="utf-8")
        (ckpt_pre7 / "stage2_unet" / "best.pt").write_bytes(b"post-prom-s2-should-not-overwrite-orig")
        pre7_bdir = ckpt_pre7 / "legacy_pre_promotion_backup"
        (pre7_bdir / "stage1_lgbm").mkdir(parents=True)
        (pre7_bdir / "stage2_unet").mkdir(parents=True)
        (pre7_bdir / "stage1_lgbm" / "feature_columns.json").write_text('["orig_pre_step0_col"]', encoding="utf-8")
        (pre7_bdir / "stage1_lgbm" / "y_refl_30.txt").write_text("orig-pre-step0-s1", encoding="utf-8")
        (pre7_bdir / "stage2_unet" / "best.pt").write_bytes(b"orig-pre-step0-s2")
        pre7_run = ckpt_pre7 / "runs" / "20260605_050000"
        (pre7_run / "stage1_lgbm").mkdir(parents=True)
        (pre7_run / "stage2_unet").mkdir(parents=True)
        (pre7_run / "stage1_lgbm" / "y_refl_30.txt").write_text("cand-s1", encoding="utf-8")
        (pre7_run / "stage2_unet" / "best.pt").write_bytes(b"cand-s2")
        tw.promote_staged_run(
            "20260605_050000",
            pre7_run,
            None,
            split_info={"train_groups": ["g1"], "val_groups": ["g2"], "benchmark_groups": ["g3"]},
            summary_obj={"run_id": "20260605_050000", "is_active_production": True},
            ckpt_root=ckpt_pre7,
        )
        bf_doc = json.loads((pre7_bdir / "_backup_complete.json").read_text(encoding="utf-8"))
        check(
            "promote_staged_run preserves complete pre-marker legacy_pre_promotion_backup without overwriting original weights",
            bf_doc.get("backfilled_marker") is True
            and (pre7_bdir / "stage1_lgbm" / "y_refl_30.txt").read_text(encoding="utf-8") == "orig-pre-step0-s1"
            and (pre7_bdir / "stage2_unet" / "best.pt").read_bytes() == b"orig-pre-step0-s2",
            str(bf_doc),
        )

        # 21. Wave 2a.3 (R7): 10-minute catch-up, multi-scale FSS, live CSI/POD/FAR, min_n_paired, day-block bootstrap, target_utc windowing, per-model_version rollups
        # 21a. select_forecast_targets: cold-start single-slot vs bounded watermark catch-up & stale tagging
        t_latest = dt.datetime(2026, 6, 15, 16, 0)
        now_rt = dt.datetime(2026, 6, 15, 16, 4)
        goes_seq = {
            t_latest - dt.timedelta(minutes=10 * k): Path(f"g_{k}.npz")
            for k in range(10)  # -90m .. 0m so slots -60m..0m all have full (-30,-20,-10,0) history
        }
        cold_tgts = inf.select_forecast_targets(goes_seq, set(), now_rt)
        check(
            "Wave 2a.3 select_forecast_targets cold start (empty watermark) forecasts only newest realtime slot",
            cold_tgts == [(t_latest, "realtime")],
            str(cold_tgts),
        )
        cold_override_tgts = inf.select_forecast_targets(goes_seq, set(), now_rt, cold_start_catchup_min=30)
        check(
            "Wave 2a.3 select_forecast_targets --catchup-minutes cold-start override includes missed 10-min slots",
            cold_override_tgts == [
                (t_latest, "realtime"),
                (t_latest - dt.timedelta(minutes=20), "catchup"),
                (t_latest - dt.timedelta(minutes=10), "catchup"),
            ],
            str(cold_override_tgts),
        )
        wm_existing = {inf.iso(t_latest - dt.timedelta(minutes=40))}
        wm_tgts = inf.select_forecast_targets(goes_seq, wm_existing, now_rt)
        wm_bounded = inf.select_forecast_targets(goes_seq, wm_existing, now_rt, max_catchup_slots=2)
        stale_tgts = inf.select_forecast_targets(
            goes_seq,
            set(),
            t_latest + dt.timedelta(minutes=inf.STALE_GOES_MIN + 15),
        )
        check(
            "Wave 2a.3 select_forecast_targets recovers missed 10-min slots after train.lock and enforces max_catchup_slots + stale tag",
            wm_tgts == [
                (t_latest, "realtime"),
                (t_latest - dt.timedelta(minutes=30), "catchup"),
                (t_latest - dt.timedelta(minutes=20), "catchup"),
                (t_latest - dt.timedelta(minutes=10), "catchup"),
            ]
            and wm_bounded == [
                (t_latest, "realtime"),
                (t_latest - dt.timedelta(minutes=20), "catchup"),
                (t_latest - dt.timedelta(minutes=10), "catchup"),
            ]
            and stale_tgts == [(t_latest, "catchup")],
            f"wm={wm_tgts} bounded={wm_bounded} stale={stale_tgts}",
        )

        # 21b. Multi-scale FSS (4, 20, 50 km via 2D integral images) and pixel contingency + NaN range-mask parity
        fss_obs = np.zeros((48, 64), dtype=np.float32)
        fss_obs[20:24, 24:28] = 42.0  # 4x4 convective core (8x8 km at 2.0 km/px)
        fss_exact = inf.compute_fss_multi_scale(fss_obs, fss_obs, km_per_px=2.0)
        cont_exact = inf.compute_grid_contingency(fss_obs, fss_obs)
        fss_disp_pred = np.zeros((48, 64), dtype=np.float32)
        fss_disp_pred[20:24, 30:34] = 42.0  # displaced +6 px (+12 km east): zero pixel overlap!
        cont_disp = inf.compute_grid_contingency(fss_disp_pred, fss_obs)
        fss_disp = inf.compute_fss_multi_scale(fss_disp_pred, fss_obs, km_per_px=2.0)
        f4 = fss_disp["thr_35"]["scale_4km"]["fss"]
        f20 = fss_disp["thr_35"]["scale_20km"]["fss"]
        f50 = fss_disp["thr_35"]["scale_50km"]["fss"]
        check(
            "Wave 2a.3 compute_fss_multi_scale gives 1.0 on exact storm match and monotonic scale growth (4km < 20km < 50km) on displaced cell",
            abs(float(fss_exact["thr_35"]["scale_4km"]["fss"]) - 1.0) < 1e-9
            and abs(float(cont_exact["thr_35"]["csi"]) - 1.0) < 1e-9
            and float(cont_disp["thr_35"]["csi"]) == 0.0
            and f4 is not None and f20 is not None and f50 is not None
            and float(f4) < 0.05 < float(f20) < float(f50)
            and float(f50) > 0.55,
            f"exact={fss_exact['thr_35']} disp_csi={cont_disp['thr_35']} f4={f4} f20={f20} f50={f50}",
        )
        fss_masked_obs = fss_obs.copy()
        fss_masked_obs[:4, :] = np.nan
        cont_m = inf.compute_grid_contingency(fss_disp_pred, fss_masked_obs)
        fss_m = inf.compute_fss_multi_scale(fss_disp_pred, fss_masked_obs, km_per_px=2.0)
        expected_valid_px = int(np.isfinite(fss_masked_obs).sum())
        check(
            "Wave 2a.3 grid contingency and multi-scale FSS share identical NaN coverage pixel domain",
            cont_m["thr_20"]["n_pixels"] == expected_valid_px
            and fss_m["thr_20"]["scale_20km"]["n_pixels"] == expected_valid_px,
            f"expected={expected_valid_px} cont={cont_m['thr_20']['n_pixels']} fss={fss_m['thr_20']['scale_20km']['n_pixels']}",
        )

        # 21c. min_n_paired skill suppression (n=4 < 10 suppresses ratios; n=12 >= 10 unlocks skill, Brier vs clim, CSI & pooled FSS)
        def _make_synth_score_row(idx: int, day_offset: int, *, model_ver: str = "20260615_050000", reason: str = "realtime", delay_min: float = 4.0) -> dict:
            t_base_d = dt.datetime(2026, 6, 10, 14, 0) + dt.timedelta(days=day_offset, minutes=10 * (idx % 6))
            t_tgt = t_base_d + dt.timedelta(minutes=30)
            t_cre = t_base_d + dt.timedelta(minutes=delay_min)
            is_wet = (idx % 2 == 0)
            act_v = 38.0 if is_wet else 4.0
            mod_v = 36.0 if is_wet else 5.0
            pers_v = 12.0 if is_wet else 14.0
            adv_v = 30.0 if is_wet else 8.0
            g_act = fss_obs if is_wet else np.zeros_like(fss_obs)
            g_mod = fss_obs if is_wet else np.zeros_like(fss_obs)
            g_pers = fss_disp_pred if is_wet else np.zeros_like(fss_obs)
            g_adv = g_mod
            return {
                "scored_utc": inf.iso(dt.datetime(2026, 6, 15, 16, 5)),
                "created_utc": inf.iso(t_cre),
                "t0_utc": inf.iso(t_base_d),
                "horizon_min": 30,
                "target_utc": inf.iso(t_tgt),
                "issue_delay_min": delay_min,
                "effective_lead_min": round(30.0 - delay_min, 2),
                "model_version": model_ver,
                "forecast_reason": reason,
                "actual_site_refl_max": act_v,
                "persistence_site_refl_max_t0": pers_v,
                "mrms_persistence_lag_min": 0,
                "stage1_refl": inf.err_block(mod_v, act_v, pers_v, advect=adv_v),
                "stage1_prob": {
                    "prob_refl20_30": {
                        "prob": 0.88 if is_wet else 0.08,
                        "actual_exceeded": is_wet,
                        "brier": (0.12 ** 2) if is_wet else (0.08 ** 2),
                        "persist_brier": 0.45 if is_wet else 0.10,
                        "advect_brier": 0.09 if is_wet else 0.04,
                    },
                    "prob_refl35_30": {
                        "prob": 0.82 if is_wet else 0.04,
                        "actual_exceeded": is_wet,
                        "brier": (0.18 ** 2) if is_wet else (0.04 ** 2),
                        "persist_brier": 0.55 if is_wet else 0.05,
                        "advect_brier": 0.12 if is_wet else 0.02,
                    },
                },
                "stage2_refl": {
                    **inf.err_block(mod_v, act_v, pers_v, advect=adv_v),
                    "full_grid": inf.grid_err(g_mod, g_act),
                    "full_grid_persistence": inf.grid_err(g_pers, g_act),
                    "full_grid_advection": inf.grid_err(g_adv, g_act),
                },
            }

        rows_small = [_make_synth_score_row(i, day_offset=0) for i in range(4)]
        agg_sup = inf._agg(
            rows_small,
            lambda r: r["stage1_refl"]["abs_err"],
            lambda r: r["stage1_refl"]["persist_abs_err"],
            lambda r: r["stage1_refl"]["advect_abs_err"],
            min_n_paired=10,
        )
        prob_sup = inf._agg_prob(rows_small, "prob_refl20_30", min_n_paired=10)
        cat_sup = inf._agg_site_categorical(rows_small, "stage1_refl", min_n_paired=10)
        sp_sup = inf._agg_grid_spatial_skill(rows_small, min_n_paired=10)
        check(
            "Wave 2a.3 min_n_paired=10 suppresses small-sample skill ratios, Brier skill, CSI, and pooled FSS while keeping raw errors",
            agg_sup["n_paired"] == 4
            and agg_sup.get("mae") is not None
            and agg_sup.get("mae_skill_vs_persistence") is None
            and agg_sup.get("rmse_skill_vs_advection") is None
            and agg_sup.get("skill_suppressed_min_n") == 10
            and prob_sup.get("brier") is not None
            and prob_sup.get("climatology_brier") == 0.25
            and prob_sup.get("brier_skill_vs_persistence") is None
            and prob_sup.get("brier_skill_vs_climatology") is None
            and cat_sup["thr_20"]["model"] is None
            and sp_sup["contingency"]["thr_35"]["model"] is None
            and sp_sup["fss"]["thr_35"]["scale_20km"]["model"] is None,
            f"agg={agg_sup} prob={prob_sup}",
        )

        # 21d. UTC day-block bootstrap 95% CIs (< 3 day blocks suppressed; >= 4 day blocks deterministic & positive skill CI)
        rows_2days = [_make_synth_score_row(i, day_offset=(i // 6)) for i in range(12)]
        agg_2days = inf._agg(
            rows_2days,
            lambda r: r["stage1_refl"]["abs_err"],
            lambda r: r["stage1_refl"]["persist_abs_err"],
            lambda r: r["stage1_refl"]["advect_abs_err"],
            min_n_paired=10,
            include_bootstrap=True,
        )
        rows_4days = [_make_synth_score_row(i, day_offset=(i // 4)) for i in range(16)]
        agg_4days = inf._agg(
            rows_4days,
            lambda r: r["stage1_refl"]["abs_err"],
            lambda r: r["stage1_refl"]["persist_abs_err"],
            lambda r: r["stage1_refl"]["advect_abs_err"],
            min_n_paired=10,
            include_bootstrap=True,
        )
        prob_4days = inf._agg_prob(rows_4days, "prob_refl20_30", min_n_paired=10, include_bootstrap=True)
        cat_4days = inf._agg_site_categorical(rows_4days, "stage1_refl", min_n_paired=10)
        sp_4days = inf._agg_grid_spatial_skill(rows_4days, min_n_paired=10)
        b_pers = agg_4days.get("bootstrap_vs_persistence") or {}
        bp_pers = prob_4days.get("bootstrap_vs_persistence") or {}
        check(
            "Wave 2a.3 day-block bootstrap suppresses <3 UTC days and produces positive 95% skill CIs + pooled CSI/FSS across >=4 UTC days",
            (agg_2days.get("bootstrap_vs_persistence") or {}).get("available") is False
            and (agg_2days.get("bootstrap_vs_persistence") or {}).get("n_day_blocks") == 2
            and b_pers.get("available") is True
            and b_pers.get("n_day_blocks") == 4
            and float(b_pers["rmse_diff_ci95"][1]) < 0.0
            and float(b_pers["rmse_skill_ci95"][0]) > 0.5
            and bp_pers.get("available") is True
            and float(bp_pers["brier_diff_ci95"][1]) < 0.0
            and float(prob_4days["brier_skill_vs_climatology"]) > 0.8
            and float(cat_4days["thr_35"]["model"]["csi"]) == 1.0
            and float(sp_4days["fss"]["thr_35"]["scale_20km"]["model"]) > float(sp_4days["fss"]["thr_35"]["scale_20km"]["persistence"]),
            f"b_pers={b_pers} bp_pers={bp_pers} sp_fss={sp_4days['fss']['thr_35']['scale_20km']}",
        )

        # 21e. rollup() target_utc 24h windowing, effective_lead_min, by_forecast_reason, and scores_by_model_version isolation
        r21_dir = tdir / "rollup_w2a3"
        r21_dir.mkdir(parents=True, exist_ok=True)
        orig_paths_21 = (inf.SCORES, inf.FORECASTS, inf.ANOMALIES, inf.ROLLUP)
        try:
            inf.SCORES = r21_dir / "scores.jsonl"
            inf.FORECASTS = r21_dir / "forecasts.jsonl"
            inf.ANOMALIES = r21_dir / "anomalies.jsonl"
            inf.ROLLUP = r21_dir / "rollup.json"
            now_rollup_ref = dt.datetime(2026, 6, 15, 18, 0)
            # 10 scores within last 24h by target_utc under active model_v2 (5 realtime @ 4m delay, 5 catchup @ 24m delay)
            v2_recent = [
                _make_synth_score_row(
                    i,
                    day_offset=5,  # 2026-06-15T14:00..15:00Z -> target_utc ~3.5h before now_rollup_ref
                    model_ver="20260615_050000",
                    reason="realtime" if i < 5 else "catchup",
                    delay_min=4.0 if i < 5 else 24.0,
                )
                for i in range(10)
            ]
            # 2 scores from older target_utc (2026-06-13, >48h old) under retired model_v1, BUT scored_utc is just 5 min ago!
            v1_old_target_late_scored = [
                _make_synth_score_row(
                    i,
                    day_offset=3,  # 2026-06-13 -> target_utc > 24h before now_rollup_ref
                    model_ver="20260613_050000",
                    reason="catchup",
                    delay_min=50.0,
                )
                for i in range(2)
            ]
            for s_row in v1_old_target_late_scored:
                s_row["scored_utc"] = inf.iso(now_rollup_ref - dt.timedelta(minutes=5))
            for s_row in v2_recent + v1_old_target_late_scored:
                inf.append_jsonl(inf.SCORES, s_row)
            r_doc = inf.rollup(
                "ok",
                None,
                {"model": {"model_version": "20260615_050000"}},
                now_override=now_rollup_ref,
            )
        finally:
            inf.SCORES, inf.FORECASTS, inf.ANOMALIES, inf.ROLLUP = orig_paths_21

        s24_h30 = (r_doc.get("scores_last_24h") or {}).get("h30") or {}
        eff_24 = s24_h30.get("effective_lead_min") or {}
        by_rsn = s24_h30.get("by_forecast_reason") or {}
        by_mv = r_doc.get("scores_by_model_version") or {}
        check(
            "Wave 2a.3 rollup windows 24h scores by target_utc, summarizes effective_lead_min by reason, and isolates scores_by_model_version",
            (r_doc.get("scores_last_24h") or {}).get("window_basis") == "target_utc"
            and (r_doc.get("scores_last_24h") or {}).get("scored") == 10
            and (r_doc.get("scores_all_time") or {}).get("scored") == 12
            and abs(float(eff_24.get("realtime_mean_min")) - 26.0) < 1e-6
            and abs(float(eff_24.get("mean_min")) - 16.0) < 1e-6
            and (by_rsn.get("realtime") or {}).get("n") == 5
            and (by_rsn.get("catchup") or {}).get("n") == 5
            and r_doc.get("active_model_version") == "20260615_050000"
            and (r_doc.get("active_model_scores") or {}).get("scored") == 10
            and (by_mv.get("20260615_050000") or {}).get("scored") == 10
            and (by_mv.get("20260613_050000") or {}).get("scored") == 2
            and (((by_mv.get("20260615_050000") or {}).get("h30") or {}).get("stage1_site_refl") or {}).get("mae_skill_vs_persistence") is not None
            and (((by_mv.get("20260613_050000") or {}).get("h30") or {}).get("stage1_site_refl") or {}).get("mae_skill_vs_persistence") is None,
            str({
                "s24": (r_doc.get("scores_last_24h") or {}).get("scored"),
                "eff": eff_24,
                "active_mv": r_doc.get("active_model_version"),
                "mvs": {k: v.get("scored") for k, v in by_mv.items()},
            }),
        )

        # 21f. register_tasks.ps1 schedules WeatherML-HourlyInfer at 10-minute repetition starting at 00:07 (F5)
        reg_ps1_text = (REPO / "trainer" / "tasks" / "register_tasks.ps1").read_text(encoding="utf-8")
        check(
            "Wave 2a.3 / Wave 4 F5 register_tasks.ps1 schedules WeatherML-HourlyInfer every 10 minutes at :07",
            "WeatherML-HourlyInfer" in reg_ps1_text
            and "-RepetitionInterval (New-TimeSpan -Minutes 10)" in reg_ps1_text
            and "-At '00:07'" in reg_ps1_text,
            reg_ps1_text,
        )

        # 22. Wave 2a.4 (R10): size+mtime cache invalidation, picklable bounded-RAM LazyGoesFrameStore, streaming norm stats, quiet downsampling, age/budget pruning
        try:
            import pickle
            import torch  # noqa: F401

            # 22a. Size-aware cache invalidation (even when mtime is preserved by rsync/restore) + superseded sibling cleanup
            r10_dir = tdir / "r10_cache_test"
            old_fc_r10 = tw.FRAME_CACHE
            try:
                tw.FRAME_CACHE = r10_dir / "frame_cache"
                g_src = r10_dir / "live" / "2026" / "06" / "10" / "goes" / "OR_ABI-L2-MCMIPC-M6_G19_s20261611201150.npz"
                g_src.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(g_src, bands=np.full((7, 16, 24), 280.0, dtype=np.float16))
                orig_g_mt = g_src.stat().st_mtime
                arr1 = tw.cached_goes(g_src)
                key1, _ = tw.goes_cache_key_for(g_src)
                # Replace g_src with higher-entropy repaired array (changes compressed byte size!) while keeping IDENTICAL mtime
                rng_r10 = np.random.default_rng(10)
                repaired_bands = (240.0 + rng_r10.normal(0.0, 4.0, size=(7, 16, 24))).astype(np.float16)
                np.savez_compressed(g_src, bands=repaired_bands, repaired_note=np.array(["size_changed"]))
                os.utime(g_src, (orig_g_mt, orig_g_mt))
                key2, _ = tw.goes_cache_key_for(g_src)
                arr2 = tw.cached_goes(g_src)
                check(
                    "Wave 2a.4 R10 cached_goes invalidates stale cache on byte-size change even with preserved mtime and removes old-size sibling",
                    key1 != key2
                    and float(np.mean(arr1)) > 275.0
                    and float(np.mean(arr2)) < 250.0
                    and key2.is_file()
                    and not key1.exists(),
                    f"key1={key1.name} key2={key2.name} m1={float(np.mean(arr1))} m2={float(np.mean(arr2))}",
                )

                # 22b. LazyGoesFrameStore bounded-RAM LRU cap, zero-RAM SSD warmup, Windows spawn pickle round-trip, & streaming norm stats
                lazy_paths: list[Path] = []
                for gi in range(8):
                    gp = r10_dir / "live" / "2026" / "06" / "10" / "goes" / f"OR_ABI-L2-MCMIPC-M6_G19_s202616113{gi:02d}150.npz"
                    b_arr = np.full((7, 16, 24), 250.0 + 3.0 * gi, dtype=np.float16)
                    b_arr[0, 0, 0] = np.float16(np.nan)
                    np.savez_compressed(gp, bands=b_arr)
                    lazy_paths.append(gp)

                store = tw.LazyGoesFrameStore(lazy_paths, max_ram_frames=3)
                store.warm_ssd(workers=2)
                res_after_warm = store.resident_frames
                max_res_seen = 0
                for gp in lazy_paths:
                    _ = store[gp]
                    max_res_seen = max(max_res_seen, store.resident_frames)
                # Repeat accesses to the 2 most recent frames -> LRU hits!
                _ = store[lazy_paths[-1]]
                _ = store[lazy_paths[-2]]
                unpickled_store = pickle.loads(pickle.dumps(store))
                unpickled_res_init = unpickled_store.resident_frames
                unpickled_eq = bool(np.allclose(unpickled_store[lazy_paths[0]], store[lazy_paths[0]], equal_nan=True))

                # Compare streaming two-pass compute_goes_norm_stats against eager np.stack
                sm_mean, sm_std = tw.compute_goes_norm_stats(lazy_paths, store)
                eager_stack = np.stack([store[p].astype(np.float32) for p in lazy_paths])
                eg_mean = np.nanmean(eager_stack, axis=(0, 2, 3)).astype(np.float32)
                eg_std = (np.nanstd(eager_stack, axis=(0, 2, 3)) + 1e-3).astype(np.float32)
                check(
                    "Wave 2a.4 R10 LazyGoesFrameStore warms SSD with 0 resident RAM arrays, caps LRU <= max_ram_frames, pickles cleanly, and matches eager norm stats",
                    res_after_warm == 0
                    and max_res_seen == 3
                    and store.resident_frames <= 3
                    and store.hits >= 2
                    and unpickled_res_init == 0
                    and unpickled_eq
                    and float(np.max(np.abs(sm_mean - eg_mean))) < 1e-4
                    and float(np.max(np.abs(sm_std - eg_std))) < 1e-4,
                    f"warm_res={res_after_warm} max_res={max_res_seen} hits={store.hits} mean_diff={float(np.max(np.abs(sm_mean - eg_mean)))}",
                )

                # 22c. Quiet-period clear-air training downsampling preserves 100% of active/pre-storm rows
                p_quiet_r = Path("r_quiet")
                p_active_r = Path("r_active")
                r_map_ds = {
                    (p_quiet_r, "mrms"): {
                        "site_refl_valid": np.float32(1.0),
                        "site_refl_max": np.float32(0.0),
                        "refl": np.zeros((16, 16), dtype=np.float16),
                    },
                    (p_active_r, "mrms"): {
                        "site_refl_valid": np.float32(1.0),
                        "site_refl_max": np.float32(0.0),
                        # Site is 0 dBZ, but an approaching 22 dBZ cell sits on the domain edge -> MUST NOT be dropped!
                        "refl": np.full((16, 16), 22.0, dtype=np.float16),
                    },
                }
                synth_train_s = [
                    {"id": f"q{i}", "radar_src": "mrms", "radar": {-30: p_quiet_r, 0: p_quiet_r, 30: p_quiet_r, 60: p_quiet_r}}
                    for i in range(9)
                ] + [
                    {"id": f"a{i}", "radar_src": "mrms", "radar": {-30: p_quiet_r, 0: p_active_r, 30: p_quiet_r, 60: p_quiet_r}}
                    for i in range(4)
                ]
                kept_s, ds_meta = tw.downsample_quiet_train_samples(synth_train_s, r_map_ds, stride=3)
                kept_ids = {s["id"] for s in kept_s}
                check(
                    "Wave 2a.4 R10 downsample_quiet_train_samples strides completely quiet rows (9->3) while preserving 100% of domain-active rows",
                    ds_meta["applied"] is True
                    and ds_meta["quiet_dropped"] == 6
                    and ds_meta["active_preserved"] == 4
                    and len(kept_s) == 7
                    and {"a0", "a1", "a2", "a3"}.issubset(kept_ids),
                    str(ds_meta),
                )

                # 22d. prune_stale_frame_cache deduplicates old-size siblings, prunes aged unreferenced files, enforces GiB budget, and protects active dataset files
                fc_r10 = r10_dir / "fc_hygiene"
                (fc_r10 / "goes").mkdir(parents=True, exist_ok=True)
                (fc_r10 / "radar").mkdir(parents=True, exist_ok=True)
                ref_now = 1_900_000_000.0
                sib_old = fc_r10 / "goes" / f"{tw.GOES_CACHE_PREFIX}ev1_scanA_s1000.npy"
                sib_new = fc_r10 / "goes" / f"{tw.GOES_CACHE_PREFIX}ev1_scanA_s1200.npy"
                aged_unref = fc_r10 / "goes" / f"{tw.GOES_CACHE_PREFIX}old_unused_s900.npy"
                aged_prot = fc_r10 / "goes" / f"{tw.GOES_CACHE_PREFIX}active_protected_s900.npy"
                budget_old = fc_r10 / "radar" / f"{tw.RADAR_CACHE_PREFIX}mrms_ev0_r1_s500.npz"
                budget_recent = fc_r10 / "radar" / f"{tw.RADAR_CACHE_PREFIX}mrms_ev0_r2_s500.npz"
                payload_64k = b"x" * 65536
                for fp, mt in [
                    (sib_old, ref_now - 200.0),
                    (sib_new, ref_now - 50.0),
                    (aged_unref, ref_now - 60 * 86400.0),
                    (aged_prot, ref_now - 60 * 86400.0),
                    (budget_old, ref_now - 5 * 86400.0),
                    (budget_recent, ref_now - 100.0),
                ]:
                    fp.write_bytes(payload_64k)
                    os.utime(fp, (mt, mt))
                # 4 surviving 64 KiB files = 256 KiB; set budget to 200 KiB so oldest unreferenced (`budget_old`) is evicted!
                budget_gib = (200 * 1024) / float(1024 ** 3)
                hyg = tw.prune_stale_frame_cache(
                    fc_r10,
                    max_age_days=45.0,
                    max_cache_gib=budget_gib,
                    protected_files={aged_prot.name, sib_new.name},
                    now_ts=ref_now,
                )
                check(
                    "Wave 2a.4 R10 prune_stale_frame_cache evicts old-size siblings, >45d unreferenced files, and over-budget files while preserving protected active files",
                    hyg["superseded_siblings_removed"] == 1
                    and hyg["aged_removed"] == 1
                    and hyg["budget_removed"] == 1
                    and not sib_old.exists()
                    and sib_new.exists()
                    and not aged_unref.exists()
                    and aged_prot.exists()
                    and not budget_old.exists()
                    and budget_recent.exists(),
                    str(hyg),
                )
            finally:
                tw.FRAME_CACHE = old_fc_r10
        except ImportError:
            skip("Wave 2a.4 R10 LazyGoesFrameStore & size-cache tests", "torch not installed")

        # 23. Wave 2b (R5 multi-scale targets, primary scorecard & regime eval + R6 decoupled promotion, confirmation split & retrain gate)
        check(
            "Wave 2b R5 radar cache prefix bumped to >= v6_",
            tw.RADAR_CACHE_PREFIX.startswith("v") and int(tw.RADAR_CACHE_PREFIX.split("_", 1)[0][1:]) >= 6,
            tw.RADAR_CACHE_PREFIX,
        )
        li5, lo5 = tw.site_box_indices_km(5.0)
        li25, lo25 = tw.site_box_indices_km(25.0)
        li50, lo50 = tw.site_box_indices()
        rs5, cs5 = tw.resized_box_slices_km(5.0)
        check(
            "Wave 2b R5 site_box_indices_km(5.0) and resized_box_slices_km(5.0) guarantee >=1 cell even on coarse grids",
            len(li5) >= 1
            and len(lo5) >= 1
            and ((rs5.stop or 0) - (rs5.start or 0)) >= 1
            and ((cs5.stop or 0) - (cs5.start or 0)) >= 1,
            f"li5={len(li5)} lo5={len(lo5)} rs5={rs5} cs5={cs5}",
        )
        old_fc_23 = tw.FRAME_CACHE
        try:
            w2b_dir = tdir / "wave2b_tests"
            tw.FRAME_CACHE = w2b_dir / "fcache"
            ms_mrms_path = w2b_dir / "concentric_mrms.npz"
            ms_mrms_path.parent.mkdir(parents=True, exist_ok=True)
            refl_conc = np.full((tw.NLAT, tw.NLON), 5.0, dtype=np.float16)
            refl_conc[np.ix_(li5, lo5)] = np.float16(15.0)
            i25_only = [i for i in li25 if i not in set(li5)]
            i50_only = [i for i in li50 if i not in set(li25)]
            if i25_only and i50_only:
                refl_conc[i25_only[0], lo25[len(lo25) // 2]] = np.float16(36.0)
                refl_conc[i50_only[0], lo50[len(lo50) // 2]] = np.float16(52.0)
                np.savez_compressed(
                    ms_mrms_path,
                    reflectivity=refl_conc,
                    precip_rate=np.zeros((tw.NLAT, tw.NLON), dtype=np.float16),
                    missing=np.array([], dtype=str),
                )
                r_conc = tw.cached_radar(ms_mrms_path, "mrms")
                adv_conc = wm_adv.forecast_advection_from_radar(
                    r_conc,
                    r_conc,
                    dt_motion_min=10.0,
                    lag_min=0,
                    horizons=(30, 60),
                    site_box_slices=tw.resized_site_box_slices(),
                    extra_box_slices=tw.extra_site_box_slices(),
                    km_per_px_y=2.0,
                    km_per_px_x=2.0,
                )
                check(
                    "Wave 2b R5 cached_radar(v6_) and forecast_advection_from_radar preserve distinct 5 km, 25 km, and 50 km site maxima",
                    abs(float(r_conc["site_5km_refl_max"]) - 15.0) < 1e-2
                    and abs(float(r_conc["site_25km_refl_max"]) - 36.0) < 1e-2
                    and abs(float(r_conc["site_refl_max"]) - 52.0) < 1e-2
                    and abs(float(adv_conc["site"]["site_5km_refl_max_30"]) - 15.0) < 1e-2
                    and abs(float(adv_conc["site"]["site_25km_refl_max_30"]) - 36.0) < 1e-2,
                    str({k: r_conc.get(k) for k in ("site_5km_refl_max", "site_25km_refl_max", "site_refl_max")}),
                )

            # 23b. build_primary_scorecard tier selection + load_group_regimes
            sc_main = tw.build_primary_scorecard({
                "exceedance": {
                    "prob_refl35_25km_30": {"positives": 8, "brier": 0.08, "brier_skill_vs_advection": 0.15, "brier_skill_vs_persistence": 0.25},
                    "prob_refl35_25km_60": {"positives": 7, "brier": 0.10, "brier_skill_vs_advection": 0.20, "brier_skill_vs_persistence": 0.30},
                    "prob_precip_site_60": {"positives": 12, "brier": 0.11, "brier_skill_vs_advection": 0.18, "brier_skill_vs_persistence": 0.22, "csi": 0.45},
                },
                "multiscale_targets": {
                    "y_refl_25km_30": {"rmse": 6.2, "wet_only": {"rmse": 8.4}, "csi20": {"csi": 0.55}, "csi35": {"csi": 0.40}},
                },
            })
            sc_fb = tw.build_primary_scorecard({
                "exceedance": {
                    "prob_refl35_25km_30": {"positives": 0, "brier": 0.01},
                    "prob_refl35_25km_60": {"positives": 0, "brier": 0.01},
                    "prob_refl20_25km_30": {"positives": 6, "brier": 0.09, "brier_skill_vs_advection": 0.12},
                    "prob_refl20_25km_60": {"positives": 5, "brier": 0.11, "brier_skill_vs_advection": 0.16},
                },
            })
            check(
                "Wave 2b R5 build_primary_scorecard computes locked-in 25 km 35 dBZ BSS vs advection and falls back to 20 dBZ when 35 dBZ has 0 positives",
                sc_main["active_tier"] == "25km_35dbz"
                and abs(float(sc_main["primary_bss_vs_advection"]) - 0.175) < 1e-6
                and sc_main["stage2_experimental"]["experimental"] is True
                and sc_fb["active_tier"] == "25km_20dbz_fallback"
                and abs(float(sc_fb["primary_bss_vs_advection"]) - 0.14) < 1e-6,
                str({"main": sc_main["active_tier"], "fb": sc_fb["active_tier"]}),
            )

            reg_root = w2b_dir / "reg_root"
            (reg_root / "historical" / "20240115_win").mkdir(parents=True, exist_ok=True)
            (reg_root / "events.json").write_text(
                json.dumps([{"name": "20240410_curated", "sat": 16, "start": "2024-04-10T18:00", "hours": 12, "label": "severe"}]),
                encoding="utf-8",
            )
            (reg_root / "historical" / "discovered_events.json").write_text(
                json.dumps({
                    "events": [
                        {
                            "name": "20240501_sup",
                            "sat": 16,
                            "start": "2024-05-01T18:00",
                            "hours": 10,
                            "label": "supercell",
                            "discovery": {"season": "MAM", "regime": "supercell"},
                        }
                    ]
                }),
                encoding="utf-8",
            )
            (reg_root / "historical" / "20240115_win" / "metadata.json").write_text(
                json.dumps({
                    "event": {"name": "20240115_win", "sat": 16, "start": "2024-01-15T12:00", "hours": 12, "label": "winter"},
                    "status": "complete",
                }),
                encoding="utf-8",
            )
            loaded_regs = tw.load_group_regimes(reg_root)
            check(
                "Wave 2b R5 load_group_regimes merges events.json, discovered_events.json (label/discovery.regime), and nested metadata.json['event'] regimes",
                loaded_regs == {"20240410_curated": "severe", "20240501_sup": "supercell", "20240115_win": "winter"},
                str(loaded_regs),
            )

            # 23c. Expanded split_samples scaling (3-5 storms + 2-3 live days) & disjoint confirmation_groups.json holdout
            samples_26 = []
            for hi in range(16):
                gname = f"202305{hi + 1:02d}_storm"
                for k in range(3):
                    samples_26.append({
                        "group": gname,
                        "kind": "historical",
                        "t": dt.datetime(2023, 5, hi + 1, 18, 10 * k),
                        "radar_src": "mrms",
                        "goes": {},
                        "radar": {},
                    })
            for li_idx in range(10):
                gname = f"live_2026-06-{li_idx + 1:02d}"
                for k in range(3):
                    samples_26.append({
                        "group": gname,
                        "kind": "live",
                        "t": dt.datetime(2026, 6, li_idx + 1, 12, 10 * k),
                        "radar_src": "mrms",
                        "goes": {},
                        "radar": {},
                    })
            sp26_ckpt = w2b_dir / "sp26_ckpt"
            sp26_ckpt.mkdir(parents=True, exist_ok=True)
            tr26, va26, bm26, _note26, _kind26 = tw.split_samples(
                samples_26, radar_arr=None, ckpt_dir=sp26_ckpt, persist_benchmark=True
            )
            cf26_doc = json.loads((sp26_ckpt / "confirmation_groups.json").read_text(encoding="utf-8"))
            bm26_doc = json.loads((sp26_ckpt / "benchmark_groups.json").read_text(encoding="utf-8"))
            tr26_g = {s["group"] for s in tr26}
            va26_g = {s["group"] for s in va26}
            bm26_g = {s["group"] for s in bm26}
            cf26_g = set(cf26_doc["groups"])
            check(
                "Wave 2b R6 split_samples scales benchmark to >=5 groups and isolates a strictly disjoint confirmation_groups.json holdout",
                len(cf26_g) == 5
                and len(bm26_g) >= 5
                and set(bm26_doc["groups"]) == bm26_g
                and not (tr26_g & va26_g)
                and not (tr26_g & bm26_g)
                and not (va26_g & bm26_g)
                and not ((tr26_g | va26_g | bm26_g) & cf26_g),
                f"tr={len(tr26_g)} va={len(va26_g)} bm={sorted(bm26_g)} cf={sorted(cf26_g)}",
            )

            # 23d. paired_group_bootstrap_rmse_ci + decoupled Stage 1 vs Stage 2 promotion, pruning & version tag
            ci_small = tw.paired_group_bootstrap_rmse_ci(
                {"g1": 10.0, "g2": 10.0, "g3": 10.0},
                {"g1": 40.0, "g2": 40.0, "g3": 40.0},
                {"g1": 90.0, "g2": 90.0, "g3": 90.0},
            )
            ci_win = tw.paired_group_bootstrap_rmse_ci(
                {f"g{i}": 10.0 for i in range(5)},
                {f"g{i}": 25.0 for i in range(5)},
                {f"g{i}": 90.0 for i in range(5)},
            )
            ci_lose = tw.paired_group_bootstrap_rmse_ci(
                {f"g{i}": 10.0 for i in range(5)},
                {f"g{i}": 100.0 for i in range(5)},
                {f"g{i}": 36.0 for i in range(5)},
            )
            check(
                "Wave 2b R6 paired_group_bootstrap_rmse_ci requires >=4 groups and gates upper 95% CI cleanly",
                ci_small["available"] is False
                and ci_win["available"] is True
                and ci_win["rmse_diff_ci95"][1] < 0.0
                and ci_lose["available"] is True
                and ci_lose["rmse_diff_ci95"][1] > 0.0,
                str({"small": ci_small, "win": ci_win["rmse_diff_ci95"], "lose": ci_lose["rmse_diff_ci95"]}),
            )

            if lgb is not None and torch is not None and pd is not None:
                ckpt_dec = w2b_dir / "ckpt_decouple"
                ckpt_dec.mkdir(parents=True, exist_ok=True)
                g_names_dec = ["ev_d1", "ev_d2", "ev_d3", "ev_d4", "live_2026-06-05"]
                gp_dec = w2b_dir / "g_dec.npz"
                rp_t0_dec = w2b_dir / "r_t0_dec.npz"
                rp_tg_dec = w2b_dir / "r_tg_dec.npz"
                g_arr_dec = {gp_dec: np.ones((7, tw.OUT_H, tw.OUT_W), dtype=np.float32) * 240.0}
                r_arr_dec = {
                    (rp_t0_dec, "mrms"): {
                        "refl": np.full((tw.OUT_H, tw.OUT_W), 20.0, dtype=np.float16),
                        "prate": np.full((tw.OUT_H, tw.OUT_W), 1.0, dtype=np.float16),
                        "site_refl_max": np.float32(20.0),
                        "site_prate_max": np.float32(1.0),
                        "site_refl_valid": np.float32(1.0),
                    },
                    (rp_tg_dec, "mrms"): {
                        "refl": np.full((tw.OUT_H, tw.OUT_W), 26.0, dtype=np.float16),
                        "prate": np.full((tw.OUT_H, tw.OUT_W), 2.0, dtype=np.float16),
                        "site_refl_max": np.float32(26.0),
                        "site_prate_max": np.float32(2.0),
                        "site_refl_valid": np.float32(1.0),
                    },
                }
                eval_s_dec = []
                eval_rows_dec = []
                fcols_dec = list(tw.STAGE1_FEATURE_COLUMNS)
                dfcols_dec = list(tw.STAGE1_DIRECT_FEATURE_COLUMNS)
                for gi, gn in enumerate(g_names_dec):
                    for k in range(3):
                        eval_s_dec.append({
                            "group": gn,
                            "kind": "live" if gn.startswith("live_") else "historical",
                            "t": dt.datetime(2026, 6, 1 + gi, 12, 10 * k),
                            "radar_src": "mrms",
                            "goes": {o: gp_dec for o in tw.HIST_OFFSETS},
                            "radar": {0: rp_t0_dec, -10: rp_t0_dec, -20: rp_t0_dec, -30: rp_t0_dec, 30: rp_tg_dec, 60: rp_tg_dec},
                        })
                        row = {c: float(0.1 * (gi + 1) + 0.01 * k) for c in fcols_dec}
                        row["radar_site_max_t0"] = 20.0
                        row["radar_site_prate_max_t0"] = 1.0
                        # advection sits just below 20 dBZ so its binary P(>=20 dBZ) forecast misses and the
                        # PR #11 primary-BSS gate (BSS vs advection) is defined and positive for a good candidate
                        row["radar_advect_site_refl_30"] = 19.0
                        row["radar_advect_site_refl_60"] = 19.0
                        row["radar_advect_site_prate_30"] = 1.0
                        row["radar_advect_site_prate_60"] = 1.0
                        row["y_refl_30"] = 26.0
                        row["y_refl_60"] = 26.0
                        row["y_prate_30"] = 2.0
                        row["y_prate_60"] = 2.0
                        row["group"] = gn
                        eval_rows_dec.append(row)
                df_eval_dec = pd.DataFrame(eval_rows_dec)
                g_mean_dec = np.full(7, 240.0, dtype=np.float32)
                g_std_dec = np.ones(7, dtype=np.float32)

                def _stage_dec_run(rid: str, s1_delta_dbz: float, s2_pred_dbz: float):
                    rdir = ckpt_dec / "runs" / rid
                    s1d = rdir / "stage1_lgbm"
                    s2d = rdir / "stage2_unet"
                    s1d.mkdir(parents=True, exist_ok=True)
                    s2d.mkdir(parents=True, exist_ok=True)
                    rng_d = np.random.default_rng(123)
                    X_fit = pd.DataFrame(rng_d.normal(size=(24, len(fcols_dec))), columns=fcols_dec)
                    for tgt in tw.STAGE1_TARGETS:
                        yv = np.full(24, s1_delta_dbz if "refl" in tgt else 0.5, dtype=float) + rng_d.normal(0.0, 1e-4, size=24)
                        reg = lgb.LGBMRegressor(n_estimators=4, num_leaves=3, min_child_samples=3, learning_rate=0.5, random_state=7, verbose=-1)
                        reg.fit(X_fit, yv)
                        tw.atomic_lgb_save(reg.booster_, s1d / f"{tgt}.txt")
                    # P(>=20 dBZ) classifiers (~0.83) so the Stage 1 primary BSS vs advection exists (PR #11 gate)
                    y_cls = np.array([1] * 20 + [0] * 4)
                    for pname_d in ("prob_refl20_30", "prob_refl20_60"):
                        clf = lgb.LGBMClassifier(n_estimators=2, num_leaves=2, min_child_samples=30, random_state=7, verbose=-1)
                        clf.fit(X_fit, y_cls)
                        tw.atomic_lgb_save(clf.booster_, s1d / f"{pname_d}.txt")
                    tw.atomic_write_json(s1d / "feature_columns.json", fcols_dec)
                    tw.atomic_write_json(s1d / "direct_feature_columns.json", dfcols_dec)
                    tw.atomic_write_json(
                        s1d / "schema_meta.json",
                        {
                            "schema_version": 3,
                            "schema_hash": tw.stage1_schema_hash(fcols_dec),
                            "target_mode": "advection_residual",
                            "direct_feature_columns": dfcols_dec,
                            "run_id": rid,
                        },
                    )
                    UNetCls = tw.build_unet()
                    um = UNetCls()
                    with torch.no_grad():
                        for p_param in um.parameters():
                            p_param.zero_()
                        um.out.bias[0] = float(s2_pred_dbz / tw.REFL_SCALE)
                        um.out.bias[1] = float(s2_pred_dbz / tw.REFL_SCALE)
                        um.out.bias[2] = float(math.log1p(2.0) / tw.PRATE_SCALE)
                    tw.atomic_torch_save(
                        {
                            "model": um.state_dict(),
                            "epoch": 1,
                            "seed": 7,
                            "g_mean": g_mean_dec,
                            "g_std": g_std_dec,
                            "out_channels": tw.OUT_CH,
                            "refl_scale": tw.REFL_SCALE,
                            "prate_scale": tw.PRATE_SCALE,
                            "run_id": rid,
                        },
                        s2d / "best.pt",
                    )
                    tw.atomic_write_json(rdir / "summary.json", {"run_id": rid})
                    s2_ev, _ = tw.evaluate_stage2_model(
                        um, eval_s_dec, g_arr_dec, r_arr_dec, g_mean_dec, g_std_dec, device=torch.device("cpu"), workers=0
                    )
                    return rdir, tw.load_stage1_bundle(s1d), s2_ev

                sp_meta_dec = {
                    "train_groups": ["tr_only_group"],
                    "val_groups": ["va_only_group"],
                    "benchmark_groups": g_names_dec,
                }
                # Base incumbent: Stage 1 error = |26 - 22| = 4.0 dBZ (advection base 19 + delta 3); Stage 2 error = |26 - 22| = 4.0 dBZ
                rdir_base, _b_base, _s2_base = _stage_dec_run("20260601_050000", s1_delta_dbz=3.0, s2_pred_dbz=22.0)
                tw.promote_staged_run(
                    "20260601_050000",
                    rdir_base,
                    None,
                    promote_stage1=True,
                    promote_stage2=True,
                    active_before=tw.resolve_active_checkpoints(ckpt_dec),
                    split_info=sp_meta_dec,
                    summary_obj={"run_id": "20260601_050000", "is_active_production": True},
                    ckpt_root=ckpt_dec,
                )

                # Candidate 1: Stage 1 improves to ~1.5 dBZ error (beats advection 7.0 and persistence 6.0), Stage 2 degrades to 8.0 dBZ error -> Stage 1 ONLY promotes!
                rdir_s1w, b_s1w, s2_s1w = _stage_dec_run("20260602_050000", s1_delta_dbz=5.5, s2_pred_dbz=18.0)
                act_before_1 = tw.resolve_active_checkpoints(ckpt_dec)
                dec_s1w = tw.decide_promotion(
                    smoke=False,
                    no_promote=False,
                    force_promote=False,
                    cand_s1_bundle=b_s1w,
                    cand_s2_metrics=s2_s1w,
                    eval_df=df_eval_dec,
                    eval_samples=eval_s_dec,
                    goes_arr=g_arr_dec,
                    radar_arr=r_arr_dec,
                    device=torch.device("cpu"),
                    workers=0,
                    active_info=act_before_1,
                    eval_groups=g_names_dec,
                    eval_split="benchmark",
                )
                check(
                    "Wave 2b R6 decide_promotion promotes Stage 1 independently while holding incumbent Stage 2 on Stage 2 regression",
                    dec_s1w["promoted"] is True
                    and dec_s1w["stage1_promoted"] is True
                    and dec_s1w["stage2_promoted"] is False
                    and dec_s1w["all_stages_promoted"] is False
                    and "partial_promotion:stage1_only" in dec_s1w["reason"],
                    str(dec_s1w),
                )
                tw.promote_staged_run(
                    "20260602_050000",
                    rdir_s1w,
                    act_before_1.get("run_id"),
                    promote_stage1=True,
                    promote_stage2=False,
                    active_before=act_before_1,
                    split_info=sp_meta_dec,
                    summary_obj={"run_id": "20260602_050000", "is_active_production": True},
                    ckpt_root=ckpt_dec,
                )
                m_dec = inf.Models(ckpt_dec)
                for zi in range(4):
                    (ckpt_dec / "runs" / f"2026060{3 + zi}_050000").mkdir(parents=True, exist_ok=True)
                tw.prune_run_dirs(ckpt_dec, keep_full=2)
                check(
                    "Wave 2b R6 decoupled current.json tags live model_version s1:<id>+s2:<id> and protects both run dirs from prune_run_dirs",
                    str(m_dec.meta.get("model_version") or "").startswith("s1:20260602_050000+s2:20260601_050000@")
                    and m_dec.meta.get("stage2_experimental") is True
                    and (ckpt_dec / "runs" / "20260601_050000").is_dir()
                    and (ckpt_dec / "runs" / "20260602_050000").is_dir(),
                    str(m_dec.meta),
                )

                # Candidate 2: Stage 1 regresses (6.0 dBZ error vs 1.5 dBZ; ties persistence), Stage 2 improves (1.0 dBZ error vs 4.0 dBZ) -> Stage 2 ONLY promotes!
                _rdir_s2w, b_s2w, s2_s2w = _stage_dec_run("20260608_050000", s1_delta_dbz=1.0, s2_pred_dbz=25.0)
                dec_s2w = tw.decide_promotion(
                    smoke=False,
                    no_promote=False,
                    force_promote=False,
                    cand_s1_bundle=b_s2w,
                    cand_s2_metrics=s2_s2w,
                    eval_df=df_eval_dec,
                    eval_samples=eval_s_dec,
                    goes_arr=g_arr_dec,
                    radar_arr=r_arr_dec,
                    device=torch.device("cpu"),
                    workers=0,
                    active_info=tw.resolve_active_checkpoints(ckpt_dec),
                    eval_groups=g_names_dec,
                    eval_split="benchmark",
                )
                check(
                    "Wave 2b R6 decide_promotion promotes Stage 2 independently while holding incumbent Stage 1 on Stage 1 regression",
                    dec_s2w["promoted"] is True
                    and dec_s2w["stage1_promoted"] is False
                    and dec_s2w["stage2_promoted"] is True
                    and "partial_promotion:stage2_only" in dec_s2w["reason"],
                    str(dec_s2w),
                )

                # 23e. check_retrain_needed() pre-unload trigger gate (fresh skip vs max_age vs new storm event vs new wet live samples)
                rt_data = w2b_dir / "rt_data"
                base_ev_dir = rt_data / "historical" / "20240501_base"
                for k in range(5):
                    _write_synth_slot(
                        base_ev_dir / "goes",
                        base_ev_dir / "mrms",
                        dt.datetime(2024, 5, 1, 18, 10 * k),
                        tw.NLAT,
                        tw.NLON,
                        35.0,
                        2.0,
                    )
                tw.atomic_write_json(
                    ckpt_dec / "latest_summary.json",
                    {
                        "run_id": "20260602_050000",
                        "smoke_test": False,
                        "timestamp_utc": "2026-06-10T05:00:00+00:00",
                        "promotion": {"promoted": True, "reason": "passed_promotion_gate"},
                        "groups": {"20240501_base": {"kind": "historical"}},
                    },
                )
                old_min_wet = tw.cfg.RETRAIN_MIN_NEW_WET_SAMPLES
                old_max_days = tw.cfg.RETRAIN_MAX_DAYS
                old_trig_mode = tw.cfg.RETRAIN_TRIGGER_MODE
                try:
                    tw.cfg.RETRAIN_TRIGGER_MODE = "triggered"
                    tw.cfg.RETRAIN_MAX_DAYS = 7.0
                    tw.cfg.RETRAIN_MIN_NEW_WET_SAMPLES = 3
                    rt_skip = tw.check_retrain_needed(
                        rt_data, ckpt_dec, now_utc=dt.datetime(2026, 6, 11, 5, 0, tzinfo=dt.timezone.utc)
                    )
                    rt_age = tw.check_retrain_needed(
                        rt_data, ckpt_dec, now_utc=dt.datetime(2026, 6, 18, 5, 0, tzinfo=dt.timezone.utc)
                    )
                    new_ev_dir = rt_data / "historical" / "20240515_new"
                    for k in range(5):
                        _write_synth_slot(
                            new_ev_dir / "goes",
                            new_ev_dir / "mrms",
                            dt.datetime(2024, 5, 15, 18, 10 * k),
                            tw.NLAT,
                            tw.NLON,
                            40.0,
                            3.0,
                        )
                    rt_hist = tw.check_retrain_needed(
                        rt_data, ckpt_dec, now_utc=dt.datetime(2026, 6, 11, 5, 0, tzinfo=dt.timezone.utc)
                    )
                    tw.atomic_write_json(
                        ckpt_dec / "latest_summary.json",
                        {
                            "run_id": "20260602_050000",
                            "smoke_test": False,
                            "timestamp_utc": "2026-06-10T05:00:00+00:00",
                            "promotion": {"promoted": True, "reason": "passed_promotion_gate"},
                            "groups": {
                                "20240501_base": {"kind": "historical"},
                                "20240515_new": {"kind": "historical"},
                            },
                        },
                    )
                    live_rt_day = rt_data / "live" / "2026" / "06" / "10"
                    for k in range(8):
                        _write_synth_slot(
                            live_rt_day / "goes",
                            live_rt_day / "mrms",
                            dt.datetime(2026, 6, 10, 12, 0) + dt.timedelta(minutes=10 * k),
                            tw.NLAT,
                            tw.NLON,
                            32.0,
                            2.5,
                        )
                    rt_wet = tw.check_retrain_needed(
                        rt_data, ckpt_dec, now_utc=dt.datetime(2026, 6, 11, 5, 0, tzinfo=dt.timezone.utc)
                    )
                    check(
                        "Wave 2b R6 check_retrain_needed skips quiet fresh runs and triggers on max_age, new historical event, or >=N new wet live slots",
                        rt_skip["needed"] is False
                        and rt_age["needed"] is True
                        and any("max_age_exceeded" in r for r in rt_age["reasons"])
                        and rt_hist["needed"] is True
                        and "new_historical_events:1" in rt_hist["reasons"]
                        and rt_wet["needed"] is True
                        and any("new_wet_samples:" in r for r in rt_wet["reasons"]),
                        str({"skip": rt_skip, "age": rt_age["reasons"], "hist": rt_hist["reasons"], "wet": rt_wet["reasons"]}),
                    )
                finally:
                    tw.cfg.RETRAIN_MIN_NEW_WET_SAMPLES = old_min_wet
                    tw.cfg.RETRAIN_MAX_DAYS = old_max_days
                    tw.cfg.RETRAIN_TRIGGER_MODE = old_trig_mode

            daily_ps1_23 = (TRAINER_SRC / "run_daily_training.ps1").read_text(encoding="utf-8")
            idx_chk = daily_ps1_23.find("--check-retrain-needed")
            idx_unscheduled_unload = daily_ps1_23.find("if (-not (Test-WeatherMlLmStudioScheduleEnabled))")
            idx_scheduled_unload = daily_ps1_23.find("unloading models immediately after taking the training lock")
            idx_lock = daily_ps1_23.find("[System.IO.FileMode]::CreateNew")
            try_body = daily_ps1_23.split("\ntry {", 1)[1].split("\n} finally {", 1)[0] if "\ntry {" in daily_ps1_23 else ""
            has_return_in_try = any(ln.strip().startswith("return") for ln in try_body.splitlines())
            check(
                "Wave 2b R6 run_daily_training.ps1 runs --check-retrain-needed before LM Studio unload with zero early returns inside try",
                idx_chk > 0
                and idx_unscheduled_unload > idx_chk
                and idx_lock < idx_scheduled_unload < idx_chk
                and "[switch]$ForceRetrain" in daily_ps1_23
                and "[switch]$EvalConfirmation" in daily_ps1_23
                and not has_return_in_try,
                f"idx_chk={idx_chk} idx_unscheduled_unload={idx_unscheduled_unload} idx_scheduled_unload={idx_scheduled_unload} has_return_in_try={has_return_in_try}",
            )
        finally:
            tw.FRAME_CACHE = old_fc_23

        # 24. Wave 2c (#7 R8 GOES geostationary alignment LUT -> #6 R9 core-preserving MRMS pooling -> #5 Two-Track Stage 2 U-Net)
        check(
            "Wave 2c/3 GOES cache prefix bumped to >= v3_",
            tw.GOES_CACHE_PREFIX.startswith(("v3_", "v4_")),
            tw.GOES_CACHE_PREFIX,
        )
        check("Wave 2c R9 radar cache prefix bumped to v7_", tw.RADAR_CACHE_PREFIX.startswith("v7_"), tw.RADAR_CACHE_PREFIX)

        # 24a. Geostationary ABI fixed-grid alignment vs naive rectangular resize on an off-nadir convective cloud top
        import goes_align as tga

        off_lat_min, off_lat_max = 36.0, 40.0
        off_lon_min, off_lon_max = -92.0, -86.0
        off_h, off_w = 120, 180
        # Build synthetic ABI fixed-grid crop covering the curved off-nadir domain perimeter
        per_lats = np.concatenate([
            np.linspace(off_lat_min, off_lat_max, 25),
            np.linspace(off_lat_min, off_lat_max, 25),
            np.full(25, off_lat_min),
            np.full(25, off_lat_max),
        ])
        per_lons = np.concatenate([
            np.full(25, off_lon_min),
            np.full(25, off_lon_max),
            np.linspace(off_lon_min, off_lon_max, 25),
            np.linspace(off_lon_min, off_lon_max, 25),
        ])
        px_b, py_b = tga.latlon_to_abi_xy_arrays(per_lats, per_lons, tga.DEFAULT_GOES_EAST_PROJ_ATTRS)
        abi_y = np.linspace(float(py_b.max()) + 1.5e-4, float(py_b.min()) - 1.5e-4, 96, dtype=np.float32)  # N -> S descending
        abi_x = np.linspace(float(px_b.min()) - 1.5e-4, float(px_b.max()) + 1.5e-4, 140, dtype=np.float32)  # W -> E ascending
        storm_lat, storm_lon = 38.7, -87.4
        sx_rad, sy_rad = tga.latlon_to_abi_xy(storm_lat, storm_lon, tga.DEFAULT_GOES_EAST_PROJ_ATTRS)
        xx_abi, yy_abi = np.meshgrid(abi_x, abi_y)
        dist2_rad = ((xx_abi - sx_rad) / 2.2e-4) ** 2 + ((yy_abi - sy_rad) / 2.2e-4) ** 2
        cold_cloud = (290.0 - 85.0 * np.exp(-0.5 * dist2_rad)).astype(np.float32)
        synth_7b = np.repeat(cold_cloud[None, :, :], 7, axis=0)

        tgt_lats_off, tgt_lons_off = tga.target_latlon_axes(
            off_h, off_w, 401, 601, off_lat_max, off_lon_min, 0.01
        )
        lut_off = tga.build_goes_alignment_lut(
            abi_x,
            abi_y,
            tgt_lats_off,
            tgt_lons_off,
            tga.DEFAULT_GOES_EAST_PROJ_ATTRS,
        )
        aligned_7b = lut_off.resample(synth_7b)
        exp_row = int(np.argmin(np.abs(tgt_lats_off - storm_lat)))
        exp_col = int(np.argmin(np.abs(tgt_lons_off - storm_lon)))
        lut_min_rc = np.unravel_index(int(np.argmin(aligned_7b[4])), (off_h, off_w))
        lut_err_px = math.hypot(lut_min_rc[0] - exp_row, lut_min_rc[1] - exp_col)
        try:
            import torch as _th_24a
            import torch.nn.functional as _F_24a
            naive_2d = _F_24a.interpolate(
                _th_24a.from_numpy(cold_cloud[None, None]),
                size=(off_h, off_w),
                mode="bilinear",
                align_corners=False,
            ).numpy()[0, 0]
            naive_min_rc = np.unravel_index(int(np.argmin(naive_2d)), (off_h, off_w))
            naive_err_px = math.hypot(naive_min_rc[0] - exp_row, naive_min_rc[1] - exp_col)
        except ImportError:
            naive_err_px = 99.0
        check(
            "Wave 2c R8 GoesAlignmentLUT co-registers off-nadir ABI cloud top within <=1.5 px of true (lat, lon) vs shifted naive box resize",
            aligned_7b.shape == (7, off_h, off_w)
            and bool(np.isfinite(aligned_7b).all())
            and lut_err_px <= 1.5
            and lut_err_px < naive_err_px,
            f"lut_err_px={lut_err_px:.2f} naive_err_px={naive_err_px:.2f} exp=({exp_row},{exp_col}) lut={lut_min_rc}",
        )

        # Verify legacy (x/y without proj_attrs), proj_attrs JSON, and synthetic (bands-only) GOES .npz loading + box co-registration
        gp_boxes = tw.goes_pixel_boxes()
        r_box_slices, _r_rings = tw._radar_geometry_masks()
        r0_b, r1_b, c0_b, c1_b = gp_boxes["site"]
        rs_rad, cs_rad, _ = r_box_slices["site"]
        check(
            "Wave 2c R8 goes_pixel_boxes co-registers pixel-for-pixel with resized radar site_box_slices",
            all(
                gp_boxes[k] == (int(r_box_slices[k][0].start or 0), int(r_box_slices[k][0].stop or 0), int(r_box_slices[k][1].start or 0), int(r_box_slices[k][1].stop or 0))
                for k in tw.GOES_BOX_NAMES
            ),
            f"goes_site={(r0_b, r1_b, c0_b, c1_b)} radar_site={(rs_rad, cs_rad)}",
        )

        # 24b. Core-preserving MRMS 2D block max & linear-Z pooling vs peak-erasing bilinear dBZ resize
        fine_h, fine_w = tw.OUT_H * 2, tw.OUT_W * 2
        fine_refl = np.zeros((fine_h, fine_w), dtype=np.float32)
        core_r, core_c = fine_h // 2, fine_w // 2
        fine_refl[core_r, core_c] = 54.0  # 1-km severe convective core inside clear air
        fine_refl[:4, :4] = np.nan        # uncovered corner stays NaN
        pooled_max = tw.pool_radar_to_grid(fine_refl, (tw.OUT_H, tw.OUT_W), mode="max")
        pooled_linz = tw.pool_radar_to_grid(fine_refl, (tw.OUT_H, tw.OUT_W), mode="linear_z_mean")
        pooled_mean = tw.pool_radar_to_grid(fine_refl, (tw.OUT_H, tw.OUT_W), mode="mean")
        check(
            "Wave 2c R9 pool_radar_to_grid(mode='max') preserves 54 dBZ 1-pixel storm core (and NaN hole) where linear dBZ pooling drops to 13.5 dBZ",
            pooled_max.shape == (tw.OUT_H, tw.OUT_W)
            and abs(float(np.nanmax(pooled_max)) - 54.0) < 1e-4
            and float(np.nanmax(pooled_linz)) > 47.0
            and abs(float(np.nanmax(pooled_mean)) - 13.5) < 1e-4
            and bool(np.isnan(pooled_max[0, 0])),
            f"max={float(np.nanmax(pooled_max)):.2f} linz={float(np.nanmax(pooled_linz)):.2f} mean={float(np.nanmax(pooled_mean)):.2f}",
        )

        # 24c. Two-Track Stage 2 U-Net: 7-ch offline/online shapes, Soft-FSS multi-task loss gradients, picklable online dataset,
        #      independent Track B promotion, and automatic online->offline CPU live fallback
        try:
            import pickle
            import lightgbm as lgb
            import pandas as pd
            import torch

            old_fc_24 = tw.FRAME_CACHE
            try:
                w2c_dir = tdir / "wave2c_tests"
                tw.FRAME_CACHE = w2c_dir / "fcache"

                # Test cached_goes on proj_attrs + legacy x/y + synthetic bands-only .npz files
                px_dom, py_dom = tga.latlon_to_abi_xy_arrays(
                    np.array([cfg.LAT_MIN, cfg.LAT_MAX, cfg.LAT_MIN, cfg.LAT_MAX]),
                    np.array([cfg.LON_MIN, cfg.LON_MIN, cfg.LON_MAX, cfg.LON_MAX]),
                    tga.DEFAULT_GOES_EAST_PROJ_ATTRS,
                )
                gx_axis = np.linspace(float(px_dom.min()) - 5e-4, float(px_dom.max()) + 5e-4, 28, dtype=np.float32)
                gy_axis = np.linspace(float(py_dom.max()) + 5e-4, float(py_dom.min()) - 5e-4, 22, dtype=np.float32)
                gb_raw = np.full((7, 22, 28), 242.5, dtype=np.float16)
                gb_raw[0] = np.float16(0.35)
                g_with_proj = w2c_dir / "g_proj.npz"
                g_legacy_xy = w2c_dir / "g_legacy_xy.npz"
                g_synth_only = w2c_dir / "g_synth.npz"
                w2c_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    g_with_proj,
                    bands=gb_raw,
                    x=gx_axis,
                    y=gy_axis,
                    proj_attrs=json.dumps(tga.DEFAULT_GOES_EAST_PROJ_ATTRS),
                )
                np.savez_compressed(g_legacy_xy, bands=gb_raw, x=gx_axis, y=gy_axis)
                np.savez_compressed(g_synth_only, bands=gb_raw)
                cg_proj = tw.cached_goes(g_with_proj)
                cg_leg = tw.cached_goes(g_legacy_xy)
                cg_syn = tw.cached_goes(g_synth_only)
                check(
                    "Wave 2c R8 cached_goes aligns proj_attrs and legacy x/y GOES crops identically and falls back cleanly on synthetic x/y-less crops",
                    cg_proj.shape == (7, tw.OUT_H, tw.OUT_W)
                    and bool(np.allclose(cg_proj, cg_leg, atol=1e-2))
                    and cg_syn.shape == (7, tw.OUT_H, tw.OUT_W)
                    and bool(np.isfinite(cg_proj).all()),
                    f"shapes={(cg_proj.shape, cg_leg.shape, cg_syn.shape)}",
                )

                # Test cached_radar core preservation on fine MRMS .npz
                mrms_fine_npz = w2c_dir / "mrms_fine.npz"
                np.savez_compressed(
                    mrms_fine_npz,
                    reflectivity=fine_refl.astype(np.float16),
                    precip_rate=np.full((fine_h, fine_w), 4.0, dtype=np.float16),
                    missing=np.array([], dtype=str),
                )
                cr_fine = tw.cached_radar(mrms_fine_npz, "mrms")
                prate_fine_mean = float(np.nanmean(cr_fine["prate"].astype(np.float32)))
                check(
                    "Wave 2c R9 cached_radar preserves 54 dBZ convective core on downsampled grid via block-max pooling",
                    abs(float(np.nanmax(cr_fine["refl"])) - 54.0) < 0.1
                    and abs(prate_fine_mean - 4.0) < 0.1,
                    f"refl_max={float(np.nanmax(cr_fine['refl'])):.2f} prate_mean={prate_fine_mean:.2f}",
                )

                # U-Net shapes + multi-task Soft-FSS loss gradients on active storm AND dry clear-air batches
                UNetCls = tw.build_unet()
                u_leg = UNetCls()
                u_off = UNetCls(cin=tw.STAGE2_OFFLINE_CIN, cout=len(tw.STAGE2_ALL_OUT_CH))
                u_on = UNetCls(cin=tw.STAGE2_ONLINE_CIN, cout=len(tw.STAGE2_ALL_OUT_CH))
                xb_off = torch.randn(2, 28, tw.OUT_H, tw.OUT_W)
                xb_on = torch.randn(2, 36, tw.OUT_H, tw.OUT_W)
                anc_b = torch.full((2, 2, tw.OUT_H, tw.OUT_W), 0.30)
                yb_storm = torch.zeros(2, 3, tw.OUT_H, tw.OUT_W)
                yb_storm[:, 0, 40:60, 50:80] = 42.0 / tw.REFL_SCALE
                yb_storm[:, 1, 45:65, 55:85] = 28.0 / tw.REFL_SCALE
                yb_storm[:, 2, 40:60, 50:80] = 0.4
                mb_all = torch.ones(2, 3, tw.OUT_H, tw.OUT_W)
                yb_dry = torch.zeros_like(yb_storm)

                p_off = u_off(xb_off)
                loss_storm = tw.stage2_multitask_loss(p_off, yb_storm, mb_all)
                loss_storm.backward()
                grad_off_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in u_off.parameters())

                p_on = u_on(xb_on)
                loss_dry = tw.stage2_multitask_loss(p_on, yb_dry, mb_all, anchor_refl=anc_b)
                loss_dry.backward()
                grad_on_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in u_on.parameters())
                check(
                    "Wave 2c #5 Two-Track U-Net (cin=28/36, cout=7) and stage2_multitask_loss produce finite gradients on storm and clear-air batches",
                    tuple(u_leg(xb_off).shape) == (2, 3, tw.OUT_H, tw.OUT_W)
                    and tuple(p_off.shape) == (2, 7, tw.OUT_H, tw.OUT_W)
                    and tuple(p_on.shape) == (2, 7, tw.OUT_H, tw.OUT_W)
                    and math.isfinite(float(loss_storm.detach()))
                    and math.isfinite(float(loss_dry.detach()))
                    and grad_off_ok
                    and grad_on_ok,
                    f"loss_storm={float(loss_storm.detach()):.4f} loss_dry={float(loss_dry.detach()):.4f}",
                )

                # Stage2OnlineDataset bounded LRU + Windows spawn pickle safety + live online/offline Stage 2 track selection
                live_24_root = w2c_dir / "live_data"
                t0_24 = dt.datetime(2026, 6, 15, 18, 0)
                day_24 = live_24_root / "live" / "2026" / "06" / "15"
                for k_off in (-30, -20, -10, 0, 30, 60):
                    ts_k = t0_24 + dt.timedelta(minutes=k_off)
                    _write_synth_slot(day_24 / "goes", day_24 / "mrms", ts_k, tw.NLAT, tw.NLON, 36.0, 2.5)
                # Second slot (+120 min) has GOES at -30..0 but NO causal MRMS at t0 or t0-10m -> must trigger offline_satellite fallback!
                t0_norad = t0_24 + dt.timedelta(minutes=120)
                for k_off in (-30, -20, -10, 0):
                    ts_k = t0_norad + dt.timedelta(minutes=k_off)
                    _write_synth_slot(day_24 / "goes", day_24 / "mrms", ts_k, tw.NLAT, tw.NLON, 25.0, 0.0, write_mrms=False)

                g_idx_24, m_idx_24, _, _, _ = inf.index_live(live_24_root, t0_norad + dt.timedelta(minutes=5))
                sample_24 = {
                    "group": "g_on_0",
                    "kind": "live",
                    "t": t0_24,
                    "goes": {o: g_idx_24[t0_24 + dt.timedelta(minutes=o)] for o in tw.HIST_OFFSETS},
                    "radar": {o: m_idx_24.get(t0_24 + dt.timedelta(minutes=o)) for o in (-30, -20, -10, 0, 30, 60)},
                    "radar_src": "mrms",
                }
                gm_z = np.zeros(7, dtype=np.float32)
                gs_o = np.ones(7, dtype=np.float32)
                ds_on = tw.Stage2OnlineDataset([sample_24, sample_24], None, None, gm_z, gs_o, max_cached_contexts=1)
                x_i0, anc_i0, y_i0, m_i0 = ds_on[0]
                _ = ds_on[1]
                ds_unpickled = pickle.loads(pickle.dumps(ds_on))
                x_up, anc_up, _, _ = ds_unpickled[0]
                check(
                    "Wave 2c #5 Stage2OnlineDataset builds 36-ch inputs + 2-ch advection anchors, bounds fp16 LRU, and unpickles cleanly",
                    tuple(x_i0.shape) == (36, tw.OUT_H, tw.OUT_W)
                    and tuple(anc_i0.shape) == (2, tw.OUT_H, tw.OUT_W)
                    and tuple(y_i0.shape) == (3, tw.OUT_H, tw.OUT_W)
                    and tuple(m_i0.shape) == (3, tw.OUT_H, tw.OUT_W)
                    and len(ds_on._ctx_lru) == 1
                    and len(ds_unpickled._ctx_lru) == 1
                    and bool(torch.allclose(x_i0, x_up, atol=1e-2))
                    and bool(torch.allclose(anc_i0, anc_up, atol=1e-2)),
                    f"x_shape={tuple(x_i0.shape)} anc_shape={tuple(anc_i0.shape)}",
                )

                # Independent Track B promotion + live online->offline serving test
                ckpt_24 = w2c_dir / "ckpts"
                fcols_24 = list(tw.STAGE1_FEATURE_COLUMNS)
                dfcols_24 = list(tw.STAGE1_DIRECT_FEATURE_COLUMNS)
                rng_24 = np.random.default_rng(24)
                X_24 = pd.DataFrame(rng_24.normal(0.0, 1.0, size=(24, len(fcols_24))), columns=fcols_24)

                def _make_2track_run(rid_s: str, *, s1_delta: float, off_dbz: float, on_res_dbz: float):
                    rdir = ckpt_24 / "runs" / rid_s
                    s1d = rdir / "stage1_lgbm"
                    s2d = rdir / "stage2_unet"
                    s1d.mkdir(parents=True, exist_ok=True)
                    s2d.mkdir(parents=True, exist_ok=True)
                    for tgt_k in tw.STAGE1_TARGETS:
                        reg_m = lgb.LGBMRegressor(n_estimators=3, num_leaves=3, min_child_samples=3, random_state=7, verbose=-1)
                        reg_m.fit(X_24, np.full(24, s1_delta) + rng_24.normal(0.0, 0.01, size=24))
                        tw.atomic_lgb_save(reg_m.booster_, s1d / f"{tgt_k}.txt")
                        dreg_m = lgb.LGBMRegressor(n_estimators=3, num_leaves=3, min_child_samples=3, random_state=7, verbose=-1)
                        dreg_m.fit(X_24[dfcols_24], np.full(24, 18.0 + s1_delta) + rng_24.normal(0.0, 0.01, size=24))
                        tw.atomic_lgb_save(dreg_m.booster_, s1d / f"direct_{tgt_k}.txt")
                    y_bin_24 = np.array([1] * 20 + [0] * 4)
                    for pname_k in ("prob_refl20_25km_30", "prob_refl20_25km_60", "prob_refl20_30", "prob_refl20_60"):
                        clf_m = lgb.LGBMClassifier(n_estimators=2, num_leaves=2, min_child_samples=30, random_state=7, verbose=-1)
                        clf_m.fit(X_24, y_bin_24)
                        tw.atomic_lgb_save(clf_m.booster_, s1d / f"{pname_k}.txt")
                    tw.atomic_write_json(s1d / "feature_columns.json", fcols_24)
                    tw.atomic_write_json(s1d / "direct_feature_columns.json", dfcols_24)
                    tw.atomic_write_json(
                        s1d / "schema_meta.json",
                        {
                            "schema_version": 3,
                            "schema_hash": tw.stage1_schema_hash(fcols_24),
                            "target_mode": "advection_residual",
                            "clip_min_zero": True,
                            "refl_max_clip": tw.REFL_MAX_CLIP,
                            "direct_feature_columns": dfcols_24,
                        },
                    )
                    m_off = UNetCls(cin=28, cout=7)
                    for p in m_off.parameters():
                        p.data.zero_()
                    m_off.out.bias.data[0] = float(off_dbz / tw.REFL_SCALE)
                    m_off.out.bias.data[1] = float(off_dbz / tw.REFL_SCALE)
                    m_off.out.bias.data[3:] = -1.0
                    tw.atomic_torch_save(
                        {
                            "model": m_off.state_dict(),
                            "epoch": 1,
                            "track": "offline_satellite",
                            "target_mode": "direct",
                            "in_channels": 28,
                            "out_channels": list(tw.STAGE2_ALL_OUT_CH),
                            "g_mean": gm_z,
                            "g_std": gs_o,
                            "refl_scale": tw.REFL_SCALE,
                            "prate_scale": tw.PRATE_SCALE,
                            "run_id": rid_s,
                        },
                        s2d / "best.pt",
                    )
                    m_on = UNetCls(cin=36, cout=7)
                    for p in m_on.parameters():
                        p.data.zero_()
                    m_on.out.bias.data[0] = float(on_res_dbz / tw.REFL_SCALE)
                    m_on.out.bias.data[1] = float(on_res_dbz / tw.REFL_SCALE)
                    m_on.out.bias.data[3:] = 1.5
                    tw.atomic_torch_save(
                        {
                            "model": m_on.state_dict(),
                            "epoch": 1,
                            "track": "online_radar_residual",
                            "target_mode": "advection_residual",
                            "in_channels": 36,
                            "out_channels": list(tw.STAGE2_ALL_OUT_CH),
                            "g_mean": gm_z,
                            "g_std": gs_o,
                            "refl_scale": tw.REFL_SCALE,
                            "prate_scale": tw.PRATE_SCALE,
                            "run_id": rid_s,
                        },
                        s2d / "best_online.pt",
                    )
                    return rdir, tw.load_stage1_bundle(s1d), m_off, m_on

                # Build 4 evaluation groups with target refl = 36 dBZ, persistence/advection = 36 dBZ (since synthetic storm is stationary 36 dBZ)
                # For clean baseline difference, evaluate on 4 groups where t0=20 dBZ, adv=19 dBZ, target=26 dBZ
                g_names_24 = [f"g24_{gi}" for gi in range(4)]
                g_arr_24 = {g_synth_only: cg_syn}
                r0_24 = {
                    "refl": np.full((tw.OUT_H, tw.OUT_W), 20.0, dtype=np.float32),
                    "prate": np.ones((tw.OUT_H, tw.OUT_W), dtype=np.float32),
                    "site_refl_max": 20.0,
                    "site_refl_valid": 1.0,
                    "site_prate_max": 1.0,
                }
                rt_24 = {
                    "refl": np.full((tw.OUT_H, tw.OUT_W), 26.0, dtype=np.float32),
                    "prate": np.full((tw.OUT_H, tw.OUT_W), 2.0, dtype=np.float32),
                    "site_refl_max": 26.0,
                    "site_refl_valid": 1.0,
                    "site_prate_max": 2.0,
                }
                p_r0_24 = w2c_dir / "r0_24.npz"
                p_rt_24 = w2c_dir / "rt_24.npz"
                r_arr_24 = {(p_r0_24, "mrms"): r0_24, (p_rt_24, "mrms"): rt_24}
                eval_s_24 = []
                rows_24 = []
                for gi, gn in enumerate(g_names_24):
                    for si in range(3):
                        eval_s_24.append(
                            {
                                "group": gn,
                                "kind": "historical",
                                "t": dt.datetime(2026, 6, 1 + gi, 12, 10 * si),
                                "goes": {o: g_synth_only for o in tw.HIST_OFFSETS},
                                "radar": {0: p_r0_24, 30: p_rt_24, 60: p_rt_24},
                                "radar_src": "mrms",
                            }
                        )
                        rw = {c: 0.0 for c in fcols_24}
                        rw["group"] = gn
                        rw["_radar_avail"] = 1.0
                        rw["_advect_avail"] = 1.0
                        rw["radar_site_refl_max"] = 20.0
                        rw["radar_site_25km_refl_max"] = 20.0
                        rw["radar_site_prate_max"] = 1.0
                        rw["radar_advect_site_refl_30"] = 19.0
                        rw["radar_advect_site_refl_60"] = 19.0
                        rw["radar_advect_site_25km_refl_30"] = 19.0
                        rw["radar_advect_site_25km_refl_60"] = 19.0
                        rw["radar_advect_site_prate_30"] = 1.0
                        rw["radar_advect_site_prate_60"] = 1.0
                        rw["y_refl_30"] = 26.0
                        rw["y_refl_60"] = 26.0
                        rw["y_refl_25km_30"] = 26.0
                        rw["y_refl_25km_60"] = 26.0
                        rw["y_prate_30"] = 2.0
                        rw["y_prate_60"] = 2.0
                        rows_24.append(rw)
                df_eval_24 = pd.DataFrame(rows_24)
                sp_24 = {"train_groups": ["tr24"], "val_groups": ["va24"], "benchmark_groups": g_names_24}

                # Incumbent run 1: Stage 1 good (delta=+5.5 -> 24.5 vs 26), Offline S2 good (24.0 vs 26), Online S2 mediocre (residual +1.0 -> 21.0 vs 26, err=5.0)
                rdir_1, _b1, _moff1, _mon1 = _make_2track_run("20260701_050000", s1_delta=5.5, off_dbz=24.0, on_res_dbz=1.0)
                tw.promote_staged_run(
                    "20260701_050000",
                    rdir_1,
                    None,
                    promote_stage1=True,
                    promote_stage2=True,
                    promote_stage2_online=True,
                    active_before=tw.resolve_active_checkpoints(ckpt_24),
                    split_info=sp_24,
                    summary_obj={"run_id": "20260701_050000", "is_active_production": True},
                    ckpt_root=ckpt_24,
                )

                # Candidate run 2: Stage 1 regresses (delta=+0.5), Offline S2 regresses (19.0), Online S2 improves sharply (residual +5.5 -> 25.5 vs 26, err=0.5)!
                rdir_2, b2, moff2, mon2 = _make_2track_run("20260702_050000", s1_delta=0.5, off_dbz=19.0, on_res_dbz=5.5)
                ev_off2, _ = tw.evaluate_stage2_model(
                    moff2, eval_s_24, g_arr_24, r_arr_24, gm_z, gs_o, device=torch.device("cpu"), online_track=False, target_mode="direct"
                )
                ev_on2, _ = tw.evaluate_stage2_model(
                    mon2, eval_s_24, g_arr_24, r_arr_24, gm_z, gs_o, device=torch.device("cpu"), online_track=True, target_mode="advection_residual"
                )
                act_24 = tw.resolve_active_checkpoints(ckpt_24)
                dec_s2on = tw.decide_promotion(
                    smoke=False,
                    no_promote=False,
                    force_promote=False,
                    cand_s1_bundle=b2,
                    cand_s2_metrics=ev_off2,
                    eval_df=df_eval_24,
                    eval_samples=eval_s_24,
                    goes_arr=g_arr_24,
                    radar_arr=r_arr_24,
                    device=torch.device("cpu"),
                    workers=0,
                    active_info=act_24,
                    eval_groups=g_names_24,
                    eval_split="benchmark",
                    cand_s2_online_metrics=ev_on2,
                    eval_online_samples=eval_s_24,
                )
                check(
                    "Wave 2c #5 decide_promotion promotes stage2_online independently while holding Stage 1 and Offline Stage 2 incumbents",
                    dec_s2on["promoted"] is True
                    and dec_s2on["stage1_promoted"] is False
                    and dec_s2on["stage2_promoted"] is False
                    and dec_s2on["stage2_online_promoted"] is True
                    and "partial_promotion:stage2_online_only" in dec_s2on["reason"],
                    str(dec_s2on),
                )
                tw.promote_staged_run(
                    "20260702_050000",
                    rdir_2,
                    act_24.get("run_id"),
                    promote_stage1=False,
                    promote_stage2=False,
                    promote_stage2_online=True,
                    active_before=act_24,
                    split_info=sp_24,
                    summary_obj={"run_id": "20260702_050000", "is_active_production": True},
                    ckpt_root=ckpt_24,
                )
                models_24 = inf.Models(ckpt_24)
                old_preds_24 = inf.PREDS
                try:
                    inf.PREDS = w2c_dir / "live_preds"
                    surf_empty = tw.load_surface([])
                    loc_empty = tw.load_local([])
                    fc_online = inf.forecast_slot(
                        t0_24, g_idx_24, m_idx_24, surf_empty, loc_empty, models_24, "realtime", issued_now=t0_24 + dt.timedelta(minutes=2)
                    )
                    fc_offline = inf.forecast_slot(
                        t0_norad, g_idx_24, m_idx_24, surf_empty, loc_empty, models_24, "realtime", issued_now=t0_norad + dt.timedelta(minutes=2)
                    )
                finally:
                    inf.PREDS = old_preds_24
                with np.load(w2c_dir / "live_preds" / f"{t0_24:%Y%m%d_%H%M}.npz") as zp_on:
                    npz_track_on = str(zp_on["stage2_track"])
                    has_prob35_grid = "prob_refl35_p30" in zp_on.files and zp_on["prob_refl35_p30"].shape == (tw.OUT_H, tw.OUT_W)
                check(
                    "Wave 2c #5 infer_live serves online_radar_residual when causal radar is valid and automatically falls back to offline_satellite during radar outage",
                    "s2on:20260702_050000" in str(models_24.meta.get("model_version"))
                    and models_24.meta.get("stage2_experimental") is False
                    and fc_online is not None
                    and (fc_online["stage2"].get("track") == "online_radar_residual")
                    and (fc_online["stage2"].get("experimental") is False)
                    and len(fc_online["stage2"].get("exceedance_probs") or {}) == 4
                    and npz_track_on == "online_radar_residual"
                    and has_prob35_grid
                    and fc_offline is not None
                    and (fc_offline["stage2"].get("track") == "offline_satellite")
                    and (fc_offline["stage2"].get("fallback_reason") == "no_valid_causal_radar")
                    and (fc_offline["stage2"].get("experimental") is True),
                    str({"mv": models_24.meta.get("model_version"), "on": fc_online and fc_online["stage2"], "off": fc_offline and fc_offline["stage2"]}),
                )
            finally:
                tw.FRAME_CACHE = old_fc_24
        except ImportError as exc:
            skip("Wave 2c #5 Two-Track Stage 2 unit tests", f"missing optional ML package: {exc.name}")

        # 24d. Track B must beat both advection and persistence (no added margin) on bootstrap and steady state
        try:
            import pandas as pd
            import torch

            tb_dir = tdir / "track_b_gate"
            tb_dir.mkdir(parents=True, exist_ok=True)
            tb_groups = [f"g_tb_{i}" for i in range(4)]
            g_tb = tb_dir / "goes.npz"
            r0_tb = tb_dir / "r0.npz"
            rt_tb = tb_dir / "rt.npz"
            goes_tb = {g_tb: np.full((7, tw.OUT_H, tw.OUT_W), 270.0, dtype=np.float32)}
            r0_ok = {
                "refl": np.full((tw.OUT_H, tw.OUT_W), 20.0, dtype=np.float32),
                "prate": np.ones((tw.OUT_H, tw.OUT_W), dtype=np.float32),
                "site_refl_max": 20.0,
                "site_refl_valid": 1.0,
                "site_prate_max": 1.0,
            }
            rt_ok = {
                "refl": np.full((tw.OUT_H, tw.OUT_W), 26.0, dtype=np.float32),
                "prate": np.ones((tw.OUT_H, tw.OUT_W), dtype=np.float32),
                "site_refl_max": 26.0,
                "site_refl_valid": 1.0,
                "site_prate_max": 1.0,
            }
            radar_tb = {(r0_tb, "mrms"): r0_ok, (rt_tb, "mrms"): rt_ok}
            samples_tb = []
            rows_tb = []
            for i, gn in enumerate(tb_groups):
                samples_tb.append(
                    {
                        "group": gn,
                        "kind": "historical",
                        "t": dt.datetime(2026, 6, 1 + i, 12, 0),
                        "radar_src": "mrms",
                        "goes": {o: g_tb for o in tw.HIST_OFFSETS},
                        "radar": {0: r0_tb, 30: rt_tb, 60: rt_tb},
                    }
                )
                rows_tb.append(
                    {
                        "group": gn,
                        "radar_site_max_t0": 20.0,
                        "goes_c13_site_t0": 270.0,
                        "y_refl_30": 26.0,
                        "y_refl_60": 26.0,
                    }
                )
            df_tb = pd.DataFrame(rows_tb)

            def _tb_radar_of(s, lead):
                p = s["radar"].get(lead)
                r = radar_tb.get((p, s["radar_src"])) if p is not None else None
                return r if tw.is_site_radar_valid(r) else None

            persist_tb = (tw.stage2_persistence_baselines(samples_tb, _tb_radar_of).get("persistence_baseline_refl_p30") or {}).get("rmse")
            advect_tb = (tw.stage2_advection_baselines(samples_tb, _tb_radar_of).get("advection_baseline_refl_p30") or {}).get("rmse")
            check(
                "Track B gate fixtures produce finite advection and persistence RMSE",
                persist_tb is not None
                and advect_tb is not None
                and math.isfinite(float(persist_tb))
                and math.isfinite(float(advect_tb)),
                f"persist={persist_tb} advect={advect_tb}",
            )
            min_tb = min(float(persist_tb), float(advect_tb))
            old_limit_tb = min(
                tw.STAGE2_BOOTSTRAP_MAX_RMSE,
                max(float(persist_tb), float(advect_tb)) * tw.STAGE2_BOOTSTRAP_PERSIST_FACTOR + tw.STAGE2_BOOTSTRAP_PERSIST_MARGIN,
            )
            worse_tb = min_tb + 0.25
            better_tb = min_tb - 0.50
            check(
                "Track B negative fixture is worse than both baselines but inside the old loose Track A ceiling",
                worse_tb > min_tb and worse_tb <= old_limit_tb,
                f"worse={worse_tb} min={min_tb} old_limit={old_limit_tb}",
            )

            class _ZeroBoosterTb:
                def predict(self, x):
                    return np.zeros(len(x), dtype=float)

            fake_s1_tb = {
                "models": {"y_refl_30": _ZeroBoosterTb(), "y_refl_60": _ZeroBoosterTb()},
                "direct_models": {"y_refl_30": _ZeroBoosterTb(), "y_refl_60": _ZeroBoosterTb()},
                "feat_cols": ["radar_site_max_t0"],
                "direct_feat_cols": ["goes_c13_site_t0"],
                "target_mode": "residual",
                "prob_models": {},
                "prob_calibrators": {},
                "prob_thresholds": {},
            }
            inc_s1_tb = tb_dir / "inc_s1"
            inc_s1_tb.mkdir(parents=True, exist_ok=True)
            inc_s2_tb = tb_dir / "inc_s2.pt"
            inc_s2_tb.write_bytes(b"placeholder-legacy-pt")
            legacy_tb = {
                "source": "legacy",
                "run_id": None,
                "has_split_provenance": False,
                "train_groups": [],
                "val_groups": [],
                "benchmark_groups": [],
                "stage1_dir": inc_s1_tb,
                "stage2_best": inc_s2_tb,
            }

            def _decide_tb(cand_rmse, active, samples=None, radar=None, df=None):
                return tw.decide_promotion(
                    smoke=False,
                    no_promote=False,
                    force_promote=False,
                    cand_s1_bundle=fake_s1_tb,
                    cand_s2_metrics={"finite": True, "refl_p30": {"rmse": 4.0}},
                    eval_df=df if df is not None else df_tb,
                    eval_samples=samples if samples is not None else samples_tb,
                    goes_arr=goes_tb,
                    radar_arr=radar if radar is not None else radar_tb,
                    device=torch.device("cpu"),
                    workers=0,
                    active_info=active,
                    eval_groups=tb_groups,
                    eval_split="benchmark",
                    cand_s2_online_metrics={"finite": True, "refl_p30": {"rmse": float(cand_rmse)}},
                    eval_online_samples=samples if samples is not None else samples_tb,
                )

            boot_worse = _decide_tb(worse_tb, legacy_tb)
            check(
                "Track B bootstrap rejects RMSE worse than advection/persistence even inside the old loose ceiling",
                boot_worse.get("stage2_online_bootstrap_trigger") == "initial_stage2_online_bootstrap"
                and boot_worse.get("stage2_online_gate_passed") is False
                and boot_worse.get("stage2_online_promoted") is False
                and any(
                    ("advection" in r) or ("persistence" in r) or ("min(advection, persistence)" in r)
                    for r in (boot_worse.get("stage2_online_rejection_reasons") or [])
                ),
                str(boot_worse),
            )
            boot_better = _decide_tb(better_tb, legacy_tb)
            check(
                "Track B bootstrap accepts RMSE that beats both advection and persistence",
                boot_better.get("stage2_online_bootstrap_trigger") == "initial_stage2_online_bootstrap"
                and boot_better.get("stage2_online_gate_passed") is True
                and boot_better.get("stage2_online_rejection_reasons") == [],
                str(boot_better),
            )

            r0_bad = {"refl": np.full((tw.OUT_H, tw.OUT_W), np.nan, dtype=np.float32), "site_refl_max": float("nan"), "site_refl_valid": 0.0}
            radar_bad = {(r0_tb, "mrms"): r0_bad, (rt_tb, "mrms"): r0_bad}
            boot_miss = tw.decide_promotion(
                smoke=False,
                no_promote=False,
                force_promote=False,
                cand_s1_bundle=fake_s1_tb,
                cand_s2_metrics={"finite": True, "refl_p30": {"rmse": 4.0}},
                eval_df=df_tb,
                eval_samples=samples_tb,
                goes_arr=goes_tb,
                radar_arr=radar_bad,
                device=torch.device("cpu"),
                workers=0,
                active_info=legacy_tb,
                eval_groups=tb_groups,
                eval_split="benchmark",
                cand_s2_online_metrics={"finite": True, "refl_p30": {"rmse": 4.0}},
                eval_online_samples=samples_tb,
            )
            check(
                "Track B bootstrap rejects missing advection/persistence baselines",
                boot_miss.get("stage2_online_gate_passed") is False
                and any("missing_stage2_online_baseline" in r for r in (boot_miss.get("stage2_online_rejection_reasons") or [])),
                str(boot_miss),
            )

            UNetTb = tw.build_unet()
            m_on_tb = UNetTb(cin=tw.STAGE2_ONLINE_CIN, cout=len(tw.STAGE2_ALL_OUT_CH), base=8)
            for p in m_on_tb.parameters():
                p.data.zero_()
            inc_on_tb = tb_dir / "inc_s2_online.pt"
            torch.save(
                {
                    "model": m_on_tb.state_dict(),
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
                inc_on_tb,
            )
            steady_tb = dict(legacy_tb)
            steady_tb.update(
                {
                    "source": "current.json",
                    "run_id": "incumbent_online",
                    "has_split_provenance": True,
                    "stage1_has_split_provenance": True,
                    "stage2_has_split_provenance": True,
                    "stage2_online_has_split_provenance": True,
                    "train_groups": ["tr_tb"],
                    "val_groups": ["va_tb"],
                    "benchmark_groups": tb_groups,
                    "stage1_train_groups": ["tr_tb"],
                    "stage1_val_groups": ["va_tb"],
                    "stage2_train_groups": ["tr_tb"],
                    "stage2_val_groups": ["va_tb"],
                    "stage2_online_train_groups": ["tr_tb"],
                    "stage2_online_val_groups": ["va_tb"],
                    "stage2_online_best": inc_on_tb,
                    "stage2_online_run_id": "incumbent_online",
                }
            )
            steady_worse = _decide_tb(worse_tb, steady_tb)
            check(
                "Track B steady state rejects RMSE worse than advection/persistence even inside the old loose ceiling",
                steady_worse.get("stage2_online_bootstrap_trigger") is None
                and steady_worse.get("stage2_online_gate_passed") is False
                and any(
                    ("advection" in r) or ("persistence" in r) or ("min(advection, persistence)" in r)
                    for r in (steady_worse.get("stage2_online_rejection_reasons") or [])
                )
                and not any("incumbent_stage2_online_unavailable" in r for r in (steady_worse.get("stage2_online_rejection_reasons") or [])),
                str(steady_worse),
            )
            steady_better = _decide_tb(better_tb, steady_tb)
            check(
                "Track B steady state accepts RMSE that beats both baselines and the Track B incumbent",
                steady_better.get("stage2_online_bootstrap_trigger") is None
                and steady_better.get("stage2_online_gate_passed") is True
                and steady_better.get("stage2_online_rejection_reasons") == [],
                str(steady_better),
            )
            steady_miss = tw.decide_promotion(
                smoke=False,
                no_promote=False,
                force_promote=False,
                cand_s1_bundle=fake_s1_tb,
                cand_s2_metrics={"finite": True, "refl_p30": {"rmse": 4.0}},
                eval_df=df_tb,
                eval_samples=samples_tb,
                goes_arr=goes_tb,
                radar_arr=radar_bad,
                device=torch.device("cpu"),
                workers=0,
                active_info=steady_tb,
                eval_groups=tb_groups,
                eval_split="benchmark",
                cand_s2_online_metrics={"finite": True, "refl_p30": {"rmse": 4.0}},
                eval_online_samples=samples_tb,
            )
            check(
                "Track B steady state rejects missing advection/persistence baselines",
                steady_miss.get("stage2_online_gate_passed") is False
                and any("missing_stage2_online_baseline" in r for r in (steady_miss.get("stage2_online_rejection_reasons") or [])),
                str(steady_miss),
            )
            infer_src = Path(inf.__file__).read_text(encoding="utf-8")
            check(
                "infer_live logs a skip reason when Track B is loaded without causal radar or offline Stage 2",
                "stage2_online_loaded_but_no_valid_causal_radar_and_offline_unavailable" in infer_src
                and 's2_out["skip_reason"]' in infer_src,
            )
        except ImportError as exc:
            skip("Track B promotion gate regression tests", f"missing optional ML package: {exc.name}")

        # 25. Wave 3 (R12 modular split + R11 schema_version=2 GOES/DQF, radar domain guard, NEXRAD causal/QC/hash, by_radar_source, & JSONL rotation)
        import wm_data as wmd
        import wm_features as wmf
        import wm_stage1 as wms1
        import wm_stage2 as wms2
        import wm_promote as wmp

        tw_lines_n = len((TRAINER_SRC / "train_weather.py").read_text(encoding="utf-8").splitlines())
        old_fc_25 = tw.FRAME_CACHE
        try:
            w3_dir = tdir / "wave3_tests"
            tw.FRAME_CACHE = w3_dir / "fcache"
            redir_key, _ = wmd.goes_cache_key_for(w3_dir / "dummy.npz", src_size=123)
            check(
                "Wave 3 R12 modular split (wm_data/wm_features/wm_stage1/wm_stage2/wm_promote) preserves train_weather re-exports, 180-col schema hash, and tw.FRAME_CACHE monkeypatch",
                tw_lines_n < 1000
                and tw.STAGE1_FEATURE_COLUMNS is wmf.STAGE1_FEATURE_COLUMNS
                and tw.build_unet is wms2.build_unet
                and tw.decide_promotion is wmp.decide_promotion
                and tw.evaluate_stage1_split is wms1.evaluate_stage1_split
                and tw.stage1_schema_hash(tw.STAGE1_FEATURE_COLUMNS) == "5505ca26d7605e09"
                and str(redir_key).startswith(str(w3_dir / "fcache")),
                f"tw_lines={tw_lines_n} redir={redir_key}",
            )

            # 25b. Trainer schema_version=2 GOES unpacking + DQF>=2 masking + goes_slot HRIT YYYYMMDD_HHMM.npz support
            w3_dir.mkdir(parents=True, exist_ok=True)
            g_v2_path = w3_dir / "20260615_1810.npz"
            pk_25 = np.full((7, 16, 24), 28000, dtype=np.uint16)  # 28000 * 0.005 + 100.0 = 240.0 K
            pk_25[0] = np.uint16(18000)                           # 18000 * 2.136e-5 - 0.05 = ~0.334
            sc_25 = np.array([1.40 / 65534.0, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005], dtype=np.float32)
            off_25 = np.array([-0.05, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float32)
            fv_25 = np.full(7, 65535, dtype=np.uint16)
            dqf_25 = np.zeros((7, 16, 24), dtype=np.uint8)
            dqf_25[:, :8, :12] = 3  # upper-left quadrant invalid DQF -> must become NaN after cached_goes!
            np.savez_compressed(
                g_v2_path,
                schema_version=np.int32(2),
                bands_packed=pk_25,
                band_scales=sc_25,
                band_offsets=off_25,
                band_fill_values=fv_25,
                dqf=dqf_25,
            )
            cg_v2 = tw.cached_goes(g_v2_path)
            check(
                "Wave 3 R11 trainer GOES v4_ cache unpacks schema_version=2 uint16 bands, masks DQF>=2 quadrant to NaN, and parses YYYYMMDD_HHMM.npz HRIT slot names",
                tw.GOES_CACHE_PREFIX.startswith("v4_")
                and tw.goes_slot(g_v2_path.name) == dt.datetime(2026, 6, 15, 18, 10)
                and cg_v2.shape == (7, tw.OUT_H, tw.OUT_W)
                and bool(np.isnan(cg_v2[4, 10, 10]))
                and abs(float(cg_v2[4, -10, -10]) - 240.0) < 0.25,
                f"prefix={tw.GOES_CACHE_PREFIX} ul={cg_v2[4, 10, 10]} lr={cg_v2[4, -10, -10]}",
            )

            # 25c. verify_radar_grid_axes & cached_radar domain mismatch rejection + south-to-north axis flip
            bad_mrms_p = w3_dir / "bad_domain_mrms.npz"
            np.savez_compressed(
                bad_mrms_p,
                lat=np.linspace(cfg.LAT_MAX + 9.0, cfg.LAT_MIN + 9.0, cfg.NLAT, dtype=np.float32),
                lon=np.linspace(cfg.LON_MIN, cfg.LON_MAX, cfg.NLON, dtype=np.float32),
                reflectivity=np.zeros((cfg.NLAT, cfg.NLON), dtype=np.float16),
            )
            domain_rejected = False
            try:
                tw.cached_radar(bad_mrms_p, "mrms")
            except ValueError:
                domain_rejected = True

            li_s, lj_s = tw.site_box_indices()
            refl_ns = np.zeros((cfg.NLAT, cfg.NLON), dtype=np.float32)
            refl_ns[int(li_s[0]), int(lj_s[0])] = 48.0  # placed strictly inside site box (potentially off-center vertically)
            refl_ns[0, 0] = 31.0                        # north-west corner marker
            lat_ns = (cfg.LAT0 - cfg.STEP * np.arange(cfg.NLAT)).astype(np.float32)
            lon_we = (cfg.LON0 + cfg.STEP * np.arange(cfg.NLON)).astype(np.float32)
            p_ns = w3_dir / "mrms_ns.npz"
            p_sn = w3_dir / "mrms_sn.npz"
            np.savez_compressed(p_ns, lat=lat_ns, lon=lon_we, reflectivity=refl_ns.astype(np.float16))
            np.savez_compressed(p_sn, lat=lat_ns[::-1], lon=lon_we, reflectivity=refl_ns[::-1, :].astype(np.float16))
            cr_ns = tw.cached_radar(p_ns, "mrms")
            cr_sn = tw.cached_radar(p_sn, "mrms")
            check(
                "Wave 3 R11 cached_radar rejects mismatched-domain radar .npz and normalizes south-to-north ascending lat identically to north-to-south",
                domain_rejected
                and abs(float(cr_ns["site_refl_max"]) - 48.0) < 0.1
                and abs(float(cr_sn["site_refl_max"]) - 48.0) < 0.1
                and bool(np.allclose(cr_ns["refl"], cr_sn["refl"], equal_nan=True)),
                f"rejected={domain_rejected} ns={cr_ns['site_refl_max']} sn={cr_sn['site_refl_max']}",
            )
        finally:
            tw.FRAME_CACHE = old_fc_25

        # 25d. grid_nexrad causal scan selection, dual-pol RHOHV + isolated-speckle QC, and grid_config_hash stale invalidation
        t_pre = dt.datetime(2019, 5, 10, 11, 57, 30)   # 2.5 min BEFORE 12:00 (strictly causal for 12:00)
        t_post = dt.datetime(2019, 5, 10, 12, 0, 45)   # 45 s AFTER 12:00 (closer in abs distance, but future relative to 12:00!)
        scans_25 = [(t_pre, Path("KXXX20190510_115730_V06")), (t_post, Path("KXXX20190510_120045_V06"))]
        sel_causal = grid.select_scans_by_slot(scans_25, causal=True)
        sel_nearest = grid.select_scans_by_slot(scans_25, causal=False)
        slot_1200 = dt.datetime(2019, 5, 10, 12, 0)
        slot_1210 = dt.datetime(2019, 5, 10, 12, 10)

        ref_gates = np.array([24.0, 52.0, 29.0], dtype=np.float32)
        rho_gates = np.array([0.45, 0.58, 0.96], dtype=np.float32)  # 24 dBZ @ 0.45 -> clutter; 52 dBZ @ 0.58 -> hail bypass; 29 dBZ @ 0.96 -> rain
        keep_g, n_rho_sup = grid.filter_dualpol_gates(ref_gates, rho_gates)
        sp_grid = np.zeros((10, 10), dtype=np.float32)
        sp_grid[2, 2] = 28.0        # isolated 1-gate speckle -> cleared to 0.0
        sp_grid[6:8, 6:8] = 32.0    # contiguous 2x2 storm cell -> preserved!
        desp_grid, n_sp_clr = grid.despeckle_isolated_gates(sp_grid)

        nx_hash = grid.grid_config_hash(causal=True)
        nx_cache_f = tdir / "wave3_tests" / "nexrad_slot.npz"
        np.savez_compressed(nx_cache_f, reflectivity=np.zeros((4, 4), dtype=np.float16))
        fresh_unhashed = grid.nexrad_cache_is_fresh(nx_cache_f, nx_hash)
        np.savez_compressed(nx_cache_f, reflectivity=np.zeros((4, 4), dtype=np.float16), grid_config_hash=np.array(nx_hash))
        fresh_matched = grid.nexrad_cache_is_fresh(nx_cache_f, nx_hash)
        fresh_changed = grid.nexrad_cache_is_fresh(nx_cache_f, grid.grid_config_hash(causal=False))
        check(
            "Wave 3 R11 grid_nexrad enforces causal scan selection (zero lookahead), filters low-RHOHV clutter + isolated speckle while preserving hail cores, and invalidates stale grid_config_hash",
            sel_causal[slot_1200][1] == t_pre
            and sel_causal[slot_1210][1] == t_post
            and sel_nearest[slot_1200][1] == t_post
            and keep_g.tolist() == [False, True, True]
            and n_rho_sup == 1
            and n_sp_clr == 1
            and float(desp_grid[2, 2]) == 0.0
            and abs(float(desp_grid[6, 6]) - 32.0) < 1e-5
            and (not fresh_unhashed)
            and fresh_matched
            and (not fresh_changed),
            f"causal_1200={sel_causal.get(slot_1200)} keep_g={keep_g.tolist()} sp={n_sp_clr}",
        )

        # 25e. evaluate_by_radar_source (mrms vs nexrad_gridded) + infer_live JSONL archive rotation
        try:
            import lightgbm as lgb
            import pandas as pd

            rsrc_dir = tdir / "wave3_tests" / "s1_rsrc"
            rsrc_dir.mkdir(parents=True, exist_ok=True)
            fcols_25 = list(tw.STAGE1_FEATURE_COLUMNS)
            dfcols_25 = list(tw.STAGE1_DIRECT_FEATURE_COLUMNS)
            X_25 = pd.DataFrame(np.zeros((8, len(fcols_25)), dtype=float), columns=fcols_25)
            reg_25 = lgb.LGBMRegressor(n_estimators=2, num_leaves=2, min_child_samples=2, random_state=5, verbose=-1)
            reg_25.fit(X_25, np.array([1.0, 2.0, 1.5, 2.5, 1.0, 2.0, 1.5, 2.5]))
            tw.atomic_lgb_save(reg_25.booster_, rsrc_dir / "y_refl_30.txt")
            tw.atomic_write_json(rsrc_dir / "feature_columns.json", fcols_25)
            tw.atomic_write_json(rsrc_dir / "direct_feature_columns.json", dfcols_25)
            tw.atomic_write_json(
                rsrc_dir / "schema_meta.json",
                {"schema_version": 3, "schema_hash": tw.stage1_schema_hash(fcols_25), "target_mode": "advection_residual"},
            )
            b_25 = tw.load_stage1_bundle(rsrc_dir)
            df_25 = X_25.copy()
            df_25["radar_site_max_t0"] = 18.0
            df_25["radar_advect_site_refl_30"] = 19.0
            df_25["y_refl_30"] = np.array([21.0, 22.0, 20.0, 23.0, 25.0, 24.0, 26.0, 27.0])
            df_25["group"] = ["ev_mrms", "ev_mrms", "ev_mrms", "ev_mrms", "ev_nex", "ev_nex", "ev_nex", "ev_nex"]
            df_25["_radar_src"] = ["mrms"] * 4 + ["nexrad_gridded"] * 4
            by_src_25 = tw.evaluate_by_radar_source(b_25, df_25)
            check(
                "Wave 3 R11 evaluate_by_radar_source breaks out Stage 1 evaluation cleanly across mrms and nexrad_gridded",
                set(by_src_25.keys()) == {"mrms", "nexrad_gridded"}
                and by_src_25["mrms"]["n_rows"] == 4
                and by_src_25["nexrad_gridded"]["n_rows"] == 4
                and by_src_25["nexrad_gridded"]["groups"] == ["ev_nex"]
                and (by_src_25["mrms"]["targets"]["y_refl_30"]["n"] == 4),
                str(list(by_src_25.keys())),
            )
        except ImportError as exc:
            skip("Wave 3 R11 evaluate_by_radar_source test", f"missing optional ML package: {exc.name}")

        rot_dir = tdir / "wave3_tests" / "rot_logs"
        rot_dir.mkdir(parents=True, exist_ok=True)
        rot_file = rot_dir / "inference_scores.jsonl"
        now_rot = dt.datetime(2026, 6, 25, 12, 0, tzinfo=dt.timezone.utc)
        rot_lines = []
        for i in range(60):
            ts_old = dt.datetime(2026, 5, 5, 0, 0, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=10 * i)
            rot_lines.append(json.dumps({"target_utc": ts_old.isoformat(), "seq": i, "pad": "x" * 320}))
        for j in range(160):
            ts_new = now_rot - dt.timedelta(minutes=10 * (160 - j))
            rot_lines.append(json.dumps({"target_utc": ts_new.isoformat(), "seq": 60 + j, "pad": "y" * 320}))
        rot_file.write_text("\n".join(rot_lines) + "\n", encoding="utf-8")
        rot_res1 = inf.rotate_jsonl_if_needed(rot_file, now=now_rot, max_bytes=65536, keep_days=30, min_keep_records=144)
        rot_res2 = inf.rotate_jsonl_if_needed(rot_file, now=now_rot, max_bytes=65536, keep_days=30, min_keep_records=144)
        arch_may = rot_dir / "archive" / "inference_scores_202605.jsonl"
        arch_lines = [ln for ln in (arch_may.read_text(encoding="utf-8").splitlines() if arch_may.is_file() else []) if ln.strip()]
        kept_lines = [ln for ln in rot_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        check(
            "Wave 3 §6 infer_live.rotate_jsonl_if_needed archives >30d JSONL records to logs/archive/<stem>_YYYYMM.jsonl while retaining active records",
            rot_res1.get("rotated") is True
            and rot_res1.get("archived_records") == 60
            and rot_res1.get("kept_records") == 160
            and len(arch_lines) == 60
            and len(kept_lines) == 160
            and rot_res2.get("rotated") is False,
            f"r1={rot_res1} r2={rot_res2}",
        )

        # 26. Wave 4 P0 (F2 >=5/6 60-minute precip window maturity + grace period, F7 Track B online baseline pairing)
        g_w4 = Path("/synth/w4/goes.npz")
        r_w4_dry = Path("/synth/w4/r_dry.npz")
        r_w4_storm = Path("/synth/w4/r_storm.npz")
        r_w4_lag = Path("/synth/w4/r_lag.npz")
        g_w4_map = {g_w4: np.full((7, tw.OUT_H, tw.OUT_W), 272.0, dtype=np.float32)}
        r_w4_map = {
            (r_w4_dry, "mrms"): {
                "refl": np.zeros((tw.OUT_H, tw.OUT_W), dtype=np.float32),
                "prate": np.zeros((tw.OUT_H, tw.OUT_W), dtype=np.float32),
                "site_refl_max": np.float32(0.0),
                "site_refl_valid": np.float32(1.0),
                "site_prate_max": np.float32(0.0),
            },
            (r_w4_storm, "mrms"): {
                "refl": np.full((tw.OUT_H, tw.OUT_W), 31.0, dtype=np.float32),
                "prate": np.full((tw.OUT_H, tw.OUT_W), 2.5, dtype=np.float32),
                "site_refl_max": np.float32(31.0),
                "site_refl_valid": np.float32(1.0),
                "site_prate_max": np.float32(2.5),
            },
            (r_w4_lag, "mrms"): {
                "refl": np.full((tw.OUT_H, tw.OUT_W), 27.0, dtype=np.float32),
                "prate": np.full((tw.OUT_H, tw.OUT_W), 1.5, dtype=np.float32),
                "site_refl_max": np.float32(27.0),
                "site_refl_valid": np.float32(1.0),
                "site_prate_max": np.float32(1.5),
            },
        }
        t_w4 = dt.datetime(2026, 6, 12, 12, 0)
        df_w4 = tw.featurize_samples(
            [
                {
                    "group": "ev_w4",
                    "kind": "historical",
                    "t": t_w4,
                    "radar_src": "mrms",
                    "goes": {o: g_w4 for o in tw.HIST_OFFSETS},
                    "radar": {0: r_w4_dry, 30: r_w4_dry, 60: r_w4_dry},  # 2/6 forward slots -> incomplete
                },
                {
                    "group": "ev_w4",
                    "kind": "historical",
                    "t": t_w4 + dt.timedelta(minutes=10),
                    "radar_src": "mrms",
                    "goes": {o: g_w4 for o in tw.HIST_OFFSETS},
                    "radar": {0: r_w4_dry, 10: r_w4_dry, 20: r_w4_storm, 30: r_w4_dry, 50: r_w4_dry, 60: r_w4_dry},  # 5/6
                },
            ],
            g_w4_map,
            r_w4_map,
            {"ev_w4": (None, None)},
        )
        check(
            "Wave 4 P0 F2 featurize_samples requires >=5/6 valid [t0+10m..t0+60m] slots for y_refl_5km_max60",
            math.isnan(float(df_w4.loc[0, "y_refl_5km_max60"]))
            and abs(float(df_w4.loc[1, "y_refl_5km_max60"]) - 31.0) < 1e-4,
            str(df_w4["y_refl_5km_max60"].tolist()),
        )

        w4_lag_only_samples = [
            {
                "group": "ev_w4",
                "kind": "historical",
                "t": t_w4,
                "radar_src": "mrms",
                "goes": {o: g_w4 for o in tw.HIST_OFFSETS},
                "radar": {-10: r_w4_lag, 30: r_w4_storm, 60: r_w4_storm},  # t0 missing, t0-10m valid
            }
        ]
        w4_r_of = lambda s, lead: r_w4_map.get((s["radar"].get(lead), s["radar_src"]))
        off_p_w4 = tw.stage2_persistence_baselines(w4_lag_only_samples, w4_r_of)
        on_p_w4 = tw.stage2_persistence_baselines(w4_lag_only_samples, w4_r_of, allow_lag10_fallback=True)
        on_a_w4 = tw.stage2_advection_baselines(w4_lag_only_samples, w4_r_of, allow_lag10_fallback=True)
        check(
            "Wave 4 P0 F7 Track B Stage 2 persistence and advection baselines include t0-10m fallback samples when allow_lag10_fallback=True",
            "persistence_baseline_refl_p30" not in off_p_w4
            and abs(float((on_p_w4.get("persistence_baseline_refl_p30") or {}).get("rmse") or -1.0) - 4.0) < 1e-4
            and abs(float((on_a_w4.get("advection_baseline_refl_p30") or {}).get("rmse") or -1.0) - 4.0) < 1e-4,
            f"off={off_p_w4} on_p={on_p_w4} on_a={on_a_w4}",
        )

        # 27. Wave 4 P2/P3 (F3 archive-aware JSONL readers, F7 component-merged active_summary.json, F8 direct_prob_* fallback)
        arch_rows = inf.read_jsonl_with_archives(rot_file, dedup_keys=("seq",))
        check(
            "Wave 4 P2 F3 read_jsonl_with_archives combines rotated logs/archive/<stem>_YYYYMM.jsonl shards with active JSONL",
            len(arch_rows) == 220 and arch_rows[0].get("seq") == 0 and arch_rows[-1].get("seq") == 219,
            f"len={len(arch_rows)}",
        )

        merged_f7 = tw.build_merged_active_summary(
            {
                "run_id": "cand_1",
                "primary_scorecard": {
                    "primary_bss_vs_advection": 0.22,
                    "stage2_experimental": {"refl_p30_rmse": 8.4},
                    "stage2_online": {"refl_p30_rmse": 7.1},
                },
                "stage1_lgbm": {"targets": {"y_refl_30": {"rmse": 4.9}}},
                "stage2_unet": {
                    "experimental": False,
                    "val_metrics": {"refl_p30": {"rmse": 8.4}},
                    "online_track": {"trained": True, "val_metrics": {"refl_p30": {"rmse": 7.1}}},
                },
                "promotion": {"promoted": True},
                "best_checkpoints": {"stage1": ["c_s1"], "stage2": "c_s2", "stage2_online": "c_s2o"},
            },
            ckpt_root=tdir / "w4_merge_ckpt",
            promote_stage1=True,
            promote_stage2=False,
            promote_stage2_online=False,
            s1_rid="cand_1",
            s2_rid="inc_1",
            s2o_rid="inc_1",
            s2o_active=True,
            prev_active_summary={
                "run_id": "inc_1",
                "primary_scorecard": {
                    "primary_bss_vs_advection": 0.08,
                    "stage2_experimental": {"refl_p30_rmse": 4.2},
                    "stage2_online": {"refl_p30_rmse": 3.3},
                },
                "stage1_lgbm": {"targets": {"y_refl_30": {"rmse": 6.0}}},
                "stage2_unet": {
                    "experimental": False,
                    "val_metrics": {"refl_p30": {"rmse": 4.2}},
                    "online_track": {"trained": True, "val_metrics": {"refl_p30": {"rmse": 3.3}}},
                },
                "best_checkpoints": {"stage1": ["i_s1"], "stage2": "i_s2", "stage2_online": "i_s2o"},
            },
        )
        check(
            "Wave 4 P3 F7 build_merged_active_summary preserves held incumbent Stage 2 metrics when only Stage 1 promotes",
            merged_f7["stage1_lgbm"]["targets"]["y_refl_30"]["rmse"] == 4.9
            and merged_f7["stage2_unet"]["val_metrics"]["refl_p30"]["rmse"] == 4.2
            and merged_f7["stage2_unet"]["online_track"]["val_metrics"]["refl_p30"]["rmse"] == 3.3
            and merged_f7["primary_scorecard"]["stage2_experimental"]["refl_p30_rmse"] == 4.2
            and merged_f7["primary_scorecard"]["stage2_online"]["refl_p30_rmse"] == 3.3
            and merged_f7["active_component_run_ids"] == {"stage1": "cand_1", "stage2": "inc_1", "stage2_online": "inc_1"},
            str(merged_f7.get("active_component_run_ids")),
        )

        try:
            import pandas as _pd_f8

            class _StubProbB:
                def __init__(self, p: float):
                    self.p = p

                def predict(self, x):
                    return np.full(len(x), self.p, dtype=float)

            f8_fcols = list(tw.STAGE1_FEATURE_COLUMNS)
            f8_dfcols = list(tw.STAGE1_DIRECT_FEATURE_COLUMNS)
            f8_bundle = {
                "feat_cols": f8_fcols,
                "direct_feat_cols": f8_dfcols,
                "schema_hash": tw.stage1_schema_hash(f8_fcols),
                "target_mode": "advection_residual",
                "models": {"y_refl_30": _StubProbB(1.0)},
                "direct_models": {"y_refl_30": _StubProbB(9.0)},
                "prob_models": {"prob_refl35_25km_30": _StubProbB(0.15)},
                "direct_prob_models": {"prob_refl35_25km_30": _StubProbB(0.78)},
                "prob_calibrators": {"prob_refl35_25km_30": {"a": 1.0, "b": 0.0}},
                "direct_prob_calibrators": {"prob_refl35_25km_30": {"a": 1.0, "b": 0.0}},
            }
            f8_df = _pd_f8.DataFrame(np.zeros((2, len(f8_fcols)), dtype=float), columns=f8_fcols)
            for _rc in ("radar_site_max_t0", "radar_ring_0_25km_max_t0", "radar_advect_site_refl_30", "radar_advect_site_refl_25km_30"):
                if _rc in f8_df.columns:
                    f8_df.loc[0, _rc] = 15.0
                    f8_df.loc[1, _rc] = np.nan
            _, f8_probs = tw.predict_stage1_df(f8_bundle, f8_df)
            check(
                "Wave 4 P3 F8 predict_stage1_df dispatches no-radar rows to direct_prob_* fallback classifiers",
                abs(float(f8_probs["prob_refl35_25km_30"][0]) - 0.15) < 1e-6
                and abs(float(f8_probs["prob_refl35_25km_30"][1]) - 0.78) < 1e-6,
                str(f8_probs["prob_refl35_25km_30"].tolist()),
            )
        except ImportError as exc:
            skip("Wave 4 P3 F8 direct_prob_* fallback check", f"missing optional ML package: {exc.name}")



def _write_synth_slot(goes_dir: Path, mrms_dir: Path, slot: dt.datetime, nlat: int, nlon: int, peak_dbz: float, prate: float, *, write_mrms: bool = True) -> None:
    import numpy as np
    goes_dir.mkdir(parents=True, exist_ok=True)
    mrms_dir.mkdir(parents=True, exist_ok=True)
    doy = slot.timetuple().tm_yday
    gfile = goes_dir / f"OR_ABI-L2-MCMIPC-M6_G19_s{slot.year:04d}{doy:03d}{slot.hour:02d}{slot.minute:02d}150.npz"
    if not gfile.exists():
        # colder cloud tops when peak_dbz is higher so features have realistic signal
        ir_temp = float(285.0 - 1.2 * peak_dbz)
        if slot.minute % 20 == 0:
            # Wave 3 schema_version=2 lossless uint16 + uint8 dqf (mixed alongside v1 float16 slots!)
            scales = np.array([1.40 / 65534.0, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005], dtype=np.float32)
            offsets = np.array([-0.05, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float32)
            fills = np.full(7, 65535, dtype=np.uint16)
            q_ir = int(round((ir_temp - 100.0) / 0.005))
            q_vis = int(round((0.25 - (-0.05)) / float(scales[0])))
            packed = np.full((7, 24, 36), q_ir, dtype=np.uint16)
            packed[0] = np.uint16(q_vis)
            dqf = np.zeros((7, 24, 36), dtype=np.uint8)
            np.savez_compressed(
                gfile,
                schema_version=np.int32(2),
                bands_packed=packed,
                band_scales=scales,
                band_offsets=offsets,
                band_fill_values=fills,
                dqf=dqf,
            )
        else:
            bands = np.full((7, 24, 36), ir_temp, dtype=np.float16)
            bands[0] = np.float16(0.25)
            np.savez_compressed(gfile, bands=bands)
    mfile = mrms_dir / f"{slot:%Y%m%d_%H%M}.npz"
    if write_mrms and not mfile.exists():
        refl = np.zeros((nlat, nlon), dtype=np.float16)
        pr = np.zeros((nlat, nlon), dtype=np.float16)
        if peak_dbz > 0:
            r_mid, c_mid = nlat // 2, nlon // 2
            refl[max(0, r_mid - 2):r_mid + 3, max(0, c_mid - 2):c_mid + 3] = np.float16(peak_dbz)
            pr[max(0, r_mid - 2):r_mid + 3, max(0, c_mid - 2):c_mid + 3] = np.float16(prate)
        else:
            refl[:, :] = np.float16(np.nan)
        np.savez_compressed(mfile, reflectivity=refl, precip_rate=pr, missing=np.array([], dtype=str))


def test_end_to_end_pipeline() -> None:
    """Synthetic CPU-only end-to-end test: smoke isolation -> full train & promote -> live infer & score -> bootstrap & summary guards."""
    import json
    import shutil
    try:
        import numpy as np  # noqa: F401
        import pandas as pd  # noqa: F401
        import sklearn  # noqa: F401
        import lightgbm as lgb  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        skip("end-to-end synthetic train+infer pipeline", f"missing optional ML package: {exc.name}")
        return

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        data_dir = base / "data"
        work_dir = base / "work"
        step_deg = 0.1
        nlat = int(round(4.0 / step_deg))
        nlon = int(round(6.0 / step_deg))

        # 4 historical storm events (16 slots -> 7 paired +60 samples/event so train has >=3 storm groups for OOF calibration)
        for idx, (ev_name, base_peak) in enumerate([
            ("20240501_storm1", 38.0),
            ("20240511_storm2", 44.0),
            ("20240521_storm3", 26.0),
            ("20240531_storm4", 41.0),
        ]):
            t0 = dt.datetime(2024, 5, 1 + idx * 10, 18, 0)
            ev_dir = data_dir / "historical" / ev_name
            surf_rows = ["station,valid,tmpf,dwpf,relh,sknt,gust,alti,vsby"]
            for k in range(16):
                ts = t0 + dt.timedelta(minutes=10 * k)
                pk = base_peak if (2 <= k <= 12) else 8.0
                _write_synth_slot(ev_dir / "goes", ev_dir / "mrms", ts, nlat, nlon, pk, max(0.0, (pk - 15.0) * 0.6))
                surf_rows.append(f"AAAA,{ts:%Y-%m-%d %H:%M},{72.0 - 0.3 * k},64.0,75.0,12.0,20.0,29.85,8.0")
            (ev_dir / "surface_asos.csv").write_text("\n".join(surf_rows) + "\n", encoding="utf-8")

        # 2 live days anchored to current UTC so infer_live --backfill-score-recent scores matured +30/+60 slots
        now_utc = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, second=0, microsecond=0)
        now_slot = now_utc - dt.timedelta(minutes=now_utc.minute % 10)
        yday_start = (now_slot - dt.timedelta(days=1)).replace(hour=12, minute=0)
        live_windows = [
            [yday_start + dt.timedelta(minutes=10 * k) for k in range(16)],
            [now_slot - dt.timedelta(minutes=10 * k) for k in range(16, 1, -1)],
        ]
        by_day_surf: dict[Path, list[str]] = {}
        by_day_local: dict[Path, list[str]] = {}
        for wi, slots in enumerate(live_windows):
            for k, ts in enumerate(slots):
                day_dir = data_dir / "live" / f"{ts:%Y}" / f"{ts:%m}" / f"{ts:%d}"
                pk = 24.0 if (wi == 0 and 4 <= k <= 8) else 0.0
                _write_synth_slot(day_dir / "goes", day_dir / "mrms", ts, nlat, nlon, pk, 1.5 if pk > 0 else 0.0)
                by_day_surf.setdefault(day_dir, ["station,valid,tmpf,dwpf,relh,sknt,gust,alti,vsby"]).append(
                    f"AAAA,{ts:%Y-%m-%d %H:%M},55.0,41.0,60.0,5.0,M,30.12,10.0"
                )
                by_day_local.setdefault(day_dir, []).append(json.dumps({
                    "eventDate": ts.isoformat() + "Z",
                    "temperatureOutdoor": 56.0 + 0.1 * k,
                    "dewpoint": 42.0,
                    "humidityOutdoor": 58.0,
                    "barometricPressureRelative": 30.10,
                    "windSpeed": 4.0,
                    "rainHourly": 0.0,
                    "solarRadiation": 200.0,
                }))
        for day_dir, lines in by_day_surf.items():
            (day_dir / "surface_asos_daily.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for day_dir, lines in by_day_local.items():
            (day_dir / "local_station.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

        e2e_env = apply_synth_env({
            "CUDA_VISIBLE_DEVICES": "",
            "WEATHER_ML_ROOT": str(work_dir),
            "WEATHER_ML_DATA_ROOT": str(data_dir),
            "WEATHER_ML_GRID_STEP": str(step_deg),
            "WEATHER_ML_STAGE2_BASE": "8",
        })

        # Step A: --smoke-test must never create current.json, active_summary.json, or latest_summary.json
        p_smoke = run_py([str(TRAINER_SRC / "train_weather.py"), "--smoke-test", "--epochs", "1"], e2e_env)
        check("e2e smoke-test exits 0", p_smoke.returncode == 0, (p_smoke.stdout + p_smoke.stderr)[-1200:])
        check("e2e smoke-test writes latest_smoke_summary.json", (work_dir / "checkpoints" / "latest_smoke_summary.json").is_file())
        check("e2e smoke-test does NOT create current.json", not (work_dir / "checkpoints" / "current.json").exists())
        check("e2e smoke-test does NOT create active_summary.json", not (work_dir / "checkpoints" / "active_summary.json").exists())
        check("e2e smoke-test does NOT touch latest_summary.json", not (work_dir / "checkpoints" / "latest_summary.json").exists())

        # Step B: a baseline-copying candidate must be rejected; then --force-promote installs an active model
        p_train = run_baseline_copy_train(["--epochs", "1", "--seed", "7"], e2e_env)
        check("e2e full train exits 0", p_train.returncode == 0, (p_train.stdout + p_train.stderr)[-1200:])
        ptr_path = work_dir / "checkpoints" / "current.json"
        active_summ_path = work_dir / "checkpoints" / "active_summary.json"
        summ_path = work_dir / "checkpoints" / "latest_summary.json"
        init_prom = json.loads(summ_path.read_text(encoding="utf-8")).get("promotion") or {}
        init_s1_r = init_prom.get("stage1_rejection_reasons") or []
        check(
            "e2e first promotion without incumbent rejects a baseline-copying candidate",
            init_prom.get("promoted") is False
            and not ptr_path.is_file()
            and str(init_prom.get("reason")).startswith("rejected_initial_no_incumbent:")
            and _rejection_names_baseline_or_bss(init_prom)
            and any("does not beat advection" in str(r) or "does not beat persistence" in str(r) or "primary_bss" in str(r) for r in init_s1_r),
            str(init_prom),
        )
        time_wait0 = dt.datetime.now()
        while (dt.datetime.now() - time_wait0).total_seconds() < 1.1:
            pass  # distinct run_id (second resolution)
        p_train = run_py([str(TRAINER_SRC / "train_weather.py"), "--epochs", "1", "--seed", "7", "--force-promote"], e2e_env)
        check("e2e forced first promotion exits 0", p_train.returncode == 0, (p_train.stdout + p_train.stderr)[-1200:])
        check("e2e full train writes current.json", ptr_path.is_file())
        check("e2e full train writes active_summary.json", active_summ_path.is_file())
        check("e2e full train writes latest_summary.json", summ_path.is_file())
        ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
        summ = json.loads(summ_path.read_text(encoding="utf-8"))
        check("e2e run promoted", summ.get("promotion", {}).get("promoted") is True, str(summ.get("promotion")))
        check(
            "e2e summary records Wave 2a.4 LazyGoesFrameStore and quiet_downsampling telemetry",
            isinstance(summ.get("goes_frame_store"), dict)
            and (summ["goes_frame_store"].get("unique_frames") or 0) > 0
            and isinstance((summ.get("split") or {}).get("quiet_downsampling"), dict),
            str({"goes_frame_store": summ.get("goes_frame_store"), "split": summ.get("split")}),
        )
        check("e2e summary includes lag10_benchmark evaluation", "lag10_benchmark" in (summ.get("stage1_lgbm") or {}), str((summ.get("stage1_lgbm") or {}).keys()))
        s1_t30 = ((summ.get("stage1_lgbm") or {}).get("targets") or {}).get("y_refl_30") or {}
        s2_sum = summ.get("stage2_unet") or {}
        check(
            "e2e summary reports Stage 1 and Stage 2 semi-Lagrangian advection baselines",
            "advection_baseline" in s1_t30
            and "advection_baseline" in (s1_t30.get("benchmark") or {})
            and "advection_baseline_refl_p30" in s2_sum
            and "advection_baseline_refl_p30" in (s2_sum.get("benchmark_advection") or {}),
            f"s1_keys={list(s1_t30.keys())} s2_keys={list(s2_sum.keys())}",
        )
        check("e2e current.json records split provenance", bool(ptr.get("train_groups")) and bool(ptr.get("benchmark_groups")), str(ptr))
        s1_promoted = work_dir / "checkpoints" / ptr["stage1_dir"]
        staged_fcols = json.loads((s1_promoted / "feature_columns.json").read_text(encoding="utf-8"))
        smeta = json.loads((s1_promoted / "schema_meta.json").read_text(encoding="utf-8"))
        check("e2e advection_residual, direct, and exceedance models staged",
              (s1_promoted / "y_refl_30.txt").is_file()
              and (s1_promoted / "direct_y_refl_30.txt").is_file()
              and (s1_promoted / "prob_refl20_30.txt").is_file()
              and (s1_promoted / "schema_meta.json").is_file()
              and len(staged_fcols) == 180
              and "doy_sin" not in staged_fcols
              and "doy_cos" not in staged_fcols
              and smeta.get("target_mode") == "advection_residual"
              and "advection_stage1_refl_rmse" in (summ.get("promotion") or {}))
        check("e2e schema_meta stores JSON prob_calibrators", "prob_calibrators" in smeta, str(smeta.keys()))
        s2_online_rel = ptr.get("stage2_online_best")
        check(
            "e2e Wave 2b/2c/3 summary emits primary_scorecard, 4 Stage 1 multiscale_targets, by_regime, by_radar_source, and Two-Track Stage 2 (offline + online)",
            isinstance(summ.get("primary_scorecard"), dict)
            and len(((summ.get("stage1_lgbm") or {}).get("multiscale_targets") or {})) == 4
            and isinstance(((summ.get("stage1_lgbm") or {}).get("by_regime") or {}), dict)
            and "mrms" in ((((summ.get("stage1_lgbm") or {}).get("by_radar_source") or {}).get("val") or {}))
            and (summ.get("stage2_unet") or {}).get("experimental") is False
            and (((summ.get("stage2_unet") or {}).get("online_track") or {}).get("trained") is True)
            and bool(s2_online_rel)
            and (work_dir / "checkpoints" / str(s2_online_rel)).is_file()
            and (s1_promoted / "y_refl_25km_30.txt").is_file(),
            str({
                "scorecard": list((summ.get("primary_scorecard") or {}).keys()),
                "by_radar_source": list((((summ.get("stage1_lgbm") or {}).get("by_radar_source") or {}).get("val") or {}).keys()),
                "s2_online_rel": s2_online_rel,
                "s2_exp": (summ.get("stage2_unet") or {}).get("experimental"),
            }),
        )
        p_rt_chk = run_py([str(TRAINER_SRC / "train_weather.py"), "--check-retrain-needed"], e2e_env)
        check(
            "e2e Wave 2b --check-retrain-needed exits 10 (skip without LM Studio unload) immediately after fresh training run",
            p_rt_chk.returncode == 10,
            f"rc={p_rt_chk.returncode} out={(p_rt_chk.stdout + p_rt_chk.stderr)[-500:]}",
        )

        # Step C: live CPU inference + retrospective scoring (including 10-min lagged MRMS slot)
        # Top up live window if Steps A+B crossed a 10-minute UTC boundary so latest MRMS stays <=29m (< STALE_MRMS_MIN=35m).
        now_c = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, second=0, microsecond=0)
        step_c_slot = now_c - dt.timedelta(minutes=now_c.minute % 10)
        if step_c_slot > now_slot:
            cur_ts = now_slot - dt.timedelta(minutes=10)
            while cur_ts <= step_c_slot - dt.timedelta(minutes=20):
                day_c = data_dir / "live" / f"{cur_ts:%Y}" / f"{cur_ts:%m}" / f"{cur_ts:%d}"
                _write_synth_slot(day_c / "goes", day_c / "mrms", cur_ts, nlat, nlon, 0.0, 0.0)
                cur_ts += dt.timedelta(minutes=10)
            now_slot = step_c_slot
        lag_slot = now_slot - dt.timedelta(minutes=10)
        day_lag = data_dir / "live" / f"{lag_slot:%Y}" / f"{lag_slot:%m}" / f"{lag_slot:%d}"
        _write_synth_slot(day_lag / "goes", day_lag / "mrms", lag_slot, nlat, nlon, 0.0, 0.0, write_mrms=False)
        p_infer = run_py([str(TRAINER_SRC / "infer_live.py"), "--backfill-score-recent"], e2e_env)
        check("e2e infer_live exits 0", p_infer.returncode == 0, (p_infer.stdout + p_infer.stderr)[-1200:])
        rollup = json.loads((work_dir / "logs" / "inference_latest_rollup.json").read_text(encoding="utf-8"))
        check(
            "e2e rollup status ok and records Wave 3 log_rotation metadata",
            rollup.get("status") == "ok" and isinstance(rollup.get("log_rotation"), dict),
            f"{rollup.get('status')} reasons={rollup.get('status_reasons')} rot={rollup.get('log_rotation')}",
        )
        check("e2e rollup uses current.json", (rollup.get("model") or {}).get("checkpoint_source") == "current.json", str(rollup.get("model")))
        lf = rollup.get("latest_forecast") or {}
        check("e2e zero absent schema columns", lf.get("stage1_absent_columns") == [], str(lf.get("stage1_absent_columns")))
        check("e2e latest_forecast records persistence_as_issued", isinstance(lf.get("persistence_as_issued"), dict))
        check("e2e latest_forecast records advection_as_issued", isinstance(lf.get("advection_as_issued"), dict))
        s1_vals = list((lf.get("stage1") or {}).values())
        check("e2e stage1 predictions present and >= 0", len(s1_vals) == 4 and all(v >= 0.0 for v in s1_vals), str(s1_vals))
        s1_ms_vals = list((lf.get("stage1_multiscale") or {}).values())
        lf_s2 = lf.get("stage2") or {}
        check(
            "e2e Wave 2b/2c latest_forecast emits 4-key stage1_multiscale and Two-Track online_radar_residual Stage 2 with exceedance_probs",
            len(s1_ms_vals) == 4
            and all(v >= 0.0 for v in s1_ms_vals)
            and rollup.get("stage2_experimental") is False
            and lf_s2.get("track") == "online_radar_residual"
            and len(lf_s2.get("exceedance_probs") or {}) == 4
            and isinstance(rollup.get("primary_metric_spec"), dict),
            str({"ms": lf.get("stage1_multiscale"), "exp": rollup.get("stage2_experimental"), "s2_track": lf_s2.get("track")}),
        )
        s1_probs = list((lf.get("stage1_prob") or {}).values())
        check("e2e stage1 exceedance probs in [0, 1]", len(s1_probs) >= 2 and all(0.0 <= v <= 1.0 for v in s1_probs), str(s1_probs))
        check("e2e retrospective scores recorded", rollup.get("scores_added_this_run", 0) >= 2, str(rollup.get("scores_added_this_run")))
        h30_all = (rollup.get("scores_all_time") or {}).get("h30") or {}
        check("e2e wet_only rollup block present", "wet_only" in h30_all)
        check("e2e by_persistence_lag rollup block present", "by_persistence_lag" in h30_all)
        check("e2e stage1_prob Brier rollup block present", "stage1_prob" in h30_all, str(h30_all.keys()))
        check(
            "e2e Wave 2b rollup includes hyperlocal stage1_site_refl_5km, stage1_site_refl_25km, and stage1_site_25km_categorical blocks",
            "stage1_site_refl_5km" in h30_all
            and "stage1_site_refl_25km" in h30_all
            and "stage1_site_25km_categorical" in h30_all,
            str(list(h30_all.keys())),
        )
        check(
            "e2e rollup pairs Stage 1 and Stage 2 live scores against advection_as_issued",
            ((h30_all.get("stage1_site_refl") or {}).get("n_paired_advection") or 0) >= 1
            and ((h30_all.get("stage2_full_grid_refl") or {}).get("n_paired_advection") or 0) >= 1,
            str({"s1": h30_all.get("stage1_site_refl"), "s2": h30_all.get("stage2_full_grid_refl")}),
        )
        check(
            "e2e Wave 2a.3 rollup includes target_utc window_basis, effective_lead_min, categorical/FSS blocks, by_forecast_reason, and scores_by_model_version",
            lf.get("reason") in ("realtime", "catchup")
            and isinstance(lf.get("issue_delay_min"), (int, float))
            and isinstance(lf.get("effective_lead_min"), dict)
            and (rollup.get("scores_last_24h") or {}).get("window_basis") == "target_utc"
            and "effective_lead_min" in h30_all
            and "stage1_site_categorical" in h30_all
            and "stage2_grid_spatial" in h30_all
            and "by_forecast_reason" in h30_all
            and isinstance(rollup.get("scores_by_model_version"), dict)
            and rollup.get("active_model_version") in (rollup.get("scores_by_model_version") or {}),
            str(list(h30_all.keys())),
        )
        last_fc_line = json.loads((work_dir / "logs" / "inference_forecasts.jsonl").read_text(encoding="utf-8").splitlines()[0])
        check(
            "e2e 10-min lagged MRMS uses full 30-min trend baseline (r0_slot - 30m)",
            last_fc_line.get("mrms_persistence_lag_min") == 10 and last_fc_line.get("mrms_trend_span_min") == 30,
            str({k: last_fc_line.get(k) for k in ("mrms_persistence_lag_min", "mrms_trend_base_slot_utc", "mrms_trend_span_min")}),
        )

        # Step C2: unpromoted/rejected run updates latest_summary.json without overwriting active_summary.json
        promoted_rid = ptr["run_id"]
        time_wait = dt.datetime.now()
        while dt.datetime.now().strftime("%Y%m%d_%H%M%S") == promoted_rid and (dt.datetime.now() - time_wait).total_seconds() < 1.5:
            pass
        p_noprom = run_py([str(TRAINER_SRC / "train_weather.py"), "--epochs", "1", "--seed", "9", "--no-promote"], e2e_env)
        check("e2e no-promote train exits 0", p_noprom.returncode == 0, (p_noprom.stdout + p_noprom.stderr)[-800:])
        latest_after_np = json.loads(summ_path.read_text(encoding="utf-8"))
        active_after_np = json.loads(active_summ_path.read_text(encoding="utf-8"))
        check(
            "e2e unpromoted run leaves active_summary.json on active production run",
            latest_after_np.get("is_active_production") is False
            and active_after_np.get("run_id") == promoted_rid
            and active_after_np.get("is_active_production") is True,
            f"latest={latest_after_np.get('run_id')} active={active_after_np.get('run_id')}",
        )

        # Step C3: legacy incumbent without current.json split provenance auto-bootstraps instead of deadlocking
        ptr_path.unlink()
        active_summ_path.unlink()
        p_boot = run_baseline_copy_train(["--epochs", "1", "--seed", "11"], e2e_env)
        check("e2e legacy bootstrap train exits 0", p_boot.returncode == 0, (p_boot.stdout + p_boot.stderr)[-1000:])
        boot_summ = json.loads(summ_path.read_text(encoding="utf-8"))
        boot_prom = boot_summ.get("promotion") or {}
        boot_s1_r = boot_prom.get("stage1_rejection_reasons") or []
        check(
            "e2e legacy incumbent without split provenance rejects a baseline-copying candidate",
            boot_prom.get("promoted") is False
            and boot_prom.get("bootstrap_mode") is True
            and "legacy_incumbent_without_split_provenance" in str(boot_prom.get("reason"))
            and str(boot_prom.get("reason")).startswith("rejected_bootstrap(legacy_incumbent_without_split_provenance)")
            and not ptr_path.is_file()
            and _rejection_names_baseline_or_bss(boot_prom)
            and any("does not beat advection" in str(r) or "does not beat persistence" in str(r) or "primary_bss" in str(r) for r in boot_s1_r),
            str(boot_prom),
        )
        time_wait1 = dt.datetime.now()
        while (dt.datetime.now() - time_wait1).total_seconds() < 1.1:
            pass
        p_boot = run_py([str(TRAINER_SRC / "train_weather.py"), "--epochs", "1", "--seed", "11", "--force-promote"], e2e_env)
        check("e2e forced legacy bootstrap exits 0", p_boot.returncode == 0, (p_boot.stdout + p_boot.stderr)[-1000:])
        check(
            "e2e promotion over a legacy incumbent writes current.json and snapshots legacy weights",
            ptr_path.is_file()
            and active_summ_path.is_file()
            and (work_dir / "checkpoints" / "legacy_pre_promotion_backup").is_dir(),
            str(json.loads(summ_path.read_text(encoding="utf-8")).get("promotion")),
        )
        ptr_boot = json.loads(ptr_path.read_text(encoding="utf-8"))
        s1_promoted = work_dir / "checkpoints" / ptr_boot["stage1_dir"]

        # Step D: schema drift guard blocks Stage 1 instead of producing false storms (status -> degraded)
        fc_file = s1_promoted / "feature_columns.json"
        orig_cols = json.loads(fc_file.read_text(encoding="utf-8"))
        cols = list(orig_cols)
        cols[0] = "legacy_renamed_feature_col"
        fc_file.write_text(json.dumps(cols), encoding="utf-8")
        # add one newer GOES slot so infer_live forecasts a fresh t0
        day_now = data_dir / "live" / f"{now_slot:%Y}" / f"{now_slot:%m}" / f"{now_slot:%d}"
        _write_synth_slot(day_now / "goes", day_now / "mrms", now_slot, nlat, nlon, 0.0, 0.0)
        p_drift = run_py([str(TRAINER_SRC / "infer_live.py")], e2e_env)
        check("e2e drift run exits cleanly with recorded anomaly", p_drift.returncode == 0, (p_drift.stdout + p_drift.stderr)[-800:])
        rollup_drift = json.loads((work_dir / "logs" / "inference_latest_rollup.json").read_text(encoding="utf-8"))
        check("e2e single-stage drift marks rollup status degraded", rollup_drift.get("status") == "degraded", str(rollup_drift.get("status")))
        lf_drift = rollup_drift.get("latest_forecast") or {}
        check("e2e drift guard skips Stage 1 predictions", lf_drift.get("stage1") == {}, str(lf_drift.get("stage1")))
        check("e2e drift guard logs feature_schema_mismatch anomaly",
              (rollup_drift.get("anomaly_counts_by_kind") or {}).get("feature_schema_mismatch", 0) >= 1,
              str(rollup_drift.get("anomaly_counts_by_kind")))
        fc_file.write_text(json.dumps(orig_cols), encoding="utf-8")

        # Step D2 (PR #7 nitpick #2): real Stage 1 + Stage 2 E2E inference survives unexpected advection baseline failure
        work_adv_err = base / "work_adv_err"
        shutil.copytree(work_dir / "checkpoints", work_adv_err / "checkpoints")
        env_adv_err = apply_synth_env({
            "CUDA_VISIBLE_DEVICES": "",
            "WEATHER_ML_ROOT": str(work_adv_err),
            "WEATHER_ML_DATA_ROOT": str(data_dir),
            "WEATHER_ML_GRID_STEP": str(step_deg),
        })
        adv_err_code = (
            f"import sys; sys.path.insert(0, {str(TRAINER_SRC)!r}); "
            "import advection as adv, infer_live as inf; "
            "adv.forecast_advection_from_radar = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('simulated e2e flow crash')); "
            "sys.argv = ['infer_live.py']; "
            "sys.exit(inf.main())"
        )
        p_adv_err = run_py(["-c", adv_err_code], env_adv_err)
        rollup_adv_err = json.loads((work_adv_err / "logs" / "inference_latest_rollup.json").read_text(encoding="utf-8"))
        lf_adv_err = rollup_adv_err.get("latest_forecast") or {}
        check(
            "e2e real Stage 1 + Stage 2 inference survives advection failure with valid forecasts and degraded status",
            p_adv_err.returncode == 0
            and rollup_adv_err.get("status") == "degraded"
            and "advection_baseline_error" in (rollup_adv_err.get("status_reasons") or [])
            and (rollup_adv_err.get("anomaly_counts_by_kind") or {}).get("advection_baseline_error", 0) >= 1
            and (lf_adv_err.get("advection_as_issued") or {}).get("available") is False
            and len(lf_adv_err.get("stage1") or {}) == 4
            and isinstance((lf_adv_err.get("stage2") or {}).get("refl_p30"), dict),
            f"rc={p_adv_err.returncode} status={rollup_adv_err.get('status')} reasons={rollup_adv_err.get('status_reasons')} lf={lf_adv_err}",
        )

        # Step E: persistence_as_issued integrity, partial target MRMS guard & repair, and hard-failure exit code
        data_e = base / "data_e"
        work_e = base / "work_e"
        shutil.copytree(work_dir / "checkpoints", work_e / "checkpoints")
        day_yday = data_e / "live" / f"{yday_start:%Y}" / f"{yday_start:%m}" / f"{yday_start:%d}"
        for k in range(5):
            ts_y = yday_start + dt.timedelta(minutes=10 * k)
            # At k=3 (12:30 UTC), MRMS peak is 14.0 dBZ; at k=4 (12:40 UTC = t_e), only GOES arrives initially
            _write_synth_slot(
                day_yday / "goes",
                day_yday / "mrms",
                ts_y,
                nlat,
                nlon,
                14.0 if k == 3 else 0.0,
                0.5 if k == 3 else 0.0,
                write_mrms=(k < 4),
            )
        t_e = yday_start + dt.timedelta(minutes=40)
        env_e = apply_synth_env({
            "CUDA_VISIBLE_DEVICES": "",
            "WEATHER_ML_ROOT": str(work_e),
            "WEATHER_ML_DATA_ROOT": str(data_e),
            "WEATHER_ML_GRID_STEP": str(step_deg),
        })
        p_e1 = run_py([str(TRAINER_SRC / "infer_live.py")], env_e)
        check("e2e step E initial lagged forecast exits 0", p_e1.returncode == 0, (p_e1.stdout + p_e1.stderr)[-800:])

        # Now mrms[t_e] arrives LATE with 42.0 dBZ, while target mrms[t_e+30m] is PARTIAL (missing reflectivity)
        _write_synth_slot(day_yday / "goes", day_yday / "mrms", t_e, nlat, nlon, 42.0, 4.0, write_mrms=True)
        t_e_p30 = t_e + dt.timedelta(minutes=30)
        partial_target = day_yday / "mrms" / f"{t_e_p30:%Y%m%d_%H%M}.npz"
        np.savez_compressed(
            partial_target,
            reflectivity=np.full((nlat, nlon), np.nan, dtype=np.float16),
            precip_rate=np.zeros((nlat, nlon), dtype=np.float16),
            missing=np.array(["reflectivity"]),
        )
        p_e2 = run_py([str(TRAINER_SRC / "infer_live.py")], env_e)
        rollup_e2 = json.loads((work_e / "logs" / "inference_latest_rollup.json").read_text(encoding="utf-8"))
        check(
            "e2e step E partial target MRMS (missing reflectivity) is NOT scored as 0 dBZ",
            p_e2.returncode == 0 and rollup_e2.get("scores_added_this_run") == 0,
            str(rollup_e2.get("scores_added_this_run")),
        )

        # Repair target mrms[t_e+30m] in place with valid 18.0 dBZ reflectivity and re-score
        partial_target.unlink()
        _write_synth_slot(day_yday / "goes", day_yday / "mrms", t_e_p30, nlat, nlon, 18.0, 1.0, write_mrms=True)
        bump_e = partial_target.stat().st_mtime + 5.0
        os.utime(partial_target, (bump_e, bump_e))
        p_e3 = run_py([str(TRAINER_SRC / "infer_live.py")], env_e)
        check("e2e step E repaired target MRMS scores cleanly", p_e3.returncode == 0, (p_e3.stdout + p_e3.stderr)[-800:])
        e_scores = [json.loads(line) for line in (work_e / "logs" / "inference_scores.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        check("e2e step E exactly one +30 score recorded", len(e_scores) == 1, str(len(e_scores)))
        sc0 = e_scores[0]
        check(
            "e2e step E scores strictly against persistence_as_issued (14 dBZ lag-10) rather than late t0 MRMS (42 dBZ)",
            abs(float(sc0["actual_site_refl_max"]) - 18.0) < 1e-3
            and abs(float(sc0["persistence_site_refl_max_t0"]) - 14.0) < 1e-3
            and sc0.get("mrms_persistence_lag_min") == 10
            and abs(float(sc0["diagnostic_true_t0_site_refl_max"]) - 42.0) < 1e-3,
            str({k: sc0.get(k) for k in ("actual_site_refl_max", "persistence_site_refl_max_t0", "mrms_persistence_lag_min", "diagnostic_true_t0_site_refl_max")}),
        )
        rollup_e3 = json.loads((work_e / "logs" / "inference_latest_rollup.json").read_text(encoding="utf-8"))
        lag10_blk = (((rollup_e3.get("scores_all_time") or {}).get("h30") or {}).get("by_persistence_lag") or {}).get("lag_10m") or {}
        check("e2e step E populates by_persistence_lag.lag_10m rollup bucket", lag10_blk.get("n") == 1, str(lag10_blk))

        # Hard failure: missing checkpoints must set rollup status='failed' and exit non-zero
        work_fail = base / "work_empty_ckpts"
        env_fail = apply_synth_env({
            "CUDA_VISIBLE_DEVICES": "",
            "WEATHER_ML_ROOT": str(work_fail),
            "WEATHER_ML_DATA_ROOT": str(data_dir),
            "WEATHER_ML_GRID_STEP": str(step_deg),
        })
        p_fail = run_py([str(TRAINER_SRC / "infer_live.py")], env_fail)
        rollup_fail = json.loads((work_fail / "logs" / "inference_latest_rollup.json").read_text(encoding="utf-8"))
        check(
            "e2e missing models causes infer_live to exit non-zero with status='failed'",
            p_fail.returncode == 1
            and rollup_fail.get("status") == "failed"
            and "no_models_loaded" in (rollup_fail.get("status_reasons") or []),
            f"rc={p_fail.returncode} status={rollup_fail.get('status')} reasons={rollup_fail.get('status_reasons')}",
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--collector-only", action="store_true")
    g.add_argument("--trainer-only", action="store_true")
    args = ap.parse_args()

    suites = []
    if not args.collector_only:
        suites.append(("wm_config", test_wm_config))
    if not args.trainer_only:
        suites.append(("collector", test_collector))
        suites.append(("acars_wx_logger", test_acars_wx_logger))
        suites.append(("privacy_check", test_privacy_check))
    if not args.collector_only:
        suites.append(("trainer", test_trainer))
        suites.append(("end_to_end", test_end_to_end_pipeline))

    failed = 0
    for name, fn in suites:
        try:
            fn()
        except Failure as exc:
            failed += 1
            print(f"FAIL {name}: {exc}", file=sys.stderr)
        except Exception as exc:
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}", file=sys.stderr)

    for name, status in RESULTS:
        print(f"  [{status}] {name}")
    if failed:
        print(f"regression_test: FAILED ({failed} suite(s))", file=sys.stderr)
        return 1
    print(f"regression_test: OK ({len(RESULTS)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

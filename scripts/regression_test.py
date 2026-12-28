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
import subprocess
import sys
import tempfile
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
        timeout=120,
    )


# ---------------------------------------------------------------- wm_config
def test_wm_config() -> None:
    env = apply_synth_env()
    with tempfile.TemporaryDirectory() as td:
        env_file = Path(td) / "synth.env"
        env_file.write_text(
            "\n".join(
                [
                    "# synthetic",
                    "WEATHER_ML_SITE_LAT=0.25",
                    'WEATHER_ML_SITE_LON="-0.5"',
                    "export WEATHER_ML_LAT_MIN=-2.0",
                    "WEATHER_ML_LAT_MAX=2.0",
                    "WEATHER_ML_LON_MIN=-3.0",
                    "WEATHER_ML_LON_MAX=3.0",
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
            col.EVENTS = missing
            try:
                col.load_events_catalog()
                raised = False
            except SystemExit:
                raised = True
            check("collector missing events catalog exits", raised)
    else:
        skip("collector events catalog helper", "helper lands with the pending training fixes")


def test_acars_wx_logger() -> None:
    """ACARS/VDL2 weather logger: format parsers, schema, daily UTC files, idempotency."""
    proc = run_py([str(REPO / "scripts" / "test_acars_wx_logger.py")], apply_synth_env())
    check("acars wx logger tests", proc.returncode == 0, (proc.stdout + proc.stderr)[-800:])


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


def _write_synth_slot(goes_dir: Path, mrms_dir: Path, slot: dt.datetime, nlat: int, nlon: int, peak_dbz: float, prate: float, *, write_mrms: bool = True) -> None:
    import numpy as np
    goes_dir.mkdir(parents=True, exist_ok=True)
    mrms_dir.mkdir(parents=True, exist_ok=True)
    doy = slot.timetuple().tm_yday
    gfile = goes_dir / f"OR_ABI-L2-MCMIPC-M6_G19_s{slot.year:04d}{doy:03d}{slot.hour:02d}{slot.minute:02d}150.npz"
    if not gfile.exists():
        # colder cloud tops when peak_dbz is higher so features have realistic signal
        ir_temp = 285.0 - 1.2 * peak_dbz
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
        })

        # Step A: --smoke-test must never create current.json, active_summary.json, or latest_summary.json
        p_smoke = run_py([str(TRAINER_SRC / "train_weather.py"), "--smoke-test", "--epochs", "1"], e2e_env)
        check("e2e smoke-test exits 0", p_smoke.returncode == 0, (p_smoke.stdout + p_smoke.stderr)[-1200:])
        check("e2e smoke-test writes latest_smoke_summary.json", (work_dir / "checkpoints" / "latest_smoke_summary.json").is_file())
        check("e2e smoke-test does NOT create current.json", not (work_dir / "checkpoints" / "current.json").exists())
        check("e2e smoke-test does NOT create active_summary.json", not (work_dir / "checkpoints" / "active_summary.json").exists())
        check("e2e smoke-test does NOT touch latest_summary.json", not (work_dir / "checkpoints" / "latest_summary.json").exists())

        # Step B: full training run stages artifacts and promotes current.json + active_summary.json atomically
        p_train = run_py([str(TRAINER_SRC / "train_weather.py"), "--epochs", "1", "--seed", "7"], e2e_env)
        check("e2e full train exits 0", p_train.returncode == 0, (p_train.stdout + p_train.stderr)[-1200:])
        ptr_path = work_dir / "checkpoints" / "current.json"
        active_summ_path = work_dir / "checkpoints" / "active_summary.json"
        summ_path = work_dir / "checkpoints" / "latest_summary.json"
        check("e2e full train writes current.json", ptr_path.is_file())
        check("e2e full train writes active_summary.json", active_summ_path.is_file())
        check("e2e full train writes latest_summary.json", summ_path.is_file())
        ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
        summ = json.loads(summ_path.read_text(encoding="utf-8"))
        check("e2e run promoted", summ.get("promotion", {}).get("promoted") is True, str(summ.get("promotion")))
        check("e2e current.json records split provenance", bool(ptr.get("train_groups")) and bool(ptr.get("benchmark_groups")), str(ptr))
        s1_promoted = work_dir / "checkpoints" / ptr["stage1_dir"]
        check("e2e residual, direct, and exceedance models staged",
              (s1_promoted / "y_refl_30.txt").is_file()
              and (s1_promoted / "direct_y_refl_30.txt").is_file()
              and (s1_promoted / "prob_refl20_30.txt").is_file()
              and (s1_promoted / "schema_meta.json").is_file())
        smeta = json.loads((s1_promoted / "schema_meta.json").read_text(encoding="utf-8"))
        check("e2e schema_meta stores JSON prob_calibrators", "prob_calibrators" in smeta, str(smeta.keys()))

        # Step C: live CPU inference + retrospective scoring (including 10-min lagged MRMS slot)
        lag_slot = now_slot - dt.timedelta(minutes=10)
        day_lag = data_dir / "live" / f"{lag_slot:%Y}" / f"{lag_slot:%m}" / f"{lag_slot:%d}"
        _write_synth_slot(day_lag / "goes", day_lag / "mrms", lag_slot, nlat, nlon, 0.0, 0.0, write_mrms=False)
        p_infer = run_py([str(TRAINER_SRC / "infer_live.py"), "--backfill-score-recent"], e2e_env)
        check("e2e infer_live exits 0", p_infer.returncode == 0, (p_infer.stdout + p_infer.stderr)[-1200:])
        rollup = json.loads((work_dir / "logs" / "inference_latest_rollup.json").read_text(encoding="utf-8"))
        check("e2e rollup status ok", rollup.get("status") == "ok", str(rollup.get("status")))
        check("e2e rollup uses current.json", (rollup.get("model") or {}).get("checkpoint_source") == "current.json", str(rollup.get("model")))
        lf = rollup.get("latest_forecast") or {}
        check("e2e zero absent schema columns", lf.get("stage1_absent_columns") == [], str(lf.get("stage1_absent_columns")))
        s1_vals = list((lf.get("stage1") or {}).values())
        check("e2e stage1 predictions present and >= 0", len(s1_vals) == 4 and all(v >= 0.0 for v in s1_vals), str(s1_vals))
        s1_probs = list((lf.get("stage1_prob") or {}).values())
        check("e2e stage1 exceedance probs in [0, 1]", len(s1_probs) >= 2 and all(0.0 <= v <= 1.0 for v in s1_probs), str(s1_probs))
        check("e2e retrospective scores recorded", rollup.get("scores_added_this_run", 0) >= 2, str(rollup.get("scores_added_this_run")))
        h30_all = (rollup.get("scores_all_time") or {}).get("h30") or {}
        check("e2e wet_only rollup block present", "wet_only" in h30_all)
        check("e2e stage1_prob Brier rollup block present", "stage1_prob" in h30_all, str(h30_all.keys()))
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
        p_boot = run_py([str(TRAINER_SRC / "train_weather.py"), "--epochs", "1", "--seed", "11"], e2e_env)
        check("e2e legacy bootstrap train exits 0", p_boot.returncode == 0, (p_boot.stdout + p_boot.stderr)[-1000:])
        boot_summ = json.loads(summ_path.read_text(encoding="utf-8"))
        boot_prom = boot_summ.get("promotion") or {}
        check(
            "e2e legacy incumbent without split provenance auto-bootstraps",
            boot_prom.get("promoted") is True
            and boot_prom.get("bootstrap_mode") is True
            and "legacy_incumbent_without_split_provenance" in str(boot_prom.get("reason"))
            and ptr_path.is_file()
            and active_summ_path.is_file(),
            str(boot_prom),
        )
        ptr_boot = json.loads(ptr_path.read_text(encoding="utf-8"))
        s1_promoted = work_dir / "checkpoints" / ptr_boot["stage1_dir"]

        # Step D: schema drift guard blocks Stage 1 instead of producing false storms
        fc_file = s1_promoted / "feature_columns.json"
        cols = json.loads(fc_file.read_text(encoding="utf-8"))
        cols[0] = "legacy_renamed_feature_col"
        fc_file.write_text(json.dumps(cols), encoding="utf-8")
        # add one newer GOES slot so infer_live forecasts a fresh t0
        day_now = data_dir / "live" / f"{now_slot:%Y}" / f"{now_slot:%m}" / f"{now_slot:%d}"
        _write_synth_slot(day_now / "goes", day_now / "mrms", now_slot, nlat, nlon, 0.0, 0.0)
        p_drift = run_py([str(TRAINER_SRC / "infer_live.py")], e2e_env)
        check("e2e drift run exits cleanly with recorded anomaly", p_drift.returncode == 0, (p_drift.stdout + p_drift.stderr)[-800:])
        rollup_drift = json.loads((work_dir / "logs" / "inference_latest_rollup.json").read_text(encoding="utf-8"))
        lf_drift = rollup_drift.get("latest_forecast") or {}
        check("e2e drift guard skips Stage 1 predictions", lf_drift.get("stage1") == {}, str(lf_drift.get("stage1")))
        check("e2e drift guard logs feature_schema_mismatch anomaly",
              (rollup_drift.get("anomaly_counts_by_kind") or {}).get("feature_schema_mismatch", 0) >= 1,
              str(rollup_drift.get("anomaly_counts_by_kind")))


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

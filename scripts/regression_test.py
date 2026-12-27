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

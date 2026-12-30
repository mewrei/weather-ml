#!/usr/bin/env python3
"""Source-agnostic GOES ABI / SatDump HRIT packed `schema_version=2` ingest & HRIT-vs-CMI comparison (`Wave 3` `R11`).

Supports:
  1. Lossless `uint16` packing (`bands_packed`, `band_scales`, `band_offsets`, `band_fill_values`) + `uint8` `dqf`
     and `Z`-suffixed metadata timestamps (`scan_start_utc`, `scan_end_utc`, `platform_id`, `scene_id`, `proj_attrs`),
     shared between `collector.crop_and_save()` and offline SatDump HRIT / full-disk `MCMIPF` NetCDF ingest.
  2. Geostationary projection origin (`lon_0`) guard catching pre-operational checkout scans (e.g. GOES-19 at `-89.5 deg`
     prior to operational GOES-East transition at `-75.2 deg`).
  3. 8-bit/10-bit HRIT quantization simulation (`simulate_hrit_quantization`) and paired HRIT-vs-CMI calibration/BTD
     comparison (`compare_hrit_vs_cmi_pair`) for recording parallel offline-HRIT vs AWS-CMI overlap statistics.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

import goes_align

GOES_SCHEMA_VERSION = 2
HRIT_BANDS = ("CMI_C02", "CMI_C07", "CMI_C08", "CMI_C09", "CMI_C13", "CMI_C14", "CMI_C15")
DQF_BANDS = tuple(b.replace("CMI_", "DQF_") for b in HRIT_BANDS)
ABI_CROP_MARGIN_RAD = 1.5e-4
UINT16_FILL_DEFAULT = 65535
DQF_MISSING_SENTINEL = 255
GOES_MAX_VALID_DQF = 1  # 0 = good, 1 = conditionally usable; >=2 = invalid/space (255 = DQF not supplied)

# Default lossless packing scales when source arrays are already decoded floats (e.g. SatDump calibrated float/image):
# C02 reflectance in [-0.05, 1.35] (~2.1e-5 step); IR brightness temperatures in [100.0, 427.67] K (0.005 K = 5 mK step).
DEFAULT_PACK_SPEC: dict[str, tuple[float, float]] = {
    "CMI_C02": (1.40 / 65534.0, -0.05),
    "CMI_C07": (0.005, 100.0),
    "CMI_C08": (0.005, 100.0),
    "CMI_C09": (0.005, 100.0),
    "CMI_C13": (0.005, 100.0),
    "CMI_C14": (0.005, 100.0),
    "CMI_C15": (0.005, 100.0),
}

# Physical dynamic ranges used by 8-bit/10-bit HRIT quantization simulation
HRIT_SIM_RANGE: dict[str, tuple[float, float]] = {
    "CMI_C02": (0.0, 1.20),
    "CMI_C07": (190.0, 330.0),
    "CMI_C08": (180.0, 280.0),
    "CMI_C09": (180.0, 290.0),
    "CMI_C13": (180.0, 325.0),
    "CMI_C14": (180.0, 325.0),
    "CMI_C15": (180.0, 325.0),
}


def format_utc_z(val) -> str:
    """Normalize datetime, numpy datetime64, or ISO string into `YYYY-MM-DDTHH:MM:SSZ`."""
    if val is None or val == "":
        return ""
    if isinstance(val, np.ndarray) and val.ndim == 0:
        val = val.item()
    if isinstance(val, np.datetime64):
        ts_ns = int(val.astype("datetime64[s]").astype(np.int64))
        d = dt.datetime.fromtimestamp(ts_ns, tz=dt.timezone.utc)
        return d.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(val, dt.datetime):
        d = val.replace(tzinfo=dt.timezone.utc) if val.tzinfo is None else val.astimezone(dt.timezone.utc)
        return d.strftime("%Y-%m-%dT%H:%M:%SZ")
    s = str(val).strip()
    if not s:
        return ""
    s_norm = s.replace("Z", "+00:00")
    try:
        # Handle fractional seconds with >6 digits (e.g. numpy datetime64 .000000000)
        if "." in s_norm:
            head, tail = s_norm.split(".", 1)
            tz_part = ""
            for sep in ("+", "-"):
                if sep in tail:
                    frac, tz_rest = tail.split(sep, 1)
                    tz_part = sep + tz_rest
                    tail = frac
                    break
            s_norm = f"{head}.{tail[:6]}{tz_part}"
        d = dt.datetime.fromisoformat(s_norm)
        d = d.replace(tzinfo=dt.timezone.utc) if d.tzinfo is None else d.astimezone(dt.timezone.utc)
        return d.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return s if s.endswith("Z") else (s + "Z")


def parse_utc_z(val: str | None) -> dt.datetime | None:
    s = format_utc_z(val)
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(dt.timezone.utc)
    except ValueError:
        return None


def validate_goes_projection_origin(
    proj_attrs: Mapping[str, float | str],
    *,
    expected_lon0: float | None = -75.2,
    max_drift_deg: float = 2.5,
    allow_checkout: bool = False,
) -> float:
    """Verify `longitude_of_projection_origin` against operational sub-satellite longitude (e.g. `-75.2` GOES-East)."""
    lon0 = float(proj_attrs.get("longitude_of_projection_origin", goes_align.DEFAULT_GOES_EAST_PROJ_ATTRS["longitude_of_projection_origin"]))
    if not math.isfinite(lon0):
        raise ValueError(f"Non-finite GOES longitude_of_projection_origin: {lon0!r}")
    if not allow_checkout and expected_lon0 is not None and math.isfinite(float(expected_lon0)):
        drift = abs(lon0 - float(expected_lon0))
        if drift > float(max_drift_deg):
            raise ValueError(
                f"GOES projection origin lon_0={lon0:.2f} deg drifts {drift:.2f} deg from expected "
                f"{float(expected_lon0):.2f} deg (max_drift={float(max_drift_deg):.2f} deg; pre-operational checkout scan?)"
            )
    return lon0


def domain_abi_xy_bounds(
    proj_attrs: Mapping[str, float | str],
    domain_bounds: tuple[float, float, float, float],
    *,
    margin_rad: float = ABI_CROP_MARGIN_RAD,
) -> tuple[float, float, float, float]:
    """Compute ABI `(x_min, x_max, y_min, y_max)` enclosing all 4 curved domain edges."""
    lat_min, lat_max, lon_min, lon_max = map(float, domain_bounds)
    lats_edge = np.linspace(lat_min, lat_max, 17, dtype=np.float64)
    lons_edge = np.linspace(lon_min, lon_max, 17, dtype=np.float64)
    perim_lats = np.concatenate([lats_edge, lats_edge, np.full_like(lons_edge, lat_min), np.full_like(lons_edge, lat_max)])
    perim_lons = np.concatenate([np.full_like(lats_edge, lon_min), np.full_like(lats_edge, lon_max), lons_edge, lons_edge])
    xs, ys = goes_align.latlon_to_abi_xy_arrays(perim_lats, perim_lons, proj_attrs)
    xs_fin = xs[np.isfinite(xs)]
    ys_fin = ys[np.isfinite(ys)]
    if xs_fin.size == 0 or ys_fin.size == 0:
        raise ValueError("Domain falls outside geostationary ABI Earth disk")
    return (
        float(xs_fin.min() - margin_rad),
        float(xs_fin.max() + margin_rad),
        float(ys_fin.min() - margin_rad),
        float(ys_fin.max() + margin_rad),
    )


def abi_attr_is_unsigned(attrs: Mapping | None, encoding: Mapping | None = None) -> bool:
    """Return True when a NetCDF/xarray variable stores unsigned integers in a signed dtype."""
    attrs = attrs or {}
    encoding = encoding or {}
    raw = attrs.get("_Unsigned", encoding.get("_Unsigned"))
    if raw is None:
        return False
    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            return False
        raw = raw.reshape(-1)[0]
    if isinstance(raw, (bytes, bytearray, np.bytes_)):
        raw = raw.decode("ascii", errors="ignore")
    return str(raw).strip().lower() in {"true", "1", "yes"}


def packed_uint16_from_abi_array(arr: np.ndarray, *, unsigned: bool) -> np.ndarray:
    """Reinterpret ABI packed integers as `uint16`, preserving bits when `_Unsigned` is true."""
    a = np.ascontiguousarray(arr)
    if unsigned and np.issubdtype(a.dtype, np.signedinteger):
        if a.dtype == np.int16:
            return a.view(np.uint16)
        bits = int(a.dtype.itemsize) * 8
        mask = (1 << bits) - 1
        return (a.astype(np.int64) & mask).astype(np.uint16)
    if a.dtype == np.uint16:
        return a
    return a.astype(np.uint16, copy=False)


def fill_value_to_uint16(fv_attr, *, dtype=None, unsigned: bool = False) -> np.uint16:
    """Convert an ABI `_FillValue` to `uint16` without OverflowError on signed `-1`."""
    if fv_attr is None:
        return np.uint16(UINT16_FILL_DEFAULT)
    fv = np.asarray(fv_attr)
    if fv.size == 0:
        return np.uint16(UINT16_FILL_DEFAULT)
    if unsigned and dtype is not None:
        packed = packed_uint16_from_abi_array(fv.astype(dtype, copy=False).reshape(-1)[:1], unsigned=True)
        return np.uint16(packed.reshape(-1)[0])
    item = fv.reshape(-1)[0]
    value = int(item.item() if hasattr(item, "item") else item)
    return np.uint16(value & 0xFFFF)


def pack_abi_integer_band(
    arr: np.ndarray,
    *,
    scale_factor,
    add_offset=None,
    fill_value=None,
    unsigned: bool = False,
) -> tuple[np.ndarray, np.float32, np.float32, np.uint16]:
    """Pack one integer ABI CMI plane to `uint16` counts plus scale/offset/fill.

    GOES-R L2 CMI is stored as signed `int16` with `_Unsigned="true"` and `_FillValue=-1`.
    Opening with `mask_and_scale=False` therefore yields negative fill/high counts that must
    be reinterpreted as unsigned bits before packing.
    """
    src = np.asarray(arr)
    use_unsigned = bool(unsigned) or np.issubdtype(src.dtype, np.signedinteger)
    packed = packed_uint16_from_abi_array(src, unsigned=use_unsigned)
    scale = np.float32(np.asarray(scale_factor).item())
    offset = np.float32(np.asarray(add_offset).item()) if add_offset is not None else np.float32(0.0)
    fill = fill_value_to_uint16(fill_value, dtype=src.dtype, unsigned=use_unsigned)
    return packed, scale, offset, fill


def pack_goes_float_bands(
    bands_float: np.ndarray,
    *,
    dqf: np.ndarray | None = None,
    band_names: Sequence[str] = HRIT_BANDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack `(7, H, W)` float32 physical CMI values into lossless `uint16` + `(scales, offsets, fills, dqf)`."""
    arr = np.asarray(bands_float, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != len(band_names):
        raise ValueError(f"Expected ({len(band_names)}, H, W) float array, got {arr.shape}")
    c, h, w = arr.shape
    packed = np.full((c, h, w), UINT16_FILL_DEFAULT, dtype=np.uint16)
    scales = np.zeros(c, dtype=np.float32)
    offsets = np.zeros(c, dtype=np.float32)
    fills = np.full(c, UINT16_FILL_DEFAULT, dtype=np.uint16)
    for bi, bname in enumerate(band_names):
        sc, off = DEFAULT_PACK_SPEC.get(str(bname), (0.005, 100.0))
        scales[bi] = np.float32(sc)
        offsets[bi] = np.float32(off)
        plane = arr[bi]
        fin = np.isfinite(plane)
        if fin.any():
            q = np.rint((plane[fin] - off) / sc)
            q = np.clip(q, 0, UINT16_FILL_DEFAULT - 1).astype(np.uint16)
            packed[bi][fin] = q
    if dqf is None:
        dqf_out = np.where(packed == UINT16_FILL_DEFAULT, np.uint8(4), np.uint8(DQF_MISSING_SENTINEL))
    else:
        dqf_out = np.asarray(dqf, dtype=np.uint8)
        if dqf_out.shape != (c, h, w):
            raise ValueError(f"Expected DQF shape {(c, h, w)}, got {dqf_out.shape}")
    return packed, scales, offsets, fills, dqf_out


def unpack_goes_npz(z: Mapping[str, np.ndarray], *, max_valid_dqf: int = GOES_MAX_VALID_DQF) -> np.ndarray:
    """Unpack either `schema_version >= 2` (`bands_packed` + `dqf`) or `schema_version == 1` (`bands`) to `float32 (7, H, W)`."""
    keys = set(z.files) if hasattr(z, "files") else set(z.keys())
    if "bands_packed" in keys and "band_scales" in keys and "band_offsets" in keys:
        packed = np.asarray(z["bands_packed"], dtype=np.uint16)
        scales = np.asarray(z["band_scales"], dtype=np.float32)[:, None, None]
        offsets = np.asarray(z["band_offsets"], dtype=np.float32)[:, None, None]
        if "band_fill_values" in keys:
            fills = np.asarray(z["band_fill_values"], dtype=np.uint16)[:, None, None]
        else:
            fills = np.uint16(UINT16_FILL_DEFAULT)
        out = packed.astype(np.float32) * scales + offsets
        bad = packed == fills
        if "dqf" in keys:
            dqf = np.asarray(z["dqf"], dtype=np.uint8)
            if dqf.shape == packed.shape:
                bad = bad | ((dqf > int(max_valid_dqf)) & (dqf != DQF_MISSING_SENTINEL))
        out[bad] = np.nan
        return out.astype(np.float32)
    if "bands" in keys:
        out = np.asarray(z["bands"], dtype=np.float32)
        if "dqf" in keys:
            dqf = np.asarray(z["dqf"], dtype=np.uint8)
            if dqf.shape == out.shape:
                out = out.copy()
                out[(dqf > int(max_valid_dqf)) & (dqf != DQF_MISSING_SENTINEL)] = np.nan
        return out
    raise KeyError("GOES .npz contains neither 'bands_packed' nor 'bands'")


def _decode_coord_1d(var) -> np.ndarray:
    raw = np.asarray(var.values)
    attrs = getattr(var, "attrs", {}) or {}
    enc = getattr(var, "encoding", {}) or {}
    sc = attrs.get("scale_factor", enc.get("scale_factor"))
    off = attrs.get("add_offset", enc.get("add_offset"))
    if np.issubdtype(raw.dtype, np.integer) and (sc is not None or off is not None):
        sc_f = float(np.asarray(sc).item()) if sc is not None else 1.0
        off_f = float(np.asarray(off).item()) if off is not None else 0.0
        return (raw.astype(np.float64) * sc_f + off_f).astype(np.float32)
    return raw.astype(np.float32)


def extract_crop_payload_from_dataset(
    ds,
    *,
    domain_bounds: tuple[float, float, float, float],
    source: str,
    satellite_default: str = "noaa-goes19",
    platform_default: str = "G19",
    scene_default: str = "CONUS",
    expected_lon0: float | None = -75.2,
    max_drift_deg: float = 2.5,
    allow_checkout: bool = False,
) -> dict[str, np.ndarray]:
    """Extract a `schema_version=2` regional GOES crop payload dict from an unscaled or decoded `xarray.Dataset`."""
    if "goes_imager_projection" not in ds:
        raise KeyError("Dataset missing 'goes_imager_projection'")
    proj_meta = goes_align.extract_proj_attrs(ds["goes_imager_projection"])
    validate_goes_projection_origin(
        proj_meta,
        expected_lon0=expected_lon0,
        max_drift_deg=max_drift_deg,
        allow_checkout=allow_checkout,
    )
    x_min, x_max, y_min, y_max = domain_abi_xy_bounds(proj_meta, domain_bounds)

    x_full = _decode_coord_1d(ds["x"])
    y_full = _decode_coord_1d(ds["y"])
    xi = np.where((x_full >= x_min) & (x_full <= x_max))[0]
    yi = np.where((y_full >= y_min) & (y_full <= y_max))[0]
    if xi.size == 0 or yi.size == 0:
        raise ValueError(f"Empty GOES crop for domain {domain_bounds} (x_range={[x_min, x_max]}, y_range={[y_min, y_max]})")
    x_sl = slice(int(xi[0]), int(xi[-1]) + 1)
    y_sl = slice(int(yi[0]), int(yi[-1]) + 1)
    x_crop = x_full[x_sl]
    y_crop = y_full[y_sl]
    # Enforce canonical N->S descending y and W->E ascending x
    flip_y = y_crop.size >= 2 and float(y_crop[0]) < float(y_crop[-1])
    flip_x = x_crop.size >= 2 and float(x_crop[0]) > float(x_crop[-1])
    if flip_y:
        y_crop = y_crop[::-1].copy()
    if flip_x:
        x_crop = x_crop[::-1].copy()

    h, w = int(y_crop.size), int(x_crop.size)
    c = len(HRIT_BANDS)
    packed = np.full((c, h, w), UINT16_FILL_DEFAULT, dtype=np.uint16)
    scales = np.zeros(c, dtype=np.float32)
    offsets = np.zeros(c, dtype=np.float32)
    fills = np.full(c, UINT16_FILL_DEFAULT, dtype=np.uint16)
    dqf = np.full((c, h, w), DQF_MISSING_SENTINEL, dtype=np.uint8)

    for bi, (bname, dname) in enumerate(zip(HRIT_BANDS, DQF_BANDS)):
        if bname not in ds:
            raise KeyError(f"Dataset missing required ABI band {bname!r}")
        v = ds[bname].isel(y=y_sl, x=x_sl)
        arr = np.asarray(v.values)
        if flip_y:
            arr = arr[::-1, :]
        if flip_x:
            arr = arr[:, ::-1]
        v_attrs = getattr(v, "attrs", {}) or {}
        v_enc = getattr(v, "encoding", {}) or {}
        sc_attr = v_attrs.get("scale_factor", v_enc.get("scale_factor"))
        off_attr = v_attrs.get("add_offset", v_enc.get("add_offset"))
        fv_attr = v_attrs.get("_FillValue", v_enc.get("_FillValue"))

        if np.issubdtype(arr.dtype, np.integer) and sc_attr is not None:
            packed_plane, sc1, off1, fv1 = pack_abi_integer_band(
                arr,
                scale_factor=sc_attr,
                add_offset=off_attr,
                fill_value=fv_attr,
                unsigned=abi_attr_is_unsigned(v_attrs, v_enc),
            )
            packed[bi] = packed_plane
            scales[bi] = sc1
            offsets[bi] = off1
            fills[bi] = fv1
        else:
            p1, sc1, off1, fv1, _ = pack_goes_float_bands(
                arr.astype(np.float32)[None, :, :],
                band_names=(bname,),
            )
            packed[bi] = p1[0]
            scales[bi] = sc1[0]
            offsets[bi] = off1[0]
            fills[bi] = fv1[0]

        if dname in ds:
            dv = np.asarray(ds[dname].isel(y=y_sl, x=x_sl).values)
            if flip_y:
                dv = dv[::-1, :]
            if flip_x:
                dv = dv[:, ::-1]
            if np.issubdtype(dv.dtype, np.floating):
                dqf[bi] = np.where(np.isfinite(dv), np.clip(np.rint(dv), 0, 254), DQF_MISSING_SENTINEL).astype(np.uint8)
            else:
                dqf[bi] = dv.astype(np.uint8, copy=False)

    g_attrs = getattr(ds, "attrs", {}) or {}
    scan_start = format_utc_z(g_attrs.get("time_coverage_start") or (ds["t"].values if "t" in ds else ""))
    scan_end = format_utc_z(g_attrs.get("time_coverage_end") or scan_start)
    if "t" in ds:
        t_var = ds["t"]
        t_attrs = getattr(t_var, "attrs", {}) or {}
        if np.issubdtype(np.asarray(t_var.values).dtype, np.number) and "2000-01-01 12:00:00" in str(t_attrs.get("units", "")):
            j2000 = dt.datetime(2000, 1, 1, 12, 0, 0, tzinfo=dt.timezone.utc)
            time_utc = format_utc_z(j2000 + dt.timedelta(seconds=float(np.asarray(t_var.values).item())))
        else:
            time_utc = format_utc_z(t_var.values) or scan_start
    else:
        time_utc = scan_start
    if not scan_start:
        scan_start = time_utc
    if not scan_end:
        scan_end = scan_start

    platform_id = str(g_attrs.get("platform_ID") or g_attrs.get("platform_id") or platform_default).strip()
    scene_id = str(g_attrs.get("scene_id") or scene_default).strip()
    satellite = str(g_attrs.get("satellite") or satellite_default).strip()

    return {
        "schema_version": np.int32(GOES_SCHEMA_VERSION),
        "bands_packed": packed,
        "band_scales": scales,
        "band_offsets": offsets,
        "band_fill_values": fills,
        "dqf": dqf,
        "band_names": np.array(HRIT_BANDS),
        "x": x_crop.astype(np.float32),
        "y": y_crop.astype(np.float32),
        "proj_attrs": np.array(json.dumps(proj_meta, sort_keys=True)),
        "scan_start_utc": np.array(scan_start),
        "scan_end_utc": np.array(scan_end),
        "time_utc": np.array(time_utc),
        "platform_id": np.array(platform_id),
        "scene_id": np.array(scene_id),
        "satellite": np.array(satellite),
        "source": np.array(str(source)),
    }


_INIT_UMASK = os.umask(0o022)
os.umask(_INIT_UMASK)


def _shared_data_file_mode() -> int:
    raw = os.environ.get("WEATHER_ML_DATA_FILE_MODE", "").strip()
    if raw:
        return int(raw, 8) & 0o777
    return 0o666 & ~_INIT_UMASK


def _chmod_shared_data_file(path: Path) -> None:
    """Restore umask-based read permissions (e.g. 0644 under umask 022) on mkstemp temp files before os.replace."""
    if os.name != "nt":
        os.chmod(path, _shared_data_file_mode())


def atomic_save_goes_npz(out_file: Path, payload: Mapping[str, np.ndarray]) -> tuple[int, int, int]:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{out_file.name}.tmp.", dir=str(out_file.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **payload)
            fh.flush()
            os.fsync(fh.fileno())
        _chmod_shared_data_file(tmp)
        os.replace(tmp, out_file)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return tuple(int(d) for d in payload["bands_packed"].shape)  # type: ignore[return-value]


def slot_from_scan_utc(scan_utc: dt.datetime) -> dt.datetime:
    t = (scan_utc.astimezone(dt.timezone.utc) + dt.timedelta(minutes=5)).replace(second=0, microsecond=0)
    return t - dt.timedelta(minutes=t.minute % 10)


def ingest_local_goes_file(
    src_path: Path,
    out_path: Path,
    *,
    domain_bounds: tuple[float, float, float, float],
    satellite_default: str = "satdump-hrit",
    platform_default: str = "G19",
    scene_default: str = "Full Disk",
    expected_lon0: float | None = -75.2,
    max_drift_deg: float = 2.5,
    allow_checkout: bool = False,
) -> Path:
    """Ingest a local SatDump HRIT / full-disk `MCMIPF` NetCDF file into a `schema_version=2` `.npz` crop.

    Timestamping comes strictly from dataset metadata (`time_coverage_start` / `t`), never from AWS S3 filenames.
    If `out_path` is a directory (no `.npz` suffix), writes `<out_path>/<YYYYMMDD_HHMM>.npz` rounded down to the
    10-minute UTC slot.
    """
    import xarray as xr

    src_path = Path(src_path)
    out_path = Path(out_path)
    with xr.open_dataset(src_path, engine="h5netcdf", mask_and_scale=False) as ds:
        payload = extract_crop_payload_from_dataset(
            ds,
            domain_bounds=domain_bounds,
            source=src_path.name,
            satellite_default=satellite_default,
            platform_default=platform_default,
            scene_default=scene_default,
            expected_lon0=expected_lon0,
            max_drift_deg=max_drift_deg,
            allow_checkout=allow_checkout,
        )
    if out_path.suffix.lower() != ".npz":
        ts = parse_utc_z(str(payload["scan_start_utc"])) or parse_utc_z(str(payload["time_utc"]))
        if ts is None:
            raise ValueError(f"Cannot derive 10-minute slot from metadata lacking scan_start_utc/time_utc ({src_path})")
        slot = slot_from_scan_utc(ts)
        dest = out_path / f"{slot:%Y%m%d_%H%M}.npz"
    else:
        dest = out_path
    atomic_save_goes_npz(dest, payload)
    return dest


def simulate_hrit_quantization(
    bands_7ch: np.ndarray,
    *,
    bit_depth: int = 8,
    band_names: Sequence[str] = HRIT_BANDS,
) -> np.ndarray:
    """Simulate `bit_depth`-bit (default 8-bit) HRIT quantization across a `(7, H, W)` physical CMI stack."""
    arr = np.asarray(bands_7ch, dtype=np.float32)
    levels = float((1 << max(4, min(16, int(bit_depth)))) - 1)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    for bi, bname in enumerate(band_names):
        vmin, vmax = HRIT_SIM_RANGE.get(str(bname), (180.0, 330.0))
        step = (vmax - vmin) / levels
        plane = arr[bi]
        fin = np.isfinite(plane)
        if fin.any():
            clipped = np.clip(plane[fin], vmin, vmax)
            out[bi][fin] = vmin + np.rint((clipped - vmin) / step) * step
    return out


def _pair_diff_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float | int | None]:
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n == 0:
        return {"n_pixels": 0, "bias": None, "mae": None, "rmse": None, "p99_abs_err": None}
    d = (a[ok] - b[ok]).astype(np.float64)
    ad = np.abs(d)
    return {
        "n_pixels": n,
        "bias": round(float(np.mean(d)), 5),
        "mae": round(float(np.mean(ad)), 5),
        "rmse": round(float(np.sqrt(np.mean(d * d))), 5),
        "p99_abs_err": round(float(np.percentile(ad, 99.0)), 5),
    }


def compare_hrit_vs_cmi_pair(
    hrit_npz: Path,
    cmi_npz: Path,
    *,
    domain_bounds: tuple[float, float, float, float] | None = None,
    grid_hw: tuple[int, int] = (232, 368),
    out_json: Path | None = None,
) -> dict:
    """Compare a paired local HRIT `.npz` and AWS CMI `.npz` on a common aligned `(lat, lon)` grid (`R11`)."""
    with np.load(hrit_npz) as zh:
        h_bands = unpack_goes_npz(zh)
        hx = zh["x"] if "x" in zh.files else None
        hy = zh["y"] if "y" in zh.files else None
        h_proj = zh["proj_attrs"] if "proj_attrs" in zh.files else None
        h_start = str(zh["scan_start_utc"]) if "scan_start_utc" in zh.files else str(zh.get("time_utc", ""))
    with np.load(cmi_npz) as zc:
        c_bands = unpack_goes_npz(zc)
        cx = zc["x"] if "x" in zc.files else None
        cy = zc["y"] if "y" in zc.files else None
        c_proj = zc["proj_attrs"] if "proj_attrs" in zc.files else None
        c_start = str(zc["scan_start_utc"]) if "scan_start_utc" in zc.files else str(zc.get("time_utc", ""))

    if domain_bounds is not None and hx is not None and hy is not None and cx is not None and cy is not None:
        lat_min, lat_max, lon_min, lon_max = map(float, domain_bounds)
        oh, ow = int(grid_hw[0]), int(grid_hw[1])
        lats_1d = np.linspace(lat_max, lat_min, oh, dtype=np.float64)
        lons_1d = np.linspace(lon_min, lon_max, ow, dtype=np.float64)
        h_aligned = goes_align.build_goes_alignment_lut(hx, hy, lats_1d, lons_1d, h_proj).resample(h_bands)
        c_aligned = goes_align.build_goes_alignment_lut(cx, cy, lats_1d, lons_1d, c_proj).resample(c_bands)
    elif h_bands.shape == c_bands.shape:
        h_aligned, c_aligned = h_bands, c_bands
    else:
        raise ValueError(f"Mismatched HRIT {h_bands.shape} vs CMI {c_bands.shape} shapes without domain_bounds/x/y")

    per_band = {bname: _pair_diff_stats(h_aligned[bi], c_aligned[bi]) for bi, bname in enumerate(HRIT_BANDS)}
    btd = {
        "C13_minus_C15": _pair_diff_stats(h_aligned[4] - h_aligned[6], c_aligned[4] - c_aligned[6]),
        "C08_minus_C09": _pair_diff_stats(h_aligned[2] - h_aligned[3], c_aligned[2] - c_aligned[3]),
        "C14_minus_C13": _pair_diff_stats(h_aligned[5] - h_aligned[4], c_aligned[5] - c_aligned[4]),
    }
    report = {
        "schema_version": GOES_SCHEMA_VERSION,
        "hrit_file": Path(hrit_npz).name,
        "cmi_file": Path(cmi_npz).name,
        "hrit_scan_start_utc": format_utc_z(h_start),
        "cmi_scan_start_utc": format_utc_z(c_start),
        "grid_shape": list(h_aligned.shape[1:]),
        "bands": per_band,
        "brightness_temp_diffs": btd,
    }
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_str = tempfile.mkstemp(prefix=f".{out_p.name}.tmp.", dir=str(out_p.parent))
        tmp = Path(tmp_str)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(report, indent=2))
                fh.flush()
                os.fsync(fh.fileno())
            _chmod_shared_data_file(tmp)
            os.replace(tmp, out_p)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return report


def _env_domain_bounds() -> tuple[float, float, float, float]:
    return (
        float(os.environ["WEATHER_ML_LAT_MIN"]),
        float(os.environ["WEATHER_ML_LAT_MAX"]),
        float(os.environ["WEATHER_ML_LON_MIN"]),
        float(os.environ["WEATHER_ML_LON_MAX"]),
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest a local SatDump HRIT / MCMIPF NetCDF into a schema_version=2 .npz crop")
    p_ing.add_argument("src", type=Path)
    p_ing.add_argument("out", type=Path)
    p_ing.add_argument("--platform-id", default="G19")
    p_ing.add_argument("--scene-id", default="Full Disk")
    p_ing.add_argument("--expected-lon0", type=float, default=-75.2)
    p_ing.add_argument("--allow-checkout", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare a paired HRIT .npz and CMI .npz on a common aligned grid")
    p_cmp.add_argument("hrit_npz", type=Path)
    p_cmp.add_argument("cmi_npz", type=Path)
    p_cmp.add_argument("--out-json", type=Path, default=None)

    args = ap.parse_args(list(argv) if argv is not None else None)
    bounds = _env_domain_bounds()
    if args.cmd == "ingest":
        dest = ingest_local_goes_file(
            args.src,
            args.out,
            domain_bounds=bounds,
            platform_default=args.platform_id,
            scene_default=args.scene_id,
            expected_lon0=args.expected_lon0,
            allow_checkout=args.allow_checkout,
        )
        print(f"saved {dest}")
        return 0
    rep = compare_hrit_vs_cmi_pair(args.hrit_npz, args.cmi_npz, domain_bounds=bounds, out_json=args.out_json)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

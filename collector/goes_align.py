"""Shared GOES-R ABI fixed-grid -> regular lat/lon alignment lookup table (`Wave 2c` `#7` / `R8`).

Pure-NumPy implementation shared between:
  - `collector/` (AWS ABI L2 CMI crops and future local SatDump GOES HRIT ingest)
  - `trainer/src/` (aligning 7-band GOES crops onto the exact `(OUT_H, OUT_W)` MRMS target grid)

Replaces linear scan-angle box stretching with an exact geodetic `(lat, lon) -> ABI (x, y)`
bilinear resampling lookup table so cloud tops and radar echoes share identical pixel coordinates.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_GOES_EAST_PROJ_ATTRS: dict[str, Any] = {
    "grid_mapping_name": "geostationary",
    "semi_major_axis": 6378137.0,
    "semi_minor_axis": 6356752.31414,
    "perspective_point_height": 35786023.0,
    "longitude_of_projection_origin": -75.0,
    "sweep_angle_axis": "x",
}


def extract_proj_attrs(proj: Any = None) -> dict[str, Any]:
    """Normalize GOES imager projection attributes from an xarray var, dict, JSON string, or ndarray."""
    out = dict(DEFAULT_GOES_EAST_PROJ_ATTRS)
    raw: Any = proj
    if raw is None:
        return out
    if hasattr(raw, "attrs") and isinstance(raw.attrs, dict):
        raw = raw.attrs
    elif isinstance(raw, np.ndarray):
        if raw.ndim == 0:
            raw = raw.item()
        elif raw.size == 1:
            raw = raw.reshape(-1)[0]
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("{"):
            try:
                raw = json.loads(s)
            except Exception:
                raw = {}
        else:
            raw = {}
    if isinstance(raw, dict):
        for k in (
            "semi_major_axis",
            "semi_minor_axis",
            "perspective_point_height",
            "longitude_of_projection_origin",
        ):
            if k in raw and raw[k] is not None:
                try:
                    out[k] = float(raw[k])
                except (TypeError, ValueError):
                    pass
        if "sweep_angle_axis" in raw and raw["sweep_angle_axis"]:
            out["sweep_angle_axis"] = str(raw["sweep_angle_axis"])
    return out


def latlon_to_abi_xy_arrays(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    proj: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized GOES-R PUG geodetic `(lat_deg, lon_deg)` -> ABI fixed-grid scan angles `(x, y)` in radians."""
    attrs = extract_proj_attrs(proj)
    r_eq = float(attrs["semi_major_axis"])
    r_pol = float(attrs["semi_minor_axis"])
    h = float(attrs["perspective_point_height"])
    lon_0 = np.deg2rad(float(attrs["longitude_of_projection_origin"]))
    H = r_eq + h
    e2 = 1.0 - (r_pol / r_eq) ** 2

    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    phi_c = np.arctan((r_pol ** 2 / r_eq ** 2) * np.tan(lat))
    cos_phi = np.cos(phi_c)
    sin_phi = np.sin(phi_c)
    r_c = r_pol / np.sqrt(1.0 - e2 * (cos_phi ** 2))

    sx = H - r_c * cos_phi * np.cos(lon - lon_0)
    sy = -r_c * cos_phi * np.sin(lon - lon_0)
    sz = r_c * sin_phi

    # Visibility guard: points beyond the geostationary Earth limb map to NaN
    vis = (H * (H - sx)) >= (sy * sy + (r_eq ** 2 / r_pol ** 2) * (sz * sz))
    rs = np.sqrt(np.maximum(sx * sx + sy * sy + sz * sz, 1e-12))
    sin_x = np.clip(-sy / rs, -1.0, 1.0)
    x = np.where(vis, np.arcsin(sin_x), np.nan)
    y = np.where(vis & (np.abs(sx) > 1e-12), np.arctan2(sz, sx), np.nan)
    return x, y


def latlon_to_abi_xy(lat_deg: float, lon_deg: float, proj: Any = None) -> tuple[float, float]:
    """Scalar GOES-R PUG exact geodetic `(lat, lon)` -> ABI fixed-grid scan angles `(x, y)` in radians."""
    x, y = latlon_to_abi_xy_arrays(float(lat_deg), float(lon_deg), proj)
    return float(np.asarray(x).item()), float(np.asarray(y).item())


def target_latlon_axes(
    out_h: int,
    out_w: int,
    nlat: int,
    nlon: int,
    lat0: float,
    lon0: float,
    step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D `(lats_1d, lons_1d)` cell centers on `(out_h, out_w)` co-registered with pooled MRMS grids."""
    nat_i = (np.arange(int(out_h), dtype=np.float64) + 0.5) * (float(nlat) / float(out_h)) - 0.5
    nat_j = (np.arange(int(out_w), dtype=np.float64) + 0.5) * (float(nlon) / float(out_w)) - 0.5
    lats_1d = float(lat0) - float(step) * nat_i
    lons_1d = float(lon0) + float(step) * nat_j
    return lats_1d, lons_1d


def _axis_continuous_index(coord_1d: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map `query` scan angles onto continuous 0..N-1 indices along monotonic 1D `coord_1d` (asc or desc)."""
    c = np.asarray(coord_1d, dtype=np.float64).reshape(-1)
    n = c.size
    q = np.asarray(query, dtype=np.float64)
    if n <= 1:
        tol = 1e-4
        ok = np.isfinite(q) & (np.abs(q - (c[0] if n == 1 else 0.0)) <= tol)
        return np.zeros_like(q, dtype=np.float32), ok
    step_est = abs(float(c[-1] - c[0])) / max(1, n - 1)
    tol = 0.55 * step_est
    idx_grid = np.arange(n, dtype=np.float64)
    if c[0] <= c[-1]:
        ok = np.isfinite(q) & (q >= c[0] - tol) & (q <= c[-1] + tol)
        f = np.interp(np.nan_to_num(q, nan=c[0]), c, idx_grid)
    else:
        c_neg = -c
        q_neg = -q
        ok = np.isfinite(q) & (q <= c[0] + tol) & (q >= c[-1] - tol)
        f = np.interp(np.nan_to_num(q_neg, nan=c_neg[0]), c_neg, idx_grid)
    return np.clip(f, 0.0, float(n - 1)).astype(np.float32), ok


@dataclass(frozen=True)
class GoesAlignmentLUT:
    """Precomputed NaN-aware bilinear lookup table mapping `(H_src, W_src)` ABI scan angles -> `(OUT_H, OUT_W)`."""

    src_h: int
    src_w: int
    out_h: int
    out_w: int
    iy0: np.ndarray
    iy1: np.ndarray
    wy: np.ndarray
    ix0: np.ndarray
    ix1: np.ndarray
    wx: np.ndarray
    in_bounds: np.ndarray

    def resample(self, bands: np.ndarray) -> np.ndarray:
        """Bilinearly resample `(C, H_src, W_src)` or `(H_src, W_src)` ABI array onto `(..., out_h, out_w)`."""
        arr = np.asarray(bands, dtype=np.float32)
        squeeze = arr.ndim == 2
        if squeeze:
            arr = arr[None]
        if arr.shape[1:] != (self.src_h, self.src_w):
            raise ValueError(f"Expected source shape {(self.src_h, self.src_w)}, got {arr.shape[1:]}")

        v00 = arr[:, self.iy0, self.ix0]
        v01 = arr[:, self.iy0, self.ix1]
        v10 = arr[:, self.iy1, self.ix0]
        v11 = arr[:, self.iy1, self.ix1]

        w00 = ((1.0 - self.wy) * (1.0 - self.wx))[None]
        w01 = ((1.0 - self.wy) * self.wx)[None]
        w10 = (self.wy * (1.0 - self.wx))[None]
        w11 = (self.wy * self.wx)[None]

        f00 = np.isfinite(v00)
        f01 = np.isfinite(v01)
        f10 = np.isfinite(v10)
        f11 = np.isfinite(v11)

        wsum = (
            np.where(f00, w00, 0.0)
            + np.where(f01, w01, 0.0)
            + np.where(f10, w10, 0.0)
            + np.where(f11, w11, 0.0)
        )
        num = (
            np.where(f00, v00 * w00, 0.0)
            + np.where(f01, v01 * w01, 0.0)
            + np.where(f10, v10 * w10, 0.0)
            + np.where(f11, v11 * w11, 0.0)
        )
        valid = self.in_bounds[None] & (wsum > 1e-6)
        out = np.where(valid, num / np.maximum(wsum, 1e-6), np.nan).astype(np.float32)
        return out[0] if squeeze else out


_LUT_CACHE: dict[tuple, GoesAlignmentLUT] = {}
_LUT_LOCK = threading.Lock()


def build_goes_alignment_lut(
    x_1d: np.ndarray,
    y_1d: np.ndarray,
    lats_1d: np.ndarray,
    lons_1d: np.ndarray,
    proj: Any = None,
) -> GoesAlignmentLUT:
    """Build or fetch a cached `GoesAlignmentLUT` for 1D ABI scan angles `(x_1d, y_1d)` and target lat/lon axes."""
    xv = np.asarray(x_1d, dtype=np.float64).reshape(-1)
    yv = np.asarray(y_1d, dtype=np.float64).reshape(-1)
    la = np.asarray(lats_1d, dtype=np.float64).reshape(-1)
    lo = np.asarray(lons_1d, dtype=np.float64).reshape(-1)
    attrs = extract_proj_attrs(proj)
    ckey = (
        xv.size,
        round(float(xv[0]), 7) if xv.size else 0.0,
        round(float(xv[-1]), 7) if xv.size else 0.0,
        yv.size,
        round(float(yv[0]), 7) if yv.size else 0.0,
        round(float(yv[-1]), 7) if yv.size else 0.0,
        la.size,
        round(float(la[0]), 6) if la.size else 0.0,
        round(float(la[-1]), 6) if la.size else 0.0,
        lo.size,
        round(float(lo[0]), 6) if lo.size else 0.0,
        round(float(lo[-1]), 6) if lo.size else 0.0,
        round(float(attrs["semi_major_axis"]), 2),
        round(float(attrs["semi_minor_axis"]), 2),
        round(float(attrs["perspective_point_height"]), 2),
        round(float(attrs["longitude_of_projection_origin"]), 4),
    )
    with _LUT_LOCK:
        cached = _LUT_CACHE.get(ckey)
        if cached is not None:
            return cached

    lat_2d, lon_2d = np.meshgrid(la, lo, indexing="ij")
    tx, ty = latlon_to_abi_xy_arrays(lat_2d, lon_2d, attrs)
    fy, oky = _axis_continuous_index(yv, ty)
    fx, okx = _axis_continuous_index(xv, tx)

    iy0 = np.floor(fy).astype(np.int32)
    ix0 = np.floor(fx).astype(np.int32)
    iy1 = np.minimum(iy0 + 1, max(0, yv.size - 1)).astype(np.int32)
    ix1 = np.minimum(ix0 + 1, max(0, xv.size - 1)).astype(np.int32)
    wy = (fy - iy0).astype(np.float32)
    wx = (fx - ix0).astype(np.float32)
    in_b = (oky & okx).astype(bool)

    lut = GoesAlignmentLUT(
        src_h=int(yv.size),
        src_w=int(xv.size),
        out_h=int(la.size),
        out_w=int(lo.size),
        iy0=iy0,
        iy1=iy1,
        wy=wy,
        ix0=ix0,
        ix1=ix1,
        wx=wx,
        in_bounds=in_b,
    )
    with _LUT_LOCK:
        if len(_LUT_CACHE) >= 32:
            _LUT_CACHE.clear()
        _LUT_CACHE[ckey] = lut
    return lut

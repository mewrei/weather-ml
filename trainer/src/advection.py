"""Pure-NumPy semi-Lagrangian radar advection baseline for weather-ML (Wave 2a.1).

Estimates 2D storm motion from consecutive radar reflectivity frames using zero-padded
FFT cross-correlation with sub-pixel parabolic peak fitting plus coarse-tile damped
Lucas-Kanade optical-flow refinement, then extrapolates reflectivity and precipitation
rate forward via 2-step midpoint semi-Lagrangian backward advection.

Shared by `train_weather.py` and `infer_live.py` with zero extra runtime dependencies
beyond NumPy so `requirements.lock.txt` and CPU-only live inference remain untouched.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

MAX_STORM_SPEED_KMH = 135.0
ECHO_MIN_DBZ = 5.0
MIN_ECHO_PIXELS = 6
MIN_CORR_QUALITY = 0.15


def grid_km_per_pixel(
    out_h: int,
    out_w: int,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    site_lat: float,
) -> tuple[float, float]:
    """Approximate (km_per_px_y, km_per_px_x) on the resized `(out_h, out_w)` radar grid."""
    h = max(int(out_h), 1)
    w = max(int(out_w), 1)
    km_y = max(abs(float(lat_max) - float(lat_min)) * 111.0 / h, 0.05)
    cos_lat = max(math.cos(math.radians(float(site_lat))), 0.1)
    km_x = max(abs(float(lon_max) - float(lon_min)) * 111.0 * cos_lat / w, 0.05)
    return float(km_y), float(km_x)


def _box_smooth_2d(a: np.ndarray, radius: int = 1) -> np.ndarray:
    """Fast separable symmetric box smoothing in pure NumPy (no SciPy required)."""
    if radius <= 0 or min(a.shape) < 3:
        return a.astype(np.float32, copy=False)
    k = 2 * radius + 1
    pad_y = np.pad(a.astype(np.float32, copy=False), ((radius, radius), (0, 0)), mode="edge")
    cs_y = np.cumsum(np.pad(pad_y, ((1, 0), (0, 0)), mode="constant"), axis=0, dtype=np.float64)
    sm_y = (cs_y[k:, :] - cs_y[:-k, :]) / float(k)
    pad_x = np.pad(sm_y, ((0, 0), (radius, radius)), mode="edge")
    cs_x = np.cumsum(np.pad(pad_x, ((0, 0), (1, 0)), mode="constant"), axis=1, dtype=np.float64)
    return ((cs_x[:, k:] - cs_x[:, :-k]) / float(k)).astype(np.float32)


def _parabolic_subpixel_offset(v_minus: float, v_center: float, v_plus: float) -> float:
    """1D 3-point parabolic peak offset in [-0.5, 0.5]."""
    denom = 2.0 * (v_minus - 2.0 * v_center + v_plus)
    if abs(denom) < 1e-12:
        return 0.0
    delta = (v_minus - v_plus) / denom
    if not math.isfinite(delta):
        return 0.0
    return float(max(-0.5, min(0.5, delta)))


def _bilinear_sample_with_validity(
    field: np.ndarray,
    dep_y: np.ndarray,
    dep_x: np.ndarray,
    *,
    oob_mode: str = "clamp",
) -> tuple[np.ndarray, np.ndarray]:
    """Validity-aware bilinear sampling of `field` at `(dep_y, dep_x)` coordinates.

    When `oob_mode == "zero"`, pads `field` with a 1-pixel exterior ring of `0.0` clear air so
    echoes touching an upwind border do not smear inward and exiting storms leave the domain
    cleanly while keeping covered target pixels finite. When `oob_mode == "clamp"`, clamps
    coordinates to `[0, H-1] x [0, W-1]` (used for velocity field upsampling).
    """
    if oob_mode == "zero":
        work = np.pad(field.astype(np.float32, copy=False), ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
        valid = np.pad(np.isfinite(field), ((1, 1), (1, 1)), mode="constant", constant_values=True)
        sy = dep_y + np.float32(1.0)
        sx = dep_x + np.float32(1.0)
    else:
        work = field.astype(np.float32, copy=False)
        valid = np.isfinite(field)
        sy = dep_y
        sx = dep_x

    h, w = work.shape
    y = np.clip(sy, 0.0, float(max(h - 1, 0)))
    x = np.clip(sx, 0.0, float(max(w - 1, 0)))

    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)

    wy = (y - y0).astype(np.float32)
    wx = (x - x0).astype(np.float32)

    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx

    clean = np.where(valid, work, 0.0).astype(np.float32)
    v_f = valid.astype(np.float32)

    vsum = (
        w00 * v_f[y0, x0]
        + w01 * v_f[y0, x1]
        + w10 * v_f[y1, x0]
        + w11 * v_f[y1, x1]
    )
    fsum = (
        w00 * clean[y0, x0]
        + w01 * clean[y0, x1]
        + w10 * clean[y1, x0]
        + w11 * clean[y1, x1]
    )
    if oob_mode == "zero":
        # Smoothly taper partial/outside-coverage departure points toward 0.0 clear air
        # rather than returning NaN and falling back to unshifted t0 border echoes.
        # Intentional: unseen inflow is assumed to be clear air (0 dBZ); this biases the advection
        # baseline low (never fabricates echoes) near coverage edges and is applied only to in-coverage output pixels.
        out = np.where(vsum >= 0.5, fsum / np.maximum(vsum, 1e-6), fsum).astype(np.float32)
    else:
        out = np.where(vsum >= 0.5, fsum / np.maximum(vsum, 1e-6), np.nan).astype(np.float32)
    return out, vsum


def _ResizeBilinear2D(small: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinearly upsample a small `(th, tw)` coarse velocity tile array to `(out_h, out_w)`."""
    th, tw = small.shape
    if th == 1 and tw == 1:
        return np.full((out_h, out_w), float(small[0, 0]), dtype=np.float32)
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * (th / float(out_h)) - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * (tw / float(out_w)) - 0.5
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    sampled, _ = _bilinear_sample_with_validity(small.astype(np.float32), yy, xx, oob_mode="clamp")
    return np.nan_to_num(sampled, nan=0.0).astype(np.float32)


def _cap_velocity_pair(
    vy_px_min: float,
    vx_px_min: float,
    km_per_px_y: float,
    km_per_px_x: float,
    max_speed_kmh: float,
) -> tuple[float, float]:
    """Radially cap a scalar `(vy, vx)` velocity vector (in px/min) to `max_speed_kmh`."""
    max_km_min = max(0.0, float(max_speed_kmh)) / 60.0
    spd_km_min = math.hypot(float(vy_px_min) * float(km_per_px_y), float(vx_px_min) * float(km_per_px_x))
    if spd_km_min > max_km_min and spd_km_min > 1e-9:
        sc = max_km_min / spd_km_min
        return float(vy_px_min * sc), float(vx_px_min * sc)
    return float(vy_px_min), float(vx_px_min)


def estimate_radar_motion(
    prev_refl: np.ndarray | None,
    curr_refl: np.ndarray | None,
    dt_min: float | None,
    *,
    km_per_px_y: float = 2.2,
    km_per_px_x: float = 2.0,
    max_speed_kmh: float = MAX_STORM_SPEED_KMH,
    echo_min_dbz: float = ECHO_MIN_DBZ,
) -> dict:
    """Estimate 2D radar motion `(vy_px_per_min, vx_px_per_min)` from `prev_refl -> curr_refl`.

    Uses zero-padded 2D FFT cross-correlation over common finite coverage (preventing stationary
    range-ring edges from biasing motion) with sub-pixel parabolic refinement, followed by
    coarse-tile damped Lucas-Kanade optical-flow refinement on multi-cell echo fields.
    """
    if curr_refl is None:
        return {
            "vy": 0.0,
            "vx": 0.0,
            "mean_vy_px_per_min": 0.0,
            "mean_vx_px_per_min": 0.0,
            "u_east_kmh": 0.0,
            "v_north_kmh": 0.0,
            "speed_kmh": 0.0,
            "quality": 0.0,
            "method": "no_radar",
            "dt_min": None,
        }

    h, w = curr_refl.shape
    if prev_refl is None or prev_refl.shape != curr_refl.shape or dt_min is None or float(dt_min) <= 0.0:
        return {
            "vy": 0.0,
            "vx": 0.0,
            "mean_vy_px_per_min": 0.0,
            "mean_vx_px_per_min": 0.0,
            "u_east_kmh": 0.0,
            "v_north_kmh": 0.0,
            "speed_kmh": 0.0,
            "quality": 0.0,
            "method": "single_frame_fallback",
            "dt_min": None,
        }

    dt_f = float(dt_min)
    a_prev = prev_refl.astype(np.float32, copy=False)
    a_curr = curr_refl.astype(np.float32, copy=False)
    common_valid = np.isfinite(a_prev) & np.isfinite(a_curr)
    if int(common_valid.sum()) < MIN_ECHO_PIXELS:
        return {
            "vy": 0.0,
            "vx": 0.0,
            "mean_vy_px_per_min": 0.0,
            "mean_vx_px_per_min": 0.0,
            "u_east_kmh": 0.0,
            "v_north_kmh": 0.0,
            "speed_kmh": 0.0,
            "quality": 0.0,
            "method": "insufficient_overlap",
            "dt_min": dt_f,
        }

    # Excess reflectivity above clear-air floor on common valid pixels only
    f0 = np.where(common_valid & (a_prev >= echo_min_dbz), np.clip(a_prev, 0.0, 85.0) - echo_min_dbz, 0.0).astype(np.float32)
    f1 = np.where(common_valid & (a_curr >= echo_min_dbz), np.clip(a_curr, 0.0, 85.0) - echo_min_dbz, 0.0).astype(np.float32)

    echo_px0 = int((f0 > 0.0).sum())
    echo_px1 = int((f1 > 0.0).sum())
    if echo_px0 < MIN_ECHO_PIXELS or echo_px1 < MIN_ECHO_PIXELS:
        return {
            "vy": 0.0,
            "vx": 0.0,
            "mean_vy_px_per_min": 0.0,
            "mean_vx_px_per_min": 0.0,
            "u_east_kmh": 0.0,
            "v_north_kmh": 0.0,
            "speed_kmh": 0.0,
            "quality": 0.0,
            "method": "stationary_clear",
            "dt_min": dt_f,
        }

    s0 = _box_smooth_2d(f0, radius=1)
    s1 = _box_smooth_2d(f1, radius=1)
    norm_denom = float(math.sqrt(float(np.sum(s0 * s0)) * float(np.sum(s1 * s1))))
    if norm_denom <= 1e-6:
        return {
            "vy": 0.0,
            "vx": 0.0,
            "mean_vy_px_per_min": 0.0,
            "mean_vx_px_per_min": 0.0,
            "u_east_kmh": 0.0,
            "v_north_kmh": 0.0,
            "speed_kmh": 0.0,
            "quality": 0.0,
            "method": "stationary_clear",
            "dt_min": dt_f,
        }

    # Zero-padded linear 2D FFT cross-correlation (prevents circular wrap-around aliasing)
    fh = 1 << int(math.ceil(math.log2(max(2 * h - 1, 2))))
    fw = 1 << int(math.ceil(math.log2(max(2 * w - 1, 2))))
    c_fft = np.fft.irfft2(np.fft.rfft2(s1, s=(fh, fw)) * np.conj(np.fft.rfft2(s0, s=(fh, fw))), s=(fh, fw))

    max_dist_km = float(max_speed_kmh) * (dt_f / 60.0)
    max_dy = min(h - 2, max(1, int(math.ceil(max_dist_km / km_per_px_y))))
    max_dx = min(w - 2, max(1, int(math.ceil(max_dist_km / km_per_px_x))))

    dy_range = np.arange(-max_dy, max_dy + 1, dtype=np.int32)
    dx_range = np.arange(-max_dx, max_dx + 1, dtype=np.int32)
    patch = c_fft[np.ix_(dy_range % fh, dx_range % fw)].astype(np.float64)

    dy_km = dy_range[:, None].astype(np.float64) * float(km_per_px_y)
    dx_km = dx_range[None, :].astype(np.float64) * float(km_per_px_x)
    allowed = (dy_km * dy_km + dx_km * dx_km) <= (max_dist_km * max_dist_km + 1e-6)
    masked_patch = np.where(allowed, patch, -np.inf)

    flat_idx = int(np.argmax(masked_patch))
    iy, ix = divmod(flat_idx, masked_patch.shape[1])
    peak_val = float(patch[iy, ix])
    quality = float(max(0.0, min(1.0, peak_val / norm_denom)))

    if quality < MIN_CORR_QUALITY:
        return {
            "vy": 0.0,
            "vx": 0.0,
            "mean_vy_px_per_min": 0.0,
            "mean_vx_px_per_min": 0.0,
            "u_east_kmh": 0.0,
            "v_north_kmh": 0.0,
            "speed_kmh": 0.0,
            "quality": round(quality, 4),
            "method": "low_corr_damped",
            "dt_min": dt_f,
        }

    sub_y = 0.0
    if 0 < iy < patch.shape[0] - 1 and allowed[iy - 1, ix] and allowed[iy + 1, ix]:
        sub_y = _parabolic_subpixel_offset(float(patch[iy - 1, ix]), peak_val, float(patch[iy + 1, ix]))
    sub_x = 0.0
    if 0 < ix < patch.shape[1] - 1 and allowed[iy, ix - 1] and allowed[iy, ix + 1]:
        sub_x = _parabolic_subpixel_offset(float(patch[iy, ix - 1]), peak_val, float(patch[iy, ix + 1]))

    dy_glob = float(dy_range[iy]) + sub_y
    dx_glob = float(dx_range[ix]) + sub_x
    vy_glob, vx_glob = _cap_velocity_pair(
        dy_glob / dt_f, dx_glob / dt_f, km_per_px_y, km_per_px_x, max_speed_kmh
    )
    dy_glob = vy_glob * dt_f
    dx_glob = vx_glob * dt_f

    # Coarse-tile damped Lucas-Kanade residual refinement on sufficiently large multi-echo grids
    method = "global_phase_corr"
    vy_out: float | np.ndarray = vy_glob
    vx_out: float | np.ndarray = vx_glob
    mean_vy = vy_glob
    mean_vx = vx_glob

    if h >= 64 and w >= 64 and min(echo_px0, echo_px1) >= 64:
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        s0_shift, v_shift = _bilinear_sample_with_validity(
            s0, yy - np.float32(dy_glob), xx - np.float32(dx_glob), oob_mode="zero"
        )
        s0_shift = np.where(v_shift >= 0.5, s0_shift, 0.0)

        s0_blur = _box_smooth_2d(s0_shift, radius=2)
        s1_blur = _box_smooth_2d(s1, radius=2)
        gy0, gx0 = np.gradient(s0_blur)
        gy1, gx1 = np.gradient(s1_blur)
        iy_g = 0.5 * (gy0 + gy1)
        ix_g = 0.5 * (gx0 + gx1)
        it_g = s1_blur - s0_blur
        wt_g = np.where((s0_blur > 0.25) | (s1_blur > 0.25), 1.0, 0.0).astype(np.float32)

        nt_y, nt_x = 4, 6
        dv_y_tiles = np.zeros((nt_y, nt_x), dtype=np.float32)
        dv_x_tiles = np.zeros((nt_y, nt_x), dtype=np.float32)
        tile_weights = np.zeros((nt_y, nt_x), dtype=np.float32)
        max_res_km = min(35.0 * (dt_f / 60.0), 0.5 * max_dist_km)
        max_res_dy = max(0.5, max_res_km / km_per_px_y)
        max_res_dx = max(0.5, max_res_km / km_per_px_x)
        reg = 25.0  # ridge damping keeps clear/uniform tiles pinned to global motion

        y_edges = np.linspace(0, h, nt_y + 1, dtype=int)
        x_edges = np.linspace(0, w, nt_x + 1, dtype=int)
        active_tiles = 0
        for ty in range(nt_y):
            r0_t, r1_t = int(y_edges[ty]), int(y_edges[ty + 1])
            for tx in range(nt_x):
                c0_t, c1_t = int(x_edges[tx]), int(x_edges[tx + 1])
                w_sub = wt_g[r0_t:r1_t, c0_t:c1_t]
                n_act = float(w_sub.sum())
                if n_act < 16.0:
                    continue
                gy_s = iy_g[r0_t:r1_t, c0_t:c1_t] * w_sub
                gx_s = ix_g[r0_t:r1_t, c0_t:c1_t] * w_sub
                it_s = it_g[r0_t:r1_t, c0_t:c1_t] * w_sub
                a11 = float(np.sum(gy_s * gy_s)) + reg
                a22 = float(np.sum(gx_s * gx_s)) + reg
                a12 = float(np.sum(gy_s * gx_s))
                b1 = -float(np.sum(gy_s * it_s))
                b2 = -float(np.sum(gx_s * it_s))
                det = a11 * a22 - a12 * a12
                if det <= 1e-6:
                    continue
                ddy = float(max(-max_res_dy, min(max_res_dy, (a22 * b1 - a12 * b2) / det)))
                ddx = float(max(-max_res_dx, min(max_res_dx, (a11 * b2 - a12 * b1) / det)))
                dv_y_tiles[ty, tx] = np.float32(ddy / dt_f)
                dv_x_tiles[ty, tx] = np.float32(ddx / dt_f)
                tile_weights[ty, tx] = np.float32(n_act)
                active_tiles += 1

        if active_tiles >= 2:
            vy_field = np.float32(vy_glob) + _box_smooth_2d(_ResizeBilinear2D(dv_y_tiles, h, w), radius=3)
            vx_field = np.float32(vx_glob) + _box_smooth_2d(_ResizeBilinear2D(dv_x_tiles, h, w), radius=3)
            # Enforce physical speed ceiling pointwise across the smooth flow field
            spd_km_min = np.sqrt((vy_field * float(km_per_px_y)) ** 2 + (vx_field * float(km_per_px_x)) ** 2)
            max_km_min = float(max_speed_kmh) / 60.0
            scale = np.where(spd_km_min > max_km_min, max_km_min / np.maximum(spd_km_min, 1e-6), 1.0).astype(np.float32)
            vy_out = (vy_field * scale).astype(np.float32)
            vx_out = (vx_field * scale).astype(np.float32)
            echo_wt = np.where((s0 > 0.0) | (s1 > 0.0), 1.0, 0.0).astype(np.float32)
            ew_sum = float(echo_wt.sum())
            if ew_sum > 0.0:
                raw_mvy = float(np.sum(vy_out * echo_wt) / ew_sum)
                raw_mvx = float(np.sum(vx_out * echo_wt) / ew_sum)
            else:
                raw_mvy = float(np.mean(vy_out))
                raw_mvx = float(np.mean(vx_out))
            mean_vy, mean_vx = _cap_velocity_pair(
                raw_mvy, raw_mvx, km_per_px_y, km_per_px_x, max_speed_kmh
            )
            method = "hybrid_trec"

    mean_vy, mean_vx = _cap_velocity_pair(mean_vy, mean_vx, km_per_px_y, km_per_px_x, max_speed_kmh)
    u_east_kmh = float(mean_vx * float(km_per_px_x) * 60.0)
    v_north_kmh = float(-mean_vy * float(km_per_px_y) * 60.0)
    speed_kmh = min(float(max_speed_kmh), float(math.hypot(u_east_kmh, v_north_kmh)))
    return {
        "vy": vy_out,
        "vx": vx_out,
        "mean_vy_px_per_min": round(float(mean_vy), 5),
        "mean_vx_px_per_min": round(float(mean_vx), 5),
        "u_east_kmh": round(u_east_kmh, 2),
        "v_north_kmh": round(v_north_kmh, 2),
        "speed_kmh": round(speed_kmh, 2),
        "quality": round(quality, 4),
        "method": method,
        "dt_min": dt_f,
    }


def advect_grid(
    field: np.ndarray,
    vy_px_per_min: float | np.ndarray,
    vx_px_per_min: float | np.ndarray,
    lead_min: float,
    *,
    clip_min: float | None = 0.0,
    clip_max: float | None = None,
) -> np.ndarray:
    """2-step midpoint semi-Lagrangian backward extrapolation preserving `field`'s `NaN` coverage mask."""
    a = field.astype(np.float32, copy=False)
    cov = np.isfinite(a)
    if not cov.any():
        return np.full(a.shape, np.nan, dtype=np.float32)

    dt_f = float(lead_min)
    if dt_f == 0.0 or (
        np.ndim(vy_px_per_min) == 0
        and np.ndim(vx_px_per_min) == 0
        and abs(float(vy_px_per_min)) < 1e-7
        and abs(float(vx_px_per_min)) < 1e-7
    ):
        out = a.copy()
        if clip_min is not None or clip_max is not None:
            lo = -np.inf if clip_min is None else float(clip_min)
            hi = np.inf if clip_max is None else float(clip_max)
            out = np.where(cov, np.clip(out, lo, hi), np.nan)
        return out.astype(np.float32)

    h, w = a.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    if np.ndim(vy_px_per_min) == 2 and np.ndim(vx_px_per_min) == 2:
        vy_arr = np.asarray(vy_px_per_min, dtype=np.float32)
        vx_arr = np.asarray(vx_px_per_min, dtype=np.float32)
        mid_y = yy - np.float32(0.5 * dt_f) * vy_arr
        mid_x = xx - np.float32(0.5 * dt_f) * vx_arr
        vy_mid, _ = _bilinear_sample_with_validity(vy_arr, mid_y, mid_x, oob_mode="clamp")
        vx_mid, _ = _bilinear_sample_with_validity(vx_arr, mid_y, mid_x, oob_mode="clamp")
        dep_y = yy - np.float32(dt_f) * np.nan_to_num(vy_mid, nan=0.0)
        dep_x = xx - np.float32(dt_f) * np.nan_to_num(vx_mid, nan=0.0)
    else:
        dep_y = yy - np.float32(dt_f * float(vy_px_per_min))
        dep_x = xx - np.float32(dt_f * float(vx_px_per_min))

    sampled, _vsum = _bilinear_sample_with_validity(a, dep_y, dep_x, oob_mode="zero")
    # Preserve exact finite pixel domain of `field`: out-of-domain and outside-coverage inflow
    # tapers cleanly to 0.0 clear air without pinning unshifted t0 echoes along NaN range borders.
    merged = np.where(cov, sampled, np.nan).astype(np.float32)
    if clip_min is not None or clip_max is not None:
        lo = -np.inf if clip_min is None else float(clip_min)
        hi = np.inf if clip_max is None else float(clip_max)
        merged = np.where(cov, np.clip(merged, lo, hi), np.nan).astype(np.float32)
    return merged


def reconcile_site_box_max(
    native_t0_max: float | None,
    resized_t0_max: float | None,
    resized_adv_max: float | None,
    *,
    clip_min: float = 0.0,
    clip_max: float | None = None,
) -> float | None:
    """Map resized-grid site-box max onto native site-box scale without stationary downsampling bias."""
    if native_t0_max is None or not math.isfinite(float(native_t0_max)):
        return None
    s0_nat = max(float(clip_min), float(native_t0_max))
    if (
        resized_t0_max is None
        or resized_adv_max is None
        or not math.isfinite(float(resized_t0_max))
        or not math.isfinite(float(resized_adv_max))
    ):
        val = s0_nat
    else:
        s0_res = max(0.0, float(resized_t0_max))
        sa_res = max(0.0, float(resized_adv_max))
        if abs(sa_res - s0_res) <= 1e-6:
            val = s0_nat
        elif sa_res < s0_res:
            val = s0_nat * (sa_res / s0_res)
        else:
            val = s0_nat + (sa_res - s0_res)
    if clip_max is not None:
        val = min(float(clip_max), val)
    return float(max(float(clip_min), val))


def select_advection_prev_radar(
    get_radar_at_offset_fn: Callable[[int], dict | None],
    r0_offset_min: int | None,
    is_valid_fn: Callable[[dict | None], bool],
    *,
    candidate_spans_min: tuple[int, ...] = (10, 20, 30, 40),
) -> tuple[dict | None, int | None, float | None]:
    """Select the freshest valid causal radar frame strictly prior to `r0_offset_min` for motion estimation."""
    if r0_offset_min is None:
        return None, None, None
    base_off = int(r0_offset_min)
    for span in candidate_spans_min:
        cand_off = base_off - int(span)
        cand = get_radar_at_offset_fn(cand_off)
        if cand is not None and is_valid_fn(cand):
            return cand, cand_off, float(span)
    return None, None, None


def forecast_advection_from_radar(
    r0: dict | None,
    r_prev: dict | None,
    *,
    dt_motion_min: float | None,
    lag_min: int | float | None = 0,
    horizons: tuple[int, ...] = (30, 60),
    site_box_slices: tuple[slice, slice],
    extra_box_slices: dict[str, tuple[slice, slice]] | None = None,
    km_per_px_y: float,
    km_per_px_x: float,
    refl_max_clip: float = 85.0,
) -> dict:
    """Produce causal semi-Lagrangian radar advection grids and site-box scalar forecasts for `horizons`."""
    if r0 is None:
        return {
            "available": False,
            "motion": {
                "u_east_kmh": None,
                "v_north_kmh": None,
                "speed_kmh": None,
                "quality": None,
                "method": "no_radar",
                "dt_min": None,
            },
            "grids": {},
            "site": {},
        }
    if "refl" not in r0:
        s_refl = (
            max(0.0, min(float(refl_max_clip), float(r0["site_refl_max"])))
            if ("site_refl_max" in r0 and math.isfinite(float(r0["site_refl_max"])))
            else None
        )
        s_pr = (
            max(0.0, float(r0["site_prate_max"]))
            if ("site_prate_max" in r0 and math.isfinite(float(r0["site_prate_max"])))
            else None
        )
        lag_i = int(round(float(lag_min))) if (lag_min is not None and math.isfinite(float(lag_min))) else 0
        site_only: dict[str, float | None] = {}
        for h in horizons:
            site_only[f"resized_site_refl_max_{h}"] = s_refl
            site_only[f"site_refl_max_{h}"] = s_refl
            site_only[f"resized_site_prate_max_{h}"] = s_pr
            site_only[f"site_prate_max_{h}"] = s_pr
            for tag in (extra_box_slices or {}):
                nat_k = f"site_{tag}_refl_max"
                sv = (
                    max(0.0, min(float(refl_max_clip), float(r0[nat_k])))
                    if (nat_k in r0 and math.isfinite(float(r0[nat_k])))
                    else s_refl
                )
                site_only[f"resized_site_{tag}_refl_max_{h}"] = sv
                site_only[f"site_{tag}_refl_max_{h}"] = sv
        return {
            "available": s_refl is not None,
            "lag_min": lag_i,
            "motion": {
                "u_east_kmh": 0.0,
                "v_north_kmh": 0.0,
                "speed_kmh": 0.0,
                "mean_vy_px_per_min": 0.0,
                "mean_vx_px_per_min": 0.0,
                "quality": 0.0,
                "method": "scalar_persistence_fallback",
                "dt_min": None,
            },
            "grids": {},
            "site": site_only,
        }

    r0_refl = r0["refl"].astype(np.float32)
    r0_refl = np.where(np.isfinite(r0_refl), np.clip(r0_refl, 0.0, refl_max_clip), np.nan)
    prev_refl = None
    if r_prev is not None and "refl" in r_prev:
        p_raw = r_prev["refl"].astype(np.float32)
        prev_refl = np.where(np.isfinite(p_raw), np.clip(p_raw, 0.0, refl_max_clip), np.nan)

    mot = estimate_radar_motion(
        prev_refl,
        r0_refl,
        dt_motion_min,
        km_per_px_y=km_per_px_y,
        km_per_px_x=km_per_px_x,
    )
    vy = mot["vy"]
    vx = mot["vx"]

    lag_f = float(lag_min) if (lag_min is not None and math.isfinite(float(lag_min))) else 0.0
    rs, cs = site_box_slices
    r0_box = r0_refl[rs, cs]
    r0_res_max = float(np.nanmax(r0_box)) if np.isfinite(r0_box).any() else None
    r0_nat_max = (
        max(0.0, float(r0["site_refl_max"]))
        if ("site_refl_max" in r0 and math.isfinite(float(r0["site_refl_max"])))
        else r0_res_max
    )
    extra_r0_stats: dict[str, tuple[tuple[slice, slice], float | None, float | None]] = {}
    for tag, (rs_x, cs_x) in (extra_box_slices or {}).items():
        xb = r0_refl[rs_x, cs_x]
        x_res = float(np.nanmax(xb)) if np.isfinite(xb).any() else None
        nat_k = f"site_{tag}_refl_max"
        x_nat = (
            max(0.0, float(r0[nat_k]))
            if (nat_k in r0 and math.isfinite(float(r0[nat_k])))
            else x_res
        )
        extra_r0_stats[tag] = ((rs_x, cs_x), x_nat, x_res)

    has_prate = "prate" in r0
    r0_prate = None
    r0_pr_res_max = None
    r0_pr_nat_max = None
    if has_prate:
        pr_raw = r0["prate"].astype(np.float32)
        r0_prate = np.where(np.isfinite(pr_raw), np.clip(pr_raw, 0.0, None), np.nan)
        pr_box = r0_prate[rs, cs]
        r0_pr_res_max = float(np.nanmax(pr_box)) if np.isfinite(pr_box).any() else None
        if "site_prate_max" in r0 and math.isfinite(float(r0["site_prate_max"])):
            r0_pr_nat_max = max(0.0, float(r0["site_prate_max"]))

    grids: dict[str, np.ndarray] = {}
    site: dict[str, float | None] = {}
    for h in horizons:
        extrap_min = float(h) + max(0.0, lag_f)
        g_refl = advect_grid(r0_refl, vy, vx, extrap_min, clip_min=0.0, clip_max=refl_max_clip)
        grids[f"refl_p{h}"] = g_refl
        adv_box = g_refl[rs, cs]
        adv_res_max = float(np.nanmax(adv_box)) if np.isfinite(adv_box).any() else None
        site[f"resized_site_refl_max_{h}"] = adv_res_max
        site[f"site_refl_max_{h}"] = reconcile_site_box_max(
            r0_nat_max, r0_res_max, adv_res_max, clip_min=0.0, clip_max=refl_max_clip
        )
        for tag, ((rs_x, cs_x), x_nat, x_res) in extra_r0_stats.items():
            adv_xb = g_refl[rs_x, cs_x]
            adv_x_res = float(np.nanmax(adv_xb)) if np.isfinite(adv_xb).any() else None
            site[f"resized_site_{tag}_refl_max_{h}"] = adv_x_res
            site[f"site_{tag}_refl_max_{h}"] = reconcile_site_box_max(
                x_nat, x_res, adv_x_res, clip_min=0.0, clip_max=refl_max_clip
            )
        if r0_prate is not None:
            g_pr = advect_grid(r0_prate, vy, vx, extrap_min, clip_min=0.0, clip_max=None)
            grids[f"prate_p{h}"] = g_pr
            adv_pr_box = g_pr[rs, cs]
            adv_pr_res_max = float(np.nanmax(adv_pr_box)) if np.isfinite(adv_pr_box).any() else None
            site[f"resized_site_prate_max_{h}"] = adv_pr_res_max
            site[f"site_prate_max_{h}"] = reconcile_site_box_max(
                r0_pr_nat_max, r0_pr_res_max, adv_pr_res_max, clip_min=0.0, clip_max=None
            )
        else:
            site[f"resized_site_prate_max_{h}"] = None
            site[f"site_prate_max_{h}"] = None

    return {
        "available": True,
        "lag_min": int(round(lag_f)),
        "motion": {
            "u_east_kmh": mot["u_east_kmh"],
            "v_north_kmh": mot["v_north_kmh"],
            "speed_kmh": mot["speed_kmh"],
            "mean_vy_px_per_min": mot["mean_vy_px_per_min"],
            "mean_vx_px_per_min": mot["mean_vx_px_per_min"],
            "quality": mot["quality"],
            "method": mot["method"],
            "dt_min": mot["dt_min"],
        },
        "grids": grids,
        "site": site,
    }

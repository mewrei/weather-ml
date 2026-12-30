"""Stage 2 Two-Track 2D U-Net architecture, datasets, multi-scale FSS loss, and training (`Wave 3` `R12`)."""
from __future__ import annotations

import collections.abc
import math
import os
import time
from pathlib import Path

import numpy as np

import wm_config as cfg
import advection as adv
from wm_data import (
    HIST_OFFSETS,
    OUT_CH,
    OUT_H,
    OUT_W,
    PRATE_SCALE,
    REFL_MAX_CLIP,
    REFL_SCALE,
    STAGE2_ALL_OUT_CH,
    STAGE2_EXCEED_CH,
    STAGE2_OFFLINE_CIN,
    STAGE2_ONLINE_CIN,
    STAGE2_ONLINE_EXTRA_CH,
    TRAIN_RADAR_LAG10_PROB,
    WET_DBZ_THRESHOLD,
    atomic_copy,
    atomic_torch_save,
    atomic_write_json,
    cached_goes,
    cached_radar,
    compute_goes_norm_stats,
    is_site_radar_valid,
    log,
    normalize_goes_stack,
    radar_km_per_pixel,
    resized_site_box_slices,
    safe_torch_load,
    touch_train_lock,
)
from wm_features import select_persistence_radar
from wm_stage1 import csi, reg_metrics, wet_mask

# ---------------------------------------------------------------- Stage 2 architecture, two-track datasets & FSS loss
def build_unet():
    """Return the Stage 2 U-Net class (module level so inference can import the exact same architecture)."""
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, ci, co):
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU(),
                                     nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU())

        def forward(self, x):
            return self.net(x)

    class UNet(nn.Module):
        def __init__(self, cin=28, cout=3, base=32):
            super().__init__()
            b = base
            self.cin = int(cin)
            self.cout = int(cout)
            self.e1 = Block(cin, b); self.e2 = Block(b, 2 * b); self.e3 = Block(2 * b, 4 * b); self.e4 = Block(4 * b, 8 * b)
            self.pool = nn.MaxPool2d(2)
            self.u3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, stride=2); self.d3 = Block(8 * b, 4 * b)
            self.u2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2); self.d2 = Block(4 * b, 2 * b)
            self.u1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2); self.d1 = Block(2 * b, b)
            self.out = nn.Conv2d(b, cout, 1)

        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
            d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
            d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
            d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
            return self.out(d1)

    return UNet


def load_stage2_checkpoint_model(ck: dict, device) -> tuple:
    """Instantiate and load any 3-ch or 7-ch offline (`cin=28`) or online (`cin=36`) Stage 2 U-Net checkpoint."""
    sd = ck["model"]
    cin = int(ck.get("in_channels") or sd["e1.net.0.weight"].shape[1])
    cout = int(sd["out.bias"].shape[0])
    base = int(ck.get("base_channels") or sd["e1.net.0.weight"].shape[0])
    UNet = build_unet()
    m = UNet(cin=cin, cout=cout, base=base).to(device)
    m.load_state_dict(sd)
    m.eval()
    meta = {
        "track": str(ck.get("track") or ("online_radar_residual" if cin > STAGE2_OFFLINE_CIN else "offline_satellite")),
        "target_mode": str(ck.get("target_mode") or ("advection_residual" if cin > STAGE2_OFFLINE_CIN else "direct")),
        "in_channels": cin,
        "out_channels": list(ck.get("out_channels") or (STAGE2_ALL_OUT_CH[:cout])),
        "base_channels": base,
        "refl_scale": float(ck.get("refl_scale", REFL_SCALE)),
        "prate_scale": float(ck.get("prate_scale", PRATE_SCALE)),
        "epoch": ck.get("epoch"),
        "run_id": ck.get("run_id"),
    }
    return m, meta


def build_stage2_online_tensors(
    r0: dict,
    r_prev: dict | None,
    adv_fc: dict | None,
    *,
    refl_scale: float = REFL_SCALE,
    prate_scale: float = PRATE_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 8 causal radar/advection/motion channels + 2 residual anchor channels (`Wave 2c` `#5`).

    Shared identically between `Stage2OnlineDataset` and CPU `infer_live.py`.
    Returns `(extra_x_8ch, anchor_refl_2ch)` each of shape `(C, OUT_H, OUT_W)` in float32.
    """
    a0 = np.asarray(r0["refl"], dtype=np.float32)
    fin0 = np.isfinite(a0)
    r0_norm = np.where(fin0, np.clip(a0, 0.0, REFL_MAX_CLIP) / float(refl_scale), 0.0).astype(np.float32)
    r0_valid = fin0.astype(np.float32)

    if r_prev is not None and is_site_radar_valid(r_prev) and "refl" in r_prev:
        ap = np.asarray(r_prev["refl"], dtype=np.float32)
        rp_norm = np.where(np.isfinite(ap), np.clip(ap, 0.0, REFL_MAX_CLIP) / float(refl_scale), r0_norm).astype(np.float32)
    else:
        rp_norm = r0_norm.copy()

    grids = (adv_fc.get("grids") or {}) if isinstance(adv_fc, dict) and adv_fc.get("available") else {}
    ag30 = grids.get("refl_p30")
    ag60 = grids.get("refl_p60")
    ag_pr = grids.get("prate_p30")

    if isinstance(ag30, np.ndarray) and ag30.shape == (OUT_H, OUT_W):
        adv30_norm = np.where(np.isfinite(ag30), np.clip(ag30, 0.0, REFL_MAX_CLIP) / float(refl_scale), r0_norm).astype(np.float32)
    else:
        adv30_norm = r0_norm.copy()
    if isinstance(ag60, np.ndarray) and ag60.shape == (OUT_H, OUT_W):
        adv60_norm = np.where(np.isfinite(ag60), np.clip(ag60, 0.0, REFL_MAX_CLIP) / float(refl_scale), r0_norm).astype(np.float32)
    else:
        adv60_norm = r0_norm.copy()

    log_p_denom = max(math.log1p(float(prate_scale)), 1e-6)
    if isinstance(ag_pr, np.ndarray) and ag_pr.shape == (OUT_H, OUT_W):
        adv_pr_norm = np.where(np.isfinite(ag_pr), np.log1p(np.clip(ag_pr, 0.0, None)) / log_p_denom, 0.0).astype(np.float32)
    elif "prate" in r0:
        pr0 = np.asarray(r0["prate"], dtype=np.float32)
        adv_pr_norm = np.where(np.isfinite(pr0), np.log1p(np.clip(pr0, 0.0, None)) / log_p_denom, 0.0).astype(np.float32)
    else:
        adv_pr_norm = np.zeros((OUT_H, OUT_W), dtype=np.float32)

    mot = (adv_fc.get("motion") or {}) if isinstance(adv_fc, dict) else {}
    vx_raw = mot.get("vx", mot.get("mean_vx_px_per_min", 0.0))
    vy_raw = mot.get("vy", mot.get("mean_vy_px_per_min", 0.0))
    if isinstance(vx_raw, np.ndarray) and vx_raw.shape == (OUT_H, OUT_W):
        vx_arr = np.nan_to_num(vx_raw.astype(np.float32), nan=0.0)
    else:
        vx_arr = np.full((OUT_H, OUT_W), float(vx_raw or 0.0), dtype=np.float32)
    if isinstance(vy_raw, np.ndarray) and vy_raw.shape == (OUT_H, OUT_W):
        vy_arr = np.nan_to_num(vy_raw.astype(np.float32), nan=0.0)
    else:
        vy_arr = np.full((OUT_H, OUT_W), float(vy_raw or 0.0), dtype=np.float32)
    flow_vx_norm = np.clip(vx_arr * (30.0 / 25.0), -3.0, 3.0).astype(np.float32)
    flow_vy_norm = np.clip(vy_arr * (30.0 / 25.0), -3.0, 3.0).astype(np.float32)

    extra_x = np.stack(
        [r0_norm, r0_valid, rp_norm, adv30_norm, adv60_norm, adv_pr_norm, flow_vx_norm, flow_vy_norm],
        axis=0,
    ).astype(np.float32)
    anchor_refl = np.stack([adv30_norm, adv60_norm], axis=0).astype(np.float32)
    return extra_x, anchor_refl


def filter_online_stage2_samples(samples_lst: list[dict], radar_arr: dict | None) -> list[dict]:
    """Return subset of `samples_lst` that have valid causal `t0` or `t0-10m` radar for Online Track B."""
    out = []
    for s in samples_lst:
        def _r_of(off: int, _s: dict = s):
            p = _s["radar"].get(off)
            if p is None:
                return None
            r = (
                radar_arr[(p, _s["radar_src"])]
                if (radar_arr is not None and (p, _s["radar_src"]) in radar_arr)
                else cached_radar(p, _s["radar_src"])
            )
            return r if is_site_radar_valid(r) else None

        sel = select_persistence_radar(_r_of, prefer_lag_min=0, allow_lag10_fallback=True)
        if sel["r0"] is not None:
            out.append(s)
    return out


class Stage2Dataset:
    """Top-level Offline Satellite-Only Stage 2 dataset (`cin=28`, picklable on Windows spawn workers)."""

    def __init__(self, lst: list[dict], goes_arr: dict | None, radar_arr: dict | None, g_mean: np.ndarray, g_std: np.ndarray):
        self.lst = lst
        self.goes_arr = goes_arr
        self.radar_arr = radar_arr
        self.g_mean = g_mean
        self.g_std = g_std

    def __len__(self) -> int:
        return len(self.lst)

    def _get_goes(self, path: Path) -> np.ndarray:
        if self.goes_arr is not None and path in self.goes_arr:
            return self.goes_arr[path]
        return cached_goes(path)

    def _get_radar(self, s: dict, lead: int) -> dict | None:
        p = s["radar"].get(lead)
        if p is None:
            return None
        r = (
            self.radar_arr[(p, s["radar_src"])]
            if (self.radar_arr is not None and (p, s["radar_src"]) in self.radar_arr)
            else cached_radar(p, s["radar_src"])
        )
        return r if is_site_radar_valid(r) else None

    def _build_targets(self, s: dict) -> tuple[np.ndarray, np.ndarray]:
        y = np.zeros((3, OUT_H, OUT_W), np.float32)
        m = np.zeros((3, OUT_H, OUT_W), np.float32)
        for ci, (lead, key) in enumerate([(30, "refl"), (60, "refl"), (30, "prate")]):
            r = self._get_radar(s, lead)
            if r is None or key not in r:
                continue
            a = r[key].astype(np.float32)
            ok = np.isfinite(a)
            if key == "refl":
                y[ci][ok] = np.clip(a[ok], 0, None) / REFL_SCALE
                m[ci][ok] = 1.0
            else:
                y[ci][ok] = np.log1p(np.clip(a[ok], 0, None)) / math.log1p(PRATE_SCALE)
                m[ci][ok] = 1.0
        return y, m

    def __getitem__(self, i: int):
        import torch
        s = self.lst[i]
        frames = {o: self._get_goes(s["goes"][o]) for o in HIST_OFFSETS}
        x = normalize_goes_stack(frames, self.g_mean, self.g_std)
        y, m = self._build_targets(s)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


class Stage2OnlineDataset(Stage2Dataset):
    """Top-level Online Radar + Advection-Residual Stage 2 dataset (`cin=36`, bounded LRU cache)."""

    def __init__(
        self,
        lst: list[dict],
        goes_arr: dict | None,
        radar_arr: dict | None,
        g_mean: np.ndarray,
        g_std: np.ndarray,
        *,
        prefer_lag_flags: list[int] | None = None,
        max_cached_contexts: int = 256,
        shared_ctx_cache: dict | None = None,
    ):
        super().__init__(lst, goes_arr, radar_arr, g_mean, g_std)
        self.prefer_lag_flags = list(prefer_lag_flags) if prefer_lag_flags is not None else [0] * len(lst)
        self.max_cached_contexts = max(0, int(max_cached_contexts))
        self.shared_ctx_cache = shared_ctx_cache
        self._ctx_lru: collections.OrderedDict[int, tuple[np.ndarray, np.ndarray]] = collections.OrderedDict()

    def __getstate__(self) -> dict:
        st = dict(self.__dict__)
        st["_ctx_lru"] = collections.OrderedDict()
        st["shared_ctx_cache"] = None
        return st

    def _get_online_pair(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        if self.max_cached_contexts > 0 and i in self._ctx_lru:
            pair = self._ctx_lru[i]
            self._ctx_lru.move_to_end(i)
            return pair[0].astype(np.float32), pair[1].astype(np.float32)

        s = self.lst[i]
        pref_lag = int(self.prefer_lag_flags[i]) if i < len(self.prefer_lag_flags) else 0
        shared_key = (str(s.get("group", "")), s.get("t"), pref_lag)
        if self.shared_ctx_cache is not None and shared_key in self.shared_ctx_cache:
            fp16_pair = self.shared_ctx_cache[shared_key]
            if self.max_cached_contexts > 0:
                self._ctx_lru[i] = fp16_pair
                self._ctx_lru.move_to_end(i)
                while len(self._ctx_lru) > self.max_cached_contexts:
                    self._ctx_lru.popitem(last=False)
            return fp16_pair[0].astype(np.float32), fp16_pair[1].astype(np.float32)

        sel = select_persistence_radar(
            lambda off, _s=s: self._get_radar(_s, off),
            prefer_lag_min=pref_lag,
            allow_lag10_fallback=True,
        )
        r0 = sel["r0"]
        if r0 is None:
            extra_z = np.zeros((len(STAGE2_ONLINE_EXTRA_CH), OUT_H, OUT_W), dtype=np.float32)
            anch_z = np.zeros((2, OUT_H, OUT_W), dtype=np.float32)
            return extra_z, anch_z
        r_prev, _poff, adv_dt = adv.select_advection_prev_radar(
            lambda off, _s=s: self._get_radar(_s, off),
            sel["r0_offset_min"],
            is_site_radar_valid,
        )
        km_y, km_x = radar_km_per_pixel()
        adv_fc = adv.forecast_advection_from_radar(
            r0,
            r_prev,
            dt_motion_min=adv_dt,
            lag_min=sel["lag_min"],
            horizons=(30, 60),
            site_box_slices=resized_site_box_slices(),
            km_per_px_y=km_y,
            km_per_px_x=km_x,
            refl_max_clip=REFL_MAX_CLIP,
        )
        extra_x, anchor_refl = build_stage2_online_tensors(r0, r_prev, adv_fc)
        fp16_pair = (extra_x.astype(np.float16), anchor_refl.astype(np.float16))
        if self.shared_ctx_cache is not None and len(self.shared_ctx_cache) < 2048:
            self.shared_ctx_cache[shared_key] = fp16_pair
        if self.max_cached_contexts > 0:
            self._ctx_lru[i] = fp16_pair
            while len(self._ctx_lru) > self.max_cached_contexts:
                self._ctx_lru.popitem(last=False)
        return extra_x, anchor_refl

    def __getitem__(self, i: int):
        import torch
        s = self.lst[i]
        frames = {o: self._get_goes(s["goes"][o]) for o in HIST_OFFSETS}
        x_goes = normalize_goes_stack(frames, self.g_mean, self.g_std)
        extra_x, anchor_refl = self._get_online_pair(i)
        x = np.concatenate([x_goes, extra_x], axis=0)
        y, m = self._build_targets(s)
        return torch.from_numpy(x), torch.from_numpy(anchor_refl), torch.from_numpy(y), torch.from_numpy(m)


def _ensure_cpu_torch_threads(device) -> None:
    """Restore PyTorch CPU OpenMP thread pool after LightGBM (`libgomp`) training calls."""
    if getattr(device, "type", "") == "cpu":
        import torch
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))


def stage2_multitask_loss(raw_pred, y, m, *, anchor_refl=None):
    """Echo-weighted MSE + log-precip L1 + focal BCE exceedance loss + multi-scale differentiable Soft-FSS (`#5`)."""
    import torch
    import torch.nn.functional as F

    pred_refl = (raw_pred[:, :2] + anchor_refl) if anchor_refl is not None else raw_pred[:, :2]
    thr20 = WET_DBZ_THRESHOLD / REFL_SCALE
    thr35 = 35.0 / REFL_SCALE
    w = m[:, :2] * (1.0 + 4.0 * (y[:, :2] >= thr20).float() + 6.0 * (y[:, :2] >= thr35).float())
    se = ((pred_refl - y[:, :2]) ** 2 * w).sum() / w.sum().clamp(min=1.0)
    l1 = ((raw_pred[:, 2:3] - y[:, 2:3]).abs() * m[:, 2:3]).sum() / m[:, 2:3].sum().clamp(min=1.0)
    loss = se + 0.5 * l1

    if raw_pred.shape[1] >= 7:
        logits = raw_pred[:, 3:7]
        y_exc = torch.stack(
            [
                (y[:, 0] >= thr20).float(),
                (y[:, 0] >= thr35).float(),
                (y[:, 1] >= thr20).float(),
                (y[:, 1] >= thr35).float(),
            ],
            dim=1,
        )
        m_exc = torch.stack([m[:, 0], m[:, 0], m[:, 1], m[:, 1]], dim=1)
        bce = F.binary_cross_entropy_with_logits(logits, y_exc, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = y_exc * probs + (1.0 - y_exc) * (1.0 - probs)
        alpha_w = 1.0 + 2.0 * y_exc
        focal = (alpha_w * ((1.0 - p_t).clamp(min=0.0) ** 2.0) * bce * m_exc).sum() / m_exc.sum().clamp(min=1.0)

        pred_dbz_rep = torch.stack(
            [pred_refl[:, 0], pred_refl[:, 0], pred_refl[:, 1], pred_refl[:, 1]],
            dim=1,
        ) * REFL_SCALE
        thr_vec = pred_dbz_rep.new_tensor([20.0, 35.0, 20.0, 35.0]).view(1, 4, 1, 1)
        reg_soft_prob = torch.sigmoid((pred_dbz_rep - thr_vec) / 3.0)
        p_comb = 0.5 * probs + 0.5 * reg_soft_prob

        fss_terms = []
        for k_px in (3, 11):
            pad = k_px // 2
            pool_stride = 1 if k_px <= 5 else 2
            p_f = F.avg_pool2d(p_comb * m_exc, kernel_size=k_px, stride=pool_stride, padding=pad)
            t_f = F.avg_pool2d(y_exc * m_exc, kernel_size=k_px, stride=pool_stride, padding=pad)
            v_f = (F.avg_pool2d(m_exc, kernel_size=k_px, stride=pool_stride, padding=pad) >= 0.5).float()
            num = (((p_f - t_f) ** 2) * v_f).sum()
            den = (((p_f ** 2) + (t_f ** 2)) * v_f).sum()
            if float(den.detach()) > 1e-4:
                fss_terms.append(num / (den + 1e-4))
            else:
                fss_terms.append(num * 0.0)
        soft_fss_loss = sum(fss_terms) / max(1, len(fss_terms))
        loss = loss + 0.25 * focal + 0.20 * soft_fss_loss
    return loss


def _integral_box_sum_2d(a: np.ndarray, k: int) -> np.ndarray:
    """Fast `O(H*W)` 2D box sum of odd window size `k` using zero-padded integral images."""
    h, w = a.shape
    r = k // 2
    p = np.pad(a.astype(np.float64, copy=False), ((r + 1, r), (r + 1, r)), mode="constant", constant_values=0.0)
    cs = np.cumsum(np.cumsum(p, axis=0), axis=1)
    return cs[k : k + h, k : k + w] - cs[:h, k : k + w] - cs[k : k + h, :w] + cs[:h, :w]


def _stage2_fss_scales_px() -> dict[str, int]:
    km_y, km_x = radar_km_per_pixel()
    px_km = max(0.5, 0.5 * (km_y + km_x))
    out = {}
    for km in (4, 20, 50):
        k = max(1, int(round(km / px_km)))
        if k % 2 == 0:
            k += 1
        out[f"{km}km"] = min(k, min(OUT_H, OUT_W) - (1 if min(OUT_H, OUT_W) % 2 == 0 else 0))
    return out


def _sample_persistence_refl_grid(
    s: dict,
    radar_arr: dict | None,
    *,
    allow_lag10_fallback: bool = False,
) -> np.ndarray:
    """Return resized causal persistence reflectivity grid in dBZ for wet_mask alignment (NaN where causal radar is absent)."""
    def _r_of(off: int):
        p = s["radar"].get(off)
        if p is None:
            return None
        r = (
            radar_arr.get((p, s["radar_src"]))
            if (radar_arr is not None and (p, s["radar_src"]) in radar_arr)
            else cached_radar(p, s["radar_src"])
        )
        return r if is_site_radar_valid(r) else None

    r0 = (
        select_persistence_radar(_r_of, prefer_lag_min=0, allow_lag10_fallback=True)["r0"]
        if allow_lag10_fallback
        else _r_of(0)
    )
    if r0 is None or "refl" not in r0:
        return np.full((OUT_H, OUT_W), np.nan, dtype=np.float32)
    a0 = r0["refl"].astype(np.float32)
    return np.where(np.isfinite(a0), np.clip(a0, 0.0, REFL_MAX_CLIP), np.nan).astype(np.float32)


def evaluate_stage2_model(
    model,
    samples_subset: list[dict],
    goes_arr: dict | None,
    radar_arr: dict | None,
    g_mean: np.ndarray,
    g_std: np.ndarray,
    device,
    batch_size: int = 8,
    workers: int = 0,
    refl_scale: float = REFL_SCALE,
    prate_scale: float = PRATE_SCALE,
    *,
    online_track: bool | None = None,
    target_mode: str | None = None,
    online_ctx_cache: dict | None = None,
):
    """Evaluate an Offline (`cin=28`) or Online (`cin=36`) Stage 2 U-Net with multi-scale FSS & exceedance metrics."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    if not samples_subset:
        return {}, None
    _ensure_cpu_torch_threads(device)
    is_online = bool(online_track) if online_track is not None else (int(getattr(model, "cin", 28)) > STAGE2_OFFLINE_CIN)
    eff_tmode = target_mode or ("advection_residual" if is_online else "direct")
    ds = (
        Stage2OnlineDataset(samples_subset, goes_arr, radar_arr, g_mean, g_std, shared_ctx_cache=online_ctx_cache)
        if is_online
        else Stage2Dataset(samples_subset, goes_arr, radar_arr, g_mean, g_std)
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    use_amp = device.type == "cuda"
    model.eval()
    P = [[] for _ in OUT_CH]
    Y = [[] for _ in OUT_CH]
    P0 = [[] for _ in OUT_CH]
    exc_probs: list[list[np.ndarray]] = [[], [], [], []]
    exc_obs: list[list[np.ndarray]] = [[], [], [], []]
    fss_acc: dict[str, dict[str, list[float]]] = {
        "refl_p30": {},
        "refl_p60": {},
    }
    fss_scales = _stage2_fss_scales_px()
    for rname in ("refl_p30", "refl_p60"):
        for thr_i in (20, 35):
            for sk in fss_scales:
                fss_acc[rname][f"fss_{sk}_{thr_i}dbz"] = [0.0, 0.0]

    by_group_p30: dict[str, dict[str, float]] = {}
    sample_imgs = None
    finite_all = True
    offset = 0
    fss_chan_specs = (
        ("refl_p30", 0, 2, 3, 20),
        ("refl_p30", 0, 4, 5, 35),
        ("refl_p60", 1, 6, 7, 20),
        ("refl_p60", 1, 8, 9, 35),
    )
    with torch.no_grad():
        for batch_tensors in dl:
            if is_online:
                x, anchor_refl, y, m = batch_tensors
                anchor_np = anchor_refl.numpy()
            else:
                x, y, m = batch_tensors
                anchor_np = None
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                raw_p = model(x)
            p_np = raw_p.float().cpu().numpy()
            if not np.isfinite(p_np).all():
                finite_all = False
            if anchor_np is not None and eff_tmode == "advection_residual":
                p_np = p_np.copy()
                p_np[:, :2] = p_np[:, :2] + anchor_np
            y_np = y.numpy()
            m_np = m.numpy()
            bsz = y_np.shape[0]
            batch_samples = samples_subset[offset : offset + bsz]
            offset += bsz
            p0_batch = np.stack(
                [_sample_persistence_refl_grid(s, radar_arr, allow_lag10_fallback=is_online) for s in batch_samples],
                axis=0,
            )
            p0_fin_batch = np.isfinite(p0_batch)
            has_p0_vec = p0_fin_batch.reshape(bsz, -1).any(axis=1)

            dom30_b = np.where(has_p0_vec[:, None, None], (m_np[:, 0] > 0) & p0_fin_batch, m_np[:, 0] > 0)
            dom60_b = np.where(has_p0_vec[:, None, None], (m_np[:, 1] > 0) & p0_fin_batch, m_np[:, 1] > 0)
            pred30_b = np.clip(p_np[:, 0] * refl_scale, 0.0, REFL_MAX_CLIP)
            obs30_b = np.clip(y_np[:, 0] * refl_scale, 0.0, REFL_MAX_CLIP)
            pred60_b = np.clip(p_np[:, 1] * refl_scale, 0.0, REFL_MAX_CLIP)
            obs60_b = np.clip(y_np[:, 1] * refl_scale, 0.0, REFL_MAX_CLIP)

            for bi, s_item in enumerate(batch_samples):
                dom_r = dom30_b[bi]
                if dom_r.any():
                    pp_b = pred30_b[bi][dom_r]
                    yy_b = obs30_b[bi][dom_r]
                    fin_b = np.isfinite(pp_b) & np.isfinite(yy_b)
                    if fin_b.any():
                        gname = str(s_item.get("group", "unknown"))
                        rec_g = by_group_p30.setdefault(gname, {"n_pixels": 0.0, "sum_sq_err": 0.0})
                        diff_b = pp_b[fin_b].astype(np.float64) - yy_b[fin_b].astype(np.float64)
                        rec_g["n_pixels"] += float(fin_b.sum())
                        rec_g["sum_sq_err"] += float(np.sum(diff_b * diff_b))

            if dom30_b.any() or dom60_b.any():
                fss_stack = np.stack(
                    [
                        dom30_b.astype(np.float32),
                        dom60_b.astype(np.float32),
                        ((pred30_b >= 20.0) & dom30_b).astype(np.float32),
                        ((obs30_b >= 20.0) & dom30_b).astype(np.float32),
                        ((pred30_b >= 35.0) & dom30_b).astype(np.float32),
                        ((obs30_b >= 35.0) & dom30_b).astype(np.float32),
                        ((pred60_b >= 20.0) & dom60_b).astype(np.float32),
                        ((obs60_b >= 20.0) & dom60_b).astype(np.float32),
                        ((pred60_b >= 35.0) & dom60_b).astype(np.float32),
                        ((obs60_b >= 35.0) & dom60_b).astype(np.float32),
                    ],
                    axis=1,
                )
                fss_t = torch.from_numpy(fss_stack).to(device)
                for sk, k_px in fss_scales.items():
                    box_sums = F.avg_pool2d(
                        fss_t, kernel_size=k_px, stride=1, padding=k_px // 2, divisor_override=1
                    )
                    min_cnt = max(1.0, 0.5 * float(k_px * k_px))
                    for rname, dom_ci, p_ci, o_ci, thr_i in fss_chan_specs:
                        v_cnt = box_sums[:, dom_ci]
                        v_ok = v_cnt >= min_cnt
                        if not bool(v_ok.any()):
                            continue
                        vc_sel = v_cnt[v_ok].double()
                        pf = box_sums[:, p_ci][v_ok].double() / vc_sel
                        of = box_sums[:, o_ci][v_ok].double() / vc_sel
                        pair_acc = fss_acc[rname][f"fss_{sk}_{thr_i}dbz"]
                        pair_acc[0] += float(torch.sum((pf - of) ** 2).item())
                        pair_acc[1] += float(torch.sum(pf * pf + of * of).item())

            if p_np.shape[1] >= 7:
                for ei, (dom_e, ci_src, thr_dbz) in enumerate(
                    ((dom30_b, 0, 20.0), (dom30_b, 0, 35.0), (dom60_b, 1, 20.0), (dom60_b, 1, 35.0))
                ):
                    if dom_e.any():
                        lgt = np.clip(p_np[:, 3 + ei][dom_e], -30.0, 30.0)
                        pr_e = 1.0 / (1.0 + np.exp(-lgt))
                        ob_e = ((y_np[:, ci_src][dom_e] * refl_scale) >= thr_dbz).astype(np.float32)
                        exc_probs[ei].append(pr_e.astype(np.float32))
                        exc_obs[ei].append(ob_e)
            for ci in range(3):
                ok = m_np[:, ci] > 0
                P[ci].append(p_np[:, ci][ok])
                Y[ci].append(y_np[:, ci][ok])
                if ci < 2:
                    P0[ci].append(p0_batch[ok])
            if sample_imgs is None:
                sample_imgs = (x.float().cpu().numpy()[0], p_np[0], y_np[0], m_np[0])

    res: dict = {
        "finite": finite_all,
        "track": "online_radar_residual" if is_online else "offline_satellite",
        "target_mode": eff_tmode,
        "by_group_refl_p30": by_group_p30,
    }
    for ci, name in enumerate(OUT_CH):
        if not P[ci] or sum(len(a) for a in P[ci]) == 0:
            res[name] = {"n_pixels": 0}
            continue
        pp = np.concatenate(P[ci])
        yy = np.concatenate(Y[ci])
        if name.startswith("refl"):
            pp = np.clip(pp * refl_scale, 0.0, REFL_MAX_CLIP)
            yy = np.clip(yy * refl_scale, 0.0, REFL_MAX_CLIP)
            p0_refl = np.concatenate(P0[ci]) if P0[ci] else None
            paired_p0 = np.isfinite(p0_refl) if p0_refl is not None else np.zeros_like(yy, dtype=bool)
            eval_mask = paired_p0 if paired_p0.any() else np.ones_like(yy, dtype=bool)
            r = reg_metrics(yy[eval_mask], pp[eval_mask])
            r["csi35"] = csi(yy[eval_mask], pp[eval_mask], 35.0)
            r["csi20"] = csi(yy[eval_mask], pp[eval_mask], 20.0)
            fss_out = {}
            for fkey, (num_s, den_s) in fss_acc.get(name, {}).items():
                fss_out[fkey] = round(float(1.0 - num_s / den_s), 4) if den_s > 1e-9 else None
            r["fss"] = fss_out
            if not bool(eval_mask.all()):
                all_t = reg_metrics(yy, pp)
                r["all_target_n_pixels"] = all_t.pop("n", 0)
                r["all_target_mae"] = all_t.get("mae")
                r["all_target_rmse"] = all_t.get("rmse")
                only_unp = ~eval_mask
                unp = reg_metrics(yy[only_unp], pp[only_unp])
                r["unpaired_n_pixels"] = unp.pop("n", 0)
                r["unpaired_mae"] = unp.get("mae")
                r["unpaired_rmse"] = unp.get("rmse")
            wm = paired_p0 & wet_mask(yy, p0_refl, WET_DBZ_THRESHOLD)
            if wm.any():
                wo = reg_metrics(yy[wm], pp[wm])
                wo["csi35"] = csi(yy[wm], pp[wm], 35.0)
                wo["csi20"] = csi(yy[wm], pp[wm], 20.0)
                wo["n_pixels"] = wo.pop("n", 0)
                r["wet_only"] = wo
            else:
                r["wet_only"] = {"n_pixels": 0}
        else:
            pp = np.clip(np.expm1(np.clip(pp, -5.0, 5.0) * math.log1p(prate_scale)), 0.0, None)
            yy = np.clip(np.expm1(yy * math.log1p(prate_scale)), 0.0, None)
            r = reg_metrics(yy, pp)
        r["n_pixels"] = r.pop("n", 0)
        res[name] = r

    exc_names = ("prob_refl20_p30", "prob_refl35_p30", "prob_refl20_p60", "prob_refl35_p60")
    exc_summary: dict[str, dict] = {}
    for ei, ename in enumerate(exc_names):
        if exc_probs[ei]:
            pr_all = np.concatenate(exc_probs[ei])
            ob_all = np.concatenate(exc_obs[ei])
            brier = float(np.mean((pr_all - ob_all) ** 2))
            p_bar = float(np.mean(ob_all))
            clim_b = p_bar * (1.0 - p_bar)
            exc_summary[ename] = {
                "n_pixels": int(pr_all.size),
                "positives": int(ob_all.sum()),
                "brier": round(brier, 6),
                "brier_skill_vs_climatology": round(float(1.0 - brier / clim_b), 4) if clim_b > 1e-9 else None,
            }
    if exc_summary:
        res["exceedance"] = exc_summary

    rmse_p30 = (res.get("refl_p30") or {}).get("rmse")
    fss_p30 = ((res.get("refl_p30") or {}).get("fss")) or {}
    fss_vals = [
        float(v)
        for fk in ("fss_20km_20dbz", "fss_20km_35dbz")
        if (v := fss_p30.get(fk)) is not None and math.isfinite(float(v))
    ]
    if rmse_p30 is not None and math.isfinite(float(rmse_p30)):
        fss_bonus = float(np.mean(fss_vals)) if fss_vals else 0.0
        res["selection_score"] = round(float(rmse_p30) - 3.0 * fss_bonus, 5)
    else:
        res["selection_score"] = None
    return res, sample_imgs


def stage2_persistence_baselines(
    samples_subset: list[dict],
    radar_of_fn,
    *,
    allow_lag10_fallback: bool = False,
) -> dict:
    out: dict = {}
    if not samples_subset:
        return out

    def _causal_r0(s: dict):
        if allow_lag10_fallback:
            return select_persistence_radar(
                lambda off, _s=s: radar_of_fn(_s, off),
                prefer_lag_min=0,
                allow_lag10_fallback=True,
            )["r0"]
        return radar_of_fn(s, 0)

    for lead, bkey in ((30, "persistence_baseline_refl_p30"), (60, "persistence_baseline_refl_p60")):
        ys, ps = [], []
        for s in samples_subset:
            rt, r0 = radar_of_fn(s, lead), _causal_r0(s)
            if not is_site_radar_valid(rt) or not is_site_radar_valid(r0) or rt is None or r0 is None:
                continue
            at, a0 = rt["refl"].astype(np.float32), r0["refl"].astype(np.float32)
            ok = np.isfinite(at) & np.isfinite(a0)
            if not ok.any():
                continue
            ys.append(np.clip(at[ok], 0.0, REFL_MAX_CLIP))
            ps.append(np.clip(a0[ok], 0.0, REFL_MAX_CLIP))
        if ys:
            yy, pp = np.concatenate(ys), np.concatenate(ps)
            pb = reg_metrics(yy, pp)
            pb["n_pixels"] = pb.pop("n", 0)
            pb["csi35"] = csi(yy, pp, 35.0)
            pb["csi20"] = csi(yy, pp, 20.0)
            wm = wet_mask(yy, pp, WET_DBZ_THRESHOLD)
            if wm.any():
                pwo = reg_metrics(yy[wm], pp[wm])
                pwo["n_pixels"] = pwo.pop("n", 0)
                pwo["csi35"] = csi(yy[wm], pp[wm], 35.0)
                pwo["csi20"] = csi(yy[wm], pp[wm], 20.0)
                pb["wet_only"] = pwo
            else:
                pb["wet_only"] = {"n_pixels": 0}
            out[bkey] = pb
    ys_pr, ps_pr = [], []
    for s in samples_subset:
        rt, r0 = radar_of_fn(s, 30), _causal_r0(s)
        if not is_site_radar_valid(rt) or not is_site_radar_valid(r0) or rt is None or r0 is None or "prate" not in rt or "prate" not in r0:
            continue
        at, a0 = rt["prate"].astype(np.float32), r0["prate"].astype(np.float32)
        ok = np.isfinite(at) & np.isfinite(a0)
        if ok.any():
            ys_pr.append(np.clip(at[ok], 0, None))
            ps_pr.append(np.clip(a0[ok], 0, None))
    if ys_pr:
        pr_pb = reg_metrics(np.concatenate(ys_pr), np.concatenate(ps_pr))
        pr_pb["n_pixels"] = pr_pb.pop("n", 0)
        out["persistence_baseline_prate_p30"] = pr_pb
    return out


def stage2_advection_baselines(
    samples_subset: list[dict],
    radar_of_fn,
    *,
    allow_lag10_fallback: bool = False,
) -> dict:
    """Evaluate semi-Lagrangian radar advection on the exact same finite pixel domain and wet_only mask as persistence."""
    out: dict = {}
    if not samples_subset:
        return out
    km_y, km_x = radar_km_per_pixel()
    rs, cs = resized_site_box_slices()
    adv_cache: list[tuple[dict, dict | None, dict]] = []
    motion_active = 0
    for s in samples_subset:
        if allow_lag10_fallback:
            sel = select_persistence_radar(
                lambda off, _s=s: radar_of_fn(_s, off),
                prefer_lag_min=0,
                allow_lag10_fallback=True,
            )
            r0 = sel["r0"]
            r0_off = int(sel["r0_offset_min"]) if sel["r0_offset_min"] is not None else 0
            lag_min = int(sel["lag_min"] or 0)
        else:
            r0 = radar_of_fn(s, 0)
            r0_off = 0
            lag_min = 0
        if not is_site_radar_valid(r0) or r0 is None:
            continue
        r_prev, _prev_off, dt_m = adv.select_advection_prev_radar(
            lambda off, _s=s: radar_of_fn(_s, off), r0_off, is_site_radar_valid
        )
        adv_fc = adv.forecast_advection_from_radar(
            r0,
            r_prev,
            dt_motion_min=dt_m,
            lag_min=lag_min,
            horizons=(30, 60),
            site_box_slices=(rs, cs),
            km_per_px_y=km_y,
            km_per_px_x=km_x,
            refl_max_clip=REFL_MAX_CLIP,
        )
        spd = (adv_fc.get("motion") or {}).get("speed_kmh")
        if spd is not None and float(spd) > 0.0:
            motion_active += 1
        adv_cache.append((s, r0, adv_fc))

    for lead, bkey in ((30, "advection_baseline_refl_p30"), (60, "advection_baseline_refl_p60")):
        ys, p0s, advs = [], [], []
        for s, r0, adv_fc in adv_cache:
            rt = radar_of_fn(s, lead)
            ag = (adv_fc.get("grids") or {}).get(f"refl_p{lead}")
            if not is_site_radar_valid(rt) or rt is None or r0 is None or ag is None:
                continue
            at = rt["refl"].astype(np.float32)
            a0 = r0["refl"].astype(np.float32)
            ok = np.isfinite(at) & np.isfinite(a0) & np.isfinite(ag)
            if not ok.any():
                continue
            ys.append(np.clip(at[ok], 0.0, REFL_MAX_CLIP))
            p0s.append(np.clip(a0[ok], 0.0, REFL_MAX_CLIP))
            advs.append(np.clip(ag[ok], 0.0, REFL_MAX_CLIP))
        if ys:
            yy, p0, pa = np.concatenate(ys), np.concatenate(p0s), np.concatenate(advs)
            ab = reg_metrics(yy, pa)
            ab["n_pixels"] = ab.pop("n", 0)
            ab["motion_active_samples"] = motion_active
            ab["csi35"] = csi(yy, pa, 35.0)
            ab["csi20"] = csi(yy, pa, 20.0)
            wm = wet_mask(yy, p0, WET_DBZ_THRESHOLD)
            if wm.any():
                awo = reg_metrics(yy[wm], pa[wm])
                awo["n_pixels"] = awo.pop("n", 0)
                awo["csi35"] = csi(yy[wm], pa[wm], 35.0)
                awo["csi20"] = csi(yy[wm], pa[wm], 20.0)
                ab["wet_only"] = awo
            else:
                ab["wet_only"] = {"n_pixels": 0}
            out[bkey] = ab

    ys_pr, advs_pr = [], []
    for s, r0, adv_fc in adv_cache:
        rt = radar_of_fn(s, 30)
        ag_pr = (adv_fc.get("grids") or {}).get("prate_p30")
        if (
            not is_site_radar_valid(rt)
            or rt is None
            or r0 is None
            or ag_pr is None
            or "prate" not in rt
            or "prate" not in r0
        ):
            continue
        at = rt["prate"].astype(np.float32)
        a0 = r0["prate"].astype(np.float32)
        ok = np.isfinite(at) & np.isfinite(a0) & np.isfinite(ag_pr)
        if ok.any():
            ys_pr.append(np.clip(at[ok], 0.0, None))
            advs_pr.append(np.clip(ag_pr[ok], 0.0, None))
    if ys_pr:
        pr_ab = reg_metrics(np.concatenate(ys_pr), np.concatenate(advs_pr))
        pr_ab["n_pixels"] = pr_ab.pop("n", 0)
        out["advection_baseline_prate_p30"] = pr_ab
    return out


def train_two_track_stage2(
    *,
    train_s: list[dict],
    val_s: list[dict],
    bench_s: list[dict],
    confirm_s: list[dict],
    eval_confirmation: bool,
    goes_arr,
    radar_arr: dict,
    radar_of,
    s2_dir: Path,
    run_dir: Path,
    s1_dir: Path,
    run_id: str,
    seed: int,
    smoke: bool,
    epochs_arg: int | None,
    workers: int,
) -> dict:
    """Train Track A (offline satellite U-Net) and Track B (online radar+advection residual U-Net)."""
    import gc
    import torch
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _ensure_cpu_torch_threads(device)
    log(f"stage2 device: {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    tr_goes = sorted({p for s in train_s for p in s["goes"].values()})
    if len(tr_goes) > 400:
        idx = np.linspace(0, len(tr_goes) - 1, 400, dtype=int)
        tr_goes = [tr_goes[i] for i in idx]
    g_mean, g_std = compute_goes_norm_stats(tr_goes, goes_arr)

    UNet = build_unet()
    unet_base = max(4, int(os.environ.get("WEATHER_ML_STAGE2_BASE", "32") or "32"))

    epochs = epochs_arg if epochs_arg else (2 if smoke else 12)
    batch = 8
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- Track A: Offline Satellite-Only (cin=28, cout=7)
    gen = torch.Generator()
    gen.manual_seed(seed)
    model = UNet(cin=STAGE2_OFFLINE_CIN, cout=len(STAGE2_ALL_OUT_CH), base=unet_base).to(device)
    with torch.no_grad():
        model.out.bias[3:].fill_(-2.0)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl_tr = DataLoader(
        Stage2Dataset(train_s, goes_arr, radar_arr, g_mean, g_std),
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        generator=gen,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl_tr)))

    history = []
    best_score = float("inf")
    best_val_eval: tuple[int, dict, tuple | None] | None = None
    last_val_eval: tuple[int, dict, tuple | None] | None = None
    best_path = s2_dir / "best.pt"
    best_offline_alias = s2_dir / "best_offline.pt"
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for x, y, m in dl_tr:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True); m = m.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                p = model(x)
            loss = stage2_multitask_loss(p.float(), y, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += float(loss.detach()); nb += 1
        vm, vm_imgs = evaluate_stage2_model(
            model,
            val_s,
            goes_arr,
            radar_arr,
            g_mean,
            g_std,
            device=device,
            batch_size=batch,
            workers=workers,
            online_track=False,
            target_mode="direct",
        ) if val_s else ({}, None)
        last_val_eval = (ep, vm, vm_imgs)
        val_rmse = (vm.get("refl_p30") or {}).get("rmse")
        score = vm.get("selection_score")
        if score is None:
            score = val_rmse if val_rmse is not None else (tot / max(nb, 1))
        history.append(
            {
                "epoch": ep,
                "train_loss": tot / max(nb, 1),
                "val_refl_p30_rmse": val_rmse,
                "val_selection_score": vm.get("selection_score"),
                "val_fss_20km_35dbz": ((vm.get("refl_p30") or {}).get("fss") or {}).get("fss_20km_35dbz"),
            }
        )
        log(
            f"stage2[offline] epoch {ep}/{epochs} train_loss={tot / max(nb, 1):.4f} "
            f"val_refl_p30_rmse={val_rmse} sel_score={score}"
        )
        ck = {
            "model": model.state_dict(),
            "epoch": ep,
            "seed": seed,
            "track": "offline_satellite",
            "target_mode": "direct",
            "in_channels": STAGE2_OFFLINE_CIN,
            "out_channels": list(STAGE2_ALL_OUT_CH),
            "base_channels": unet_base,
            "g_mean": [float(x) for x in np.asarray(g_mean, dtype=np.float32).ravel()],
            "g_std": [float(x) for x in np.asarray(g_std, dtype=np.float32).ravel()],
            "input": "4 GOES frames (t-30,-20,-10,0) x 7 bands, geostationary-aligned to (232,368)",
            "refl_scale": REFL_SCALE,
            "prate_scale": PRATE_SCALE,
            "run_id": run_id,
        }
        atomic_torch_save(ck, s2_dir / "last.pt")
        if math.isfinite(float(score)) and float(score) < best_score:
            best_score = float(score)
            best_val_eval = (ep, vm, vm_imgs)
            atomic_torch_save(ck, best_path)
            atomic_copy(best_path, best_offline_alias)
        touch_train_lock()

    best_epoch = epochs
    if not best_path.is_file() and (s2_dir / "last.pt").is_file():
        atomic_copy(s2_dir / "last.pt", best_path)
        atomic_copy(best_path, best_offline_alias)
        best_val_eval = last_val_eval
    if best_path.exists():
        best_ck = safe_torch_load(best_path, map_location=device)
        model.load_state_dict(best_ck["model"])
        best_epoch = int(best_ck.get("epoch", epochs))

    if best_val_eval is not None and best_val_eval[0] == best_epoch:
        val_metrics, sample_imgs = best_val_eval[1], best_val_eval[2]
    else:
        val_metrics, sample_imgs = evaluate_stage2_model(
            model,
            val_s,
            goes_arr,
            radar_arr,
            g_mean,
            g_std,
            device=device,
            batch_size=batch,
            workers=workers,
            online_track=False,
            target_mode="direct",
        ) if val_s else ({}, None)
    bench_metrics, bench_imgs = evaluate_stage2_model(
        model,
        bench_s,
        goes_arr,
        radar_arr,
        g_mean,
        g_std,
        device=device,
        batch_size=batch,
        workers=workers,
        online_track=False,
        target_mode="direct",
    ) if bench_s else ({}, None)
    if sample_imgs is None:
        sample_imgs = bench_imgs

    # ---- Track B: Online Radar + Advection-Residual (cin=36, cout=7)
    shared_online_ctx_cache: dict = {}
    train_online_s = filter_online_stage2_samples(train_s, radar_arr)
    val_online_s = filter_online_stage2_samples(val_s, radar_arr)
    bench_online_s = filter_online_stage2_samples(bench_s, radar_arr)
    best_online_path = s2_dir / "best_online.pt"
    online_track_trained = False
    online_history: list[dict] = []
    val_online_metrics: dict = {}
    bench_online_metrics: dict = {}
    best_online_epoch: int | None = None
    n_online_params: int | None = None
    online_model = None

    if len(train_online_s) >= 2:
        gen_on = torch.Generator()
        gen_on.manual_seed(seed + 101)
        lag_rng_s2 = np.random.default_rng(seed + 202)
        online_lag_flags = [
            10 if float(lag_rng_s2.random()) < TRAIN_RADAR_LAG10_PROB else 0
            for _ in range(len(train_online_s))
        ]
        online_model = UNet(cin=STAGE2_ONLINE_CIN, cout=len(STAGE2_ALL_OUT_CH), base=unet_base).to(device)
        with torch.no_grad():
            online_model.out.weight.mul_(0.05)
            online_model.out.bias.zero_()
            online_model.out.bias[3:].fill_(-2.0)
        n_online_params = sum(p.numel() for p in online_model.parameters())
        opt_on = torch.optim.AdamW(online_model.parameters(), lr=8e-4, weight_decay=1e-4)
        dl_tr_on = DataLoader(
            Stage2OnlineDataset(
                train_online_s,
                goes_arr,
                radar_arr,
                g_mean,
                g_std,
                prefer_lag_flags=online_lag_flags,
                shared_ctx_cache=shared_online_ctx_cache,
            ),
            batch_size=batch,
            shuffle=True,
            num_workers=workers,
            pin_memory=device.type == "cuda",
            generator=gen_on,
        )
        sched_on = torch.optim.lr_scheduler.CosineAnnealingLR(opt_on, T_max=max(1, epochs * len(dl_tr_on)))
        best_on_score = float("inf")
        best_on_val_eval: tuple[int, dict, tuple | None] | None = None
        last_on_val_eval: tuple[int, dict, tuple | None] | None = None

        for ep in range(1, epochs + 1):
            online_model.train()
            tot_on, nb_on = 0.0, 0
            for x_on, anchor_on, y_on, m_on in dl_tr_on:
                x_on = x_on.to(device, non_blocking=True)
                anchor_on = anchor_on.to(device, non_blocking=True)
                y_on = y_on.to(device, non_blocking=True)
                m_on = m_on.to(device, non_blocking=True)
                opt_on.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    p_on = online_model(x_on)
                loss_on = stage2_multitask_loss(p_on.float(), y_on, m_on, anchor_refl=anchor_on)
                loss_on.backward()
                torch.nn.utils.clip_grad_norm_(online_model.parameters(), 5.0)
                opt_on.step(); sched_on.step()
                tot_on += float(loss_on.detach()); nb_on += 1
            vm_on, vm_on_imgs = evaluate_stage2_model(
                online_model,
                val_online_s,
                goes_arr,
                radar_arr,
                g_mean,
                g_std,
                device=device,
                batch_size=batch,
                workers=workers,
                online_track=True,
                target_mode="advection_residual",
                online_ctx_cache=shared_online_ctx_cache,
            ) if val_online_s else ({}, None)
            last_on_val_eval = (ep, vm_on, vm_on_imgs)
            val_on_rmse = (vm_on.get("refl_p30") or {}).get("rmse")
            score_on = vm_on.get("selection_score")
            if score_on is None:
                score_on = val_on_rmse if val_on_rmse is not None else (tot_on / max(nb_on, 1))
            online_history.append(
                {
                    "epoch": ep,
                    "train_loss": tot_on / max(nb_on, 1),
                    "val_refl_p30_rmse": val_on_rmse,
                    "val_selection_score": vm_on.get("selection_score"),
                    "val_fss_20km_35dbz": ((vm_on.get("refl_p30") or {}).get("fss") or {}).get("fss_20km_35dbz"),
                }
            )
            log(
                f"stage2[online] epoch {ep}/{epochs} train_loss={tot_on / max(nb_on, 1):.4f} "
                f"val_refl_p30_rmse={val_on_rmse} sel_score={score_on}"
            )
            ck_on = {
                "model": online_model.state_dict(),
                "epoch": ep,
                "seed": seed,
                "track": "online_radar_residual",
                "target_mode": "advection_residual",
                "in_channels": STAGE2_ONLINE_CIN,
                "out_channels": list(STAGE2_ALL_OUT_CH),
                "base_channels": unet_base,
                "online_extra_channels": list(STAGE2_ONLINE_EXTRA_CH),
                "g_mean": [float(x) for x in np.asarray(g_mean, dtype=np.float32).ravel()],
                "g_std": [float(x) for x in np.asarray(g_std, dtype=np.float32).ravel()],
                "input": "28 GOES aligned channels + 8 causal radar/advection/motion channels (residual over advection)",
                "refl_scale": REFL_SCALE,
                "prate_scale": PRATE_SCALE,
                "run_id": run_id,
            }
            atomic_torch_save(ck_on, s2_dir / "last_online.pt")
            if math.isfinite(float(score_on)) and float(score_on) < best_on_score:
                best_on_score = float(score_on)
                best_on_val_eval = (ep, vm_on, vm_on_imgs)
                atomic_torch_save(ck_on, best_online_path)
            touch_train_lock()

        best_online_epoch = epochs
        if not best_online_path.is_file() and (s2_dir / "last_online.pt").is_file():
            atomic_copy(s2_dir / "last_online.pt", best_online_path)
            best_on_val_eval = last_on_val_eval
        if best_online_path.is_file():
            best_on_ck = safe_torch_load(best_online_path, map_location=device)
            online_model.load_state_dict(best_on_ck["model"])
            best_online_epoch = int(best_on_ck.get("epoch", epochs))
            online_track_trained = True

        if best_on_val_eval is not None and best_on_val_eval[0] == best_online_epoch:
            val_online_metrics, sample_imgs_on = best_on_val_eval[1], best_on_val_eval[2]
        else:
            val_online_metrics, sample_imgs_on = evaluate_stage2_model(
                online_model,
                val_online_s,
                goes_arr,
                radar_arr,
                g_mean,
                g_std,
                device=device,
                batch_size=batch,
                workers=workers,
                online_track=True,
                target_mode="advection_residual",
                online_ctx_cache=shared_online_ctx_cache,
            ) if val_online_s else ({}, None)
        bench_online_metrics, bench_imgs_on = evaluate_stage2_model(
            online_model,
            bench_online_s,
            goes_arr,
            radar_arr,
            g_mean,
            g_std,
            device=device,
            batch_size=batch,
            workers=workers,
            online_track=True,
            target_mode="advection_residual",
            online_ctx_cache=shared_online_ctx_cache,
        ) if bench_online_s else ({}, None)
        if sample_imgs_on is not None:
            sample_imgs = sample_imgs_on
        elif bench_imgs_on is not None and sample_imgs is None:
            sample_imgs = bench_imgs_on
        del opt_on, dl_tr_on, sched_on

    peak_vram = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    offline_track_summary = {
        "trained": True,
        "track": "offline_satellite",
        "target_mode": "direct",
        "in_channels": STAGE2_OFFLINE_CIN,
        "out_channels": list(STAGE2_ALL_OUT_CH),
        "params": n_params,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "benchmark_samples": len(bench_s),
        "history": history,
        "val_metrics": val_metrics,
        "benchmark_metrics": bench_metrics,
        "best_checkpoint": str(best_path),
    }
    online_track_summary = (
        {
            "trained": True,
            "track": "online_radar_residual",
            "target_mode": "advection_residual",
            "in_channels": STAGE2_ONLINE_CIN,
            "out_channels": list(STAGE2_ALL_OUT_CH),
            "online_extra_channels": list(STAGE2_ONLINE_EXTRA_CH),
            "params": n_online_params,
            "epochs": epochs,
            "best_epoch": best_online_epoch,
            "train_samples": len(train_online_s),
            "val_samples": len(val_online_s),
            "benchmark_samples": len(bench_online_s),
            "history": online_history,
            "val_metrics": val_online_metrics,
            "benchmark_metrics": bench_online_metrics,
            "val_persistence": (
                stage2_persistence_baselines(val_online_s, radar_of, allow_lag10_fallback=True) if val_online_s else {}
            ),
            "val_advection": (
                stage2_advection_baselines(val_online_s, radar_of, allow_lag10_fallback=True) if val_online_s else {}
            ),
            "benchmark_persistence": (
                stage2_persistence_baselines(bench_online_s, radar_of, allow_lag10_fallback=True) if bench_online_s else {}
            ),
            "benchmark_advection": (
                stage2_advection_baselines(bench_online_s, radar_of, allow_lag10_fallback=True) if bench_online_s else {}
            ),
            "best_checkpoint": str(best_online_path),
        }
        if online_track_trained
        else {
            "trained": False,
            "track": "online_radar_residual",
            "skipped_reason": f"only {len(train_online_s)} online causal-radar training samples",
        }
    )

    stage2: dict = {
        "experimental": not bool(online_track_trained),
        "architecture": "two_track_unet",
        "device": str(device),
        "params": n_params,
        "online_params": n_online_params,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_online_epoch": best_online_epoch,
        "seed": seed,
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "benchmark_samples": len(bench_s),
        "history": history,
        "val_metrics": val_metrics,
        "benchmark_metrics": bench_metrics,
        "best_checkpoint": str(best_path),
        "best_online_checkpoint": str(best_online_path) if online_track_trained else None,
        "offline_track": offline_track_summary,
        "online_track": online_track_summary,
        "peak_vram_mib": peak_vram,
        "elapsed_s": round(time.time() - t0, 1),
        "amp": "bfloat16" if use_amp else "off",
    }
    stage2.update(stage2_persistence_baselines(val_s, radar_of))
    stage2.update(stage2_advection_baselines(val_s, radar_of))
    if bench_s:
        stage2["benchmark_persistence"] = stage2_persistence_baselines(bench_s, radar_of)
        stage2["benchmark_advection"] = stage2_advection_baselines(bench_s, radar_of)

    conf_s2_pack = None
    if eval_confirmation and confirm_s:
        conf_s2, _ = evaluate_stage2_model(
            model,
            confirm_s,
            goes_arr,
            radar_arr,
            g_mean,
            g_std,
            device=device,
            batch_size=batch,
            workers=workers,
            online_track=False,
            target_mode="direct",
        )
        conf_s2_on = None
        confirm_online_s: list[dict] = []
        if online_track_trained and online_model is not None:
            confirm_online_s = filter_online_stage2_samples(confirm_s, radar_arr)
            if confirm_online_s:
                conf_s2_on, _ = evaluate_stage2_model(
                    online_model,
                    confirm_online_s,
                    goes_arr,
                    radar_arr,
                    g_mean,
                    g_std,
                    device=device,
                    batch_size=batch,
                    workers=workers,
                    online_track=True,
                    target_mode="advection_residual",
                    online_ctx_cache=shared_online_ctx_cache,
                )
        conf_s2_pack = {
            "stage2": conf_s2,
            "stage2_online": conf_s2_on,
            "stage2_persistence": stage2_persistence_baselines(confirm_s, radar_of),
            "stage2_advection": stage2_advection_baselines(confirm_s, radar_of),
            "stage2_online_persistence": (
                stage2_persistence_baselines(confirm_online_s, radar_of, allow_lag10_fallback=True)
                if confirm_online_s
                else None
            ),
            "stage2_online_advection": (
                stage2_advection_baselines(confirm_online_s, radar_of, allow_lag10_fallback=True)
                if confirm_online_s
                else None
            ),
        }

    if sample_imgs is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            x0, p0, y0, m0 = sample_imgs
            fig, ax = plt.subplots(2, 3, figsize=(15, 7))
            ir = x0[3 * 7 + 4] * g_std[4] + g_mean[4]
            ax[0, 0].imshow(ir, cmap="gray_r"); ax[0, 0].set_title("GOES C13 at t0 (K)")
            for k, (ci, title) in enumerate([(0, "+30 min reflectivity"), (1, "+60 min reflectivity")]):
                yt = np.where(m0[ci] > 0, y0[ci] * REFL_SCALE, np.nan)
                ax[0, 1 + k].imshow(yt, cmap="turbo", vmin=0, vmax=70); ax[0, 1 + k].set_title("target " + title)
                ax[1, 1 + k].imshow(np.clip(p0[ci], 0, None) * REFL_SCALE, cmap="turbo", vmin=0, vmax=70); ax[1, 1 + k].set_title("U-Net " + title)
            ax[1, 0].imshow(np.clip(p0[2], 0, None), cmap="viridis"); ax[1, 0].set_title("U-Net +30 min precip rate (log-scaled)")
            for a in ax.ravel():
                a.axis("off")
            fig.suptitle(f"stage2 validation sample | run {run_id}")
            fig.tight_layout()
            fig.savefig(s2_dir / "val_sample.png", dpi=90)
            plt.close(fig)
        except Exception as e:
            log(f"val_sample.png failed: {e!r}")

    atomic_write_json(s2_dir / "latest_metrics.json", stage2, default=float)
    atomic_copy(s2_dir / "latest_metrics.json", run_dir / "stage2_metrics.json")
    atomic_copy(s1_dir / "metrics.json", run_dir / "stage1_metrics.json")

    del model, online_model, opt, dl_tr
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "stage2": stage2,
        "device": device,
        "val_metrics": val_metrics,
        "bench_metrics": bench_metrics,
        "val_online_metrics": val_online_metrics,
        "bench_online_metrics": bench_online_metrics,
        "val_online_s": val_online_s,
        "bench_online_s": bench_online_s,
        "online_track_trained": online_track_trained,
        "best_path": best_path,
        "best_online_path": best_online_path,
        "conf_s2_pack": conf_s2_pack,
    }

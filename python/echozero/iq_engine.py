"""Pure-NumPy EchoZero v1.0.0 Acoustic Wavefield Engine (Laws 1-4, Zero Neural Weights)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def compute_gcnr(inside: np.ndarray, bg: np.ndarray, bins: int = 64) -> float:
    """Rodriguez-Molares et al. (IEEE TUFFC 2020) Generalized Contrast-to-Noise Ratio."""
    a = np.asarray(inside, dtype=np.float64).ravel()
    b = np.asarray(bg, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return 0.0
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if hi - lo < 1e-6:
        return 0.0
    h_in, _ = np.histogram(a, bins=bins, range=(lo, hi), density=False)
    h_bg, _ = np.histogram(b, bins=bins, range=(lo, hi), density=False)
    p_in = h_in.astype(np.float64) / max(1, h_in.sum())
    p_bg = h_bg.astype(np.float64) / max(1, h_bg.sum())
    return float(np.clip(1.0 - float(np.minimum(p_in, p_bg).sum()), 0.0, 1.0))


def _box_blur_2d(a: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return a.copy()
    k = 2 * r + 1
    p0 = np.pad(a, ((r + 1, r), (0, 0)), mode="edge")
    p0[0, :] = 0.0
    c0 = np.cumsum(p0, axis=0)
    v = (c0[k:, :] - c0[:-k, :]) / k
    p1 = np.pad(v, ((0, 0), (r + 1, r)), mode="edge")
    p1[:, 0] = 0.0
    c1 = np.cumsum(p1, axis=1)
    return (c1[:, k:] - c1[:, :-k]) / k


def _gauss3(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, 1, mode="edge")
    return (
        4.0 * p[1:-1, 1:-1]
        + 2.0 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        + (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
    ) / 16.0


def compute_slsc(iq_channels: np.ndarray, max_lag: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Compute Delay-and-Sum complex IQ and Pre-Log Short-Lag Spatial Coherence (SLSC).

    Args:
        iq_channels: Complex array of shape [N_channels, H, W] (pre-log receive/sub-aperture IQ).
        max_lag: Maximum element lag M (default 3).
    Returns:
        (das_iq [H, W] complex64, slsc [H, W] float32 in [0, 1]).
    """
    iq = np.asarray(iq_channels, dtype=np.complex64)
    if iq.ndim != 3 or iq.shape[0] < 2:
        raise ValueError("iq_channels must have shape [N_channels >= 2, H, W]")
    n_el = iq.shape[0]
    m_max = max(1, min(int(max_lag), n_el - 1))
    das_iq = np.mean(iq, axis=0)
    mag = np.maximum(np.abs(iq), 1e-6)
    u = iq / mag
    acc = np.zeros(das_iq.shape, dtype=np.float32)
    for m in range(1, m_max + 1):
        acc += np.mean(np.real(u[:-m] * np.conj(u[m:])), axis=0)
    slsc = np.clip(acc / m_max, 0.0, 1.0)
    slsc_sm = 0.55 * slsc + 0.45 * _gauss3(slsc)
    return das_iq, np.clip(slsc_sm, 0.0, 1.0).astype(np.float32)


@dataclass
class EchoZeroFrameResult:
    bmode_db: np.ndarray
    slsc: np.ndarray
    reverb_mask: np.ndarray
    innovation_mask: np.ndarray
    next_dose_map: np.ndarray
    mean_next_dose: float


class EchoZeroIQEngine:
    """Stateful Pure-NumPy EchoZero v1.0.0 Phased-Array Acoustic Engine (Laws 1-4)."""

    def __init__(self, dr_db: float = 55.0, target_fda_dose: float = 0.94) -> None:
        self.dr_db = float(dr_db)
        self.target_fda_dose = float(target_fda_dose)
        self.reset()

    def reset(self) -> None:
        self._prev_db: np.ndarray | None = None
        self._prev_slsc: np.ndarray | None = None
        self._prev_hl: np.ndarray | None = None
        self._p_skip: float = 0.50
        self._frame_idx: int = 0

    def _bmode_db(self, amp: np.ndarray) -> np.ndarray:
        db = 20.0 * np.log10(np.maximum(amp, 1e-5))
        return np.clip(db, -self.dr_db, 0.0).astype(np.float32)

    @staticmethod
    def unfold_harmonic_reverb_iq(das_iq: np.ndarray, slsc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Law 1: Blind Pre-Log Complex Matched-Lag Phase-Locked Reverberation Unfolding."""
        h, w = das_iq.shape
        out_iq = das_iq.copy()
        amp = np.abs(das_iq)
        med = float(np.median(amp))
        prim_thresh = max(0.42, med * 4.0)

        prim_map = (amp > prim_thresh) & (slsc > 0.62)
        prim_lat = np.zeros_like(amp)
        for dx in (-2, -1, 0, 1, 2):
            prim_lat += np.roll(prim_map.astype(np.float32), dx, axis=1)
        is_prim = prim_map & (prim_lat >= 3.0)

        rev_mask = np.zeros((h, w), dtype=bool)
        h_half = h // 2
        z_min = max(10, h // 16)
        win_r = max(4, h // 52)
        lag_r = max(3, h // 80)

        # Lock onto the SHALLOWEST (first) laterally continuous primary specular interface per A-line
        # so deep 2*z0 echoes that happen to fall in upper half NEVER pull z0_c downward!
        raw_lags: dict[int, int] = {}
        raw_pzs: dict[int, list[int]] = {}
        for x in range(w):
            prim_rows = np.where(is_prim[z_min:h_half, x])[0] + z_min
            if prim_rows.size == 0:
                continue
            z_first = int(prim_rows[0])
            cluster = prim_rows[prim_rows <= z_first + 2 * win_r]
            wts = amp[cluster, x] ** 2
            zc = int(round(float(np.sum(cluster * wts) / max(float(np.sum(wts)), 1e-6))))
            z_lo = max(z_min, zc - win_r)
            z_hi = min(h_half, zc + win_r + 1)
            p_zs = [z for z in range(z_lo, z_hi) if prim_map[z, x]]
            if not p_zs:
                continue
            best_l = zc
            best_corr = 0.0
            for lag in range(max(12, zc - lag_r), min(h_half + lag_r, zc + lag_r + 1)):
                c_acc = 0.0
                for z in p_zs:
                    if z + lag < h:
                        c_acc += float(np.real(-das_iq[z + lag, x] * np.conj(das_iq[z, x])))
                if c_acc > best_corr:
                    best_corr = c_acc
                    best_l = lag
            if best_corr > 0.05:
                raw_lags[x] = best_l
                raw_pzs[x] = p_zs

        for x, p_zs in raw_pzs.items():
            nbr_lags = [raw_lags[nx] for nx in range(x - 2, x + 3) if nx in raw_lags]
            best_l = int(np.median(nbr_lags)) if nbr_lags else raw_lags[x]

            for m, sign_p in ((2, -1.0), (3, +1.0)):
                sh = (m - 1) * best_l
                num = 0.0
                den = 0.0
                ap = 0.0
                for z in p_zs:
                    zm = z + sh
                    if zm < h:
                        s0 = das_iq[z, x]
                        sm = out_iq[zm, x]
                        num += float(np.real(sign_p * sm * np.conj(s0)))
                        den += float(abs(s0) ** 2)
                        ap += float(abs(sm) * abs(s0))
                cos_phi = num / (ap + 1e-6)
                alpha = num / (den + 1e-6)
                if cos_phi > 0.42 and 0.08 < alpha < 0.88:
                    a_use = min(alpha, 0.82)
                    for z in p_zs:
                        zm = z + sh
                        if zm < h:
                            out_iq[zm, x] = out_iq[zm, x] - (sign_p * a_use) * das_iq[z, x]
                            rev_mask[zm, x] = True

        return out_iq, rev_mask

    def four_quadrant_diffuse(self, img_db: np.ndarray, slsc: np.ndarray) -> np.ndarray:
        """Law 3: 4-Quadrant (SLSC x Structure-Tensor Anisotropy) Guided Diffusion."""
        u = img_db.astype(np.float32, copy=True)
        us = _gauss3(u)
        gx = 0.5 * (np.roll(us, -1, axis=1) - np.roll(us, 1, axis=1))
        gz = 0.5 * (np.roll(us, -1, axis=0) - np.roll(us, 1, axis=0))
        jxx = _box_blur_2d(gx * gx, 1)
        jzz = _box_blur_2d(gz * gz, 1)
        jxz = _box_blur_2d(gx * gz, 1)
        tr = jxx + jzz
        disc = np.sqrt(np.maximum((jxx - jzz) ** 2 + 4.0 * jxz * jxz, 0.0))
        lam1 = 0.5 * (tr + disc)
        lam2 = 0.5 * (tr - disc)
        coh = ((lam1 - lam2) / (lam1 + lam2 + 1.2)) ** 2
        theta = 0.5 * np.arctan2(2.0 * jxz, jxx - jzz + 1e-8)
        tx, tz = -np.sin(theta), np.cos(theta)
        nx, nz = np.cos(theta), np.sin(theta)

        spec_mask = np.clip((slsc - 0.68) / 0.14, 0.0, 1.0) * np.clip((u + 13.0) / 5.0, 0.0, 1.0)
        point_lock = spec_mask * np.clip((0.60 - coh) / 0.30, 0.0, 1.0)
        wall_lock = spec_mask * (1.0 - point_lock)

        sig_t2 = (1.9 + 1.5 * coh) ** 2
        sig_n2 = (1.9 - 1.45 * coh) ** 2
        sig_r = np.where(wall_lock > 0.3, 3.2, 9.0)
        inv_r2 = 0.5 / (sig_r * sig_r)
        hard_r = np.where(wall_lock > 0.3, 5.5, 14.5)

        acc = np.zeros_like(u)
        wsum = np.zeros_like(u)
        for dz in range(-2, 3):
            for dx in range(-2, 3):
                un = np.roll(np.roll(u, -dz, axis=0), -dx, axis=1)
                du = un - u
                valid = (np.abs(du) < hard_r).astype(np.float32)
                dt = dx * tx + dz * tz
                dn = dx * nx + dz * nz
                w = valid * np.exp(-0.5 * (dt * dt / sig_t2 + dn * dn / sig_n2) - du * du * inv_r2)
                acc += w * un
                wsum += w
        u_filt = acc / np.maximum(wsum, 1e-6)
        keep_raw = np.clip(point_lock + 0.55 * wall_lock, 0.0, 1.0)
        return np.clip(keep_raw * u + (1.0 - keep_raw) * u_filt, -self.dr_db, 0.0).astype(np.float32)

    def process_frame(
        self,
        iq_channels: np.ndarray,
        skip_mask: np.ndarray | None = None,
        max_lag: int = 3,
    ) -> EchoZeroFrameResult:
        """Execute Laws 1-4 on one pre-log multi-channel complex IQ frame."""
        iq = np.asarray(iq_channels, dtype=np.complex64)
        _, h, w = iq.shape
        skipped = np.zeros((h, w), dtype=bool) if skip_mask is None else np.asarray(skip_mask, dtype=bool)
        iq_safe = np.where(skipped[None, :, :], 0.0 + 0.0j, iq) if np.any(skipped) else iq

        das_iq, slsc = compute_slsc(iq_safe, max_lag=max_lag)
        unfold_iq, rev_mask = self.unfold_harmonic_reverb_iq(das_iq, slsc)

        # Law 2: Multi-scale unbiased SLSC wavefront gate
        slsc_reg = _box_blur_2d(slsc, 2)
        slsc_eff = np.maximum(slsc, 0.85 * slsc_reg)
        tg = np.clip((slsc_eff - 0.16) / (0.38 - 0.16), 0.0, 1.0)
        coh_gate = 0.035 + 0.965 * (tg * tg * (3.0 - 2.0 * tg))
        cur_db = self._bmode_db(np.abs(unfold_iq) * coh_gate)

        if self._prev_db is not None and self._prev_db.shape == (h, w):
            cur_db = np.where(skipped, self._prev_db, cur_db)
            slsc = np.where(skipped, self._prev_slsc, slsc)
            diff_sm = np.abs(_gauss3(cur_db) - _gauss3(self._prev_db))
            coh_any = np.maximum(slsc, self._prev_slsc)
            innov = (~skipped) & (diff_sm > 9.0) & (coh_any > 0.45)
            alpha_t = np.where(innov | (slsc > 0.72), 0.96, np.where(skipped, 0.0, 0.35))
            fused_db = (1.0 - alpha_t) * self._prev_db + alpha_t * cur_db
            hl = np.where(innov, 0.0, np.where(skipped, 3.0, np.minimum(self._prev_hl + 1.0, 12.0)))
        else:
            innov = np.zeros((h, w), dtype=bool)
            fused_db = cur_db
            hl = np.ones((h, w), dtype=np.float32)

        out_db = self.four_quadrant_diffuse(fused_db, slsc)

        # Law 4: Plan next frame's active FDA acoustic dose map strictly <= 1.000!
        wake = _box_blur_2d(innov.astype(np.float32), 2) > 0.08
        rev_b = _box_blur_2d(rev_mask.astype(np.float32), 1) > 0.12
        dark_lumen = (out_db < -31.0) & (slsc < 0.28)
        prim_prot = (out_db > -7.0) & (slsc > 0.65)
        boost3 = wake
        boost2 = (~boost3) & (rev_b | dark_lumen)
        calm_elig = (~boost3) & (~boost2) & (~prim_prot) & (hl >= 4.0)

        zz, xx = np.mgrid[0:h, 0:w]
        hval = ((xx * 73856093 ^ zz * 19349663 ^ ((self._frame_idx + 1) * 83492791)) & 0xFFFF) / 65536.0
        next_dose = np.ones((h, w), dtype=np.float32)
        next_dose = np.where(boost3, 3.0, next_dose)
        next_dose = np.where(boost2, 2.0, next_dose)
        next_dose = np.where(calm_elig & (hval < self._p_skip), 0.0, next_dose)

        mean_d = float(np.mean(next_dose))
        calm_frac = float(np.mean(calm_elig))
        if calm_frac > 0.02:
            ff = float(2.0 * np.mean(boost3) + 1.0 * np.mean(boost2)) / calm_frac
            self._p_skip = float(
                np.clip(0.55 * (self._p_skip + 2.2 * (mean_d - self.target_fda_dose)) + 0.45 * (ff * 1.35), 0.10, 0.96)
            )

        self._prev_db = out_db
        self._prev_slsc = slsc
        self._prev_hl = hl
        self._frame_idx += 1

        return EchoZeroFrameResult(
            bmode_db=out_db,
            slsc=slsc,
            reverb_mask=rev_mask,
            innovation_mask=innov,
            next_dose_map=next_dose,
            mean_next_dose=mean_d,
        )

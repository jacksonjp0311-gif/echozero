"""CPU-only unit tests for EchoZero v1.0.0 Pure-NumPy IQ SDK (0.0 MB GPU VRAM, 0.0 MB PyTorch)."""

from __future__ import annotations

import os
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import json
import math
from pathlib import Path
import numpy as np
import pytest

from echozero import EchoZeroIQEngine, compute_gcnr, compute_slsc, load_iq_npz
from echozero.cli import compute_canonical_sha256, verify_receipt
from echozero.loaders import analytic_iq_from_rf


def _make_synthetic_iq(h: int = 128, w: int = 128, n_el: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    zz, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gt = np.full((h, w), 0.13, dtype=np.float32)
    # Pleura at z0 = 32, x in [12..60]
    z0 = 32
    pleura = (np.abs(zz - z0) <= 1.2) & (xx >= 12) & (xx <= 60)
    gt[pleura] = 0.92
    # Anechoic cyst at (x=92, z=52), r=14
    cyst = np.hypot(xx - 92.0, zz - 52.0) < 14.0
    cyst_bg = (np.hypot(xx - 92.0, zz - 52.0) > 18.0) & (np.hypot(xx - 92.0, zz - 52.0) < 26.0)
    gt[cyst] = 0.005
    # Real deep vessel right at 2*z0 = 64, x in [72..112]
    deep_real = (np.abs(zz - 2 * z0) <= 1.2) & (xx >= 72) & (xx <= 112)
    gt[deep_real] = 0.65
    # 0.5 mm micro-calcification point at (88, 96)
    calc = np.hypot(xx - 88.0, zz - 96.0) <= 1.1
    gt[calc] = 0.96

    phi = rng.uniform(-np.pi, np.pi, size=(h, w)).astype(np.float32)
    sp = (rng.standard_normal((h, w)) + 1j * rng.standard_normal((h, w))).astype(np.complex64) / math.sqrt(2.0)
    coherent = pleura | deep_real | calc
    base = np.where(coherent, gt * np.exp(1j * phi), gt * (0.45 * np.exp(1j * phi) + 0.85 * sp)).astype(np.complex64)
    ab = rng.normal(0.0, 0.14, size=(n_el, h, w)).astype(np.float32)
    iq = base[None, :, :] * np.exp(1j * ab)

    # Phase-locked harmonic reverberation at 2*z0 = 64 under pleura
    psrc = np.where(pleura, base, 0.0 + 0.0j)
    rev2 = np.zeros((h, w), dtype=np.complex64)
    rev2[z0:, :] = -0.58 * psrc[:-z0, :]
    iq = iq + rev2[None, :, :]

    # Off-axis incoherent clutter (especially inside anechoic cyst)
    camp = 0.088 + 0.060 * cyst.astype(np.float32)
    clut = camp[None, :, :] * (rng.standard_normal((n_el, h, w)) + 1j * rng.standard_normal((n_el, h, w))) / math.sqrt(2.0)
    iq = (iq + clut).astype(np.complex64)
    rev_zone = (np.abs(zz - 2 * z0) <= 1.2) & (xx >= 14) & (xx <= 58)
    return iq, gt, {"cyst": cyst, "cyst_bg": cyst_bg, "rev": rev_zone, "deep_real": deep_real, "calc": calc}


def test_slsc_separates_coherent_target_from_incoherent_cyst():
    iq, _, m = _make_synthetic_iq()
    _, slsc = compute_slsc(iq, max_lag=3)
    assert float(slsc[m["deep_real"]].mean()) > 0.80
    assert float(slsc[m["cyst"]].mean()) < 0.22


def test_law1_reverb_unfolding_erases_ghost_but_preserves_real_deep_target():
    iq, gt, m = _make_synthetic_iq()
    eng = EchoZeroIQEngine()
    das_db = 20.0 * np.log10(np.maximum(np.abs(np.mean(iq, axis=0)), 1e-5))
    gt_db = 20.0 * np.log10(np.maximum(gt, 1e-5))
    res = eng.process_frame(iq)
    das_rev = float(np.mean(np.abs(das_db[m["rev"]] - gt_db[m["rev"]])))
    ez_rev = float(np.mean(np.abs(res.bmode_db[m["rev"]] - gt_db[m["rev"]])))
    ez_deep = float(np.mean(np.abs(res.bmode_db[m["deep_real"]] - gt_db[m["deep_real"]])))
    assert ez_rev < das_rev * 0.45, f"Reverb ghost not suppressed enough: {ez_rev:.2f} vs {das_rev:.2f}"
    assert ez_deep < 1.5, f"Real deep target at 2*z0 damaged: {ez_deep:.2f} dB"


def test_law2_and_law3_boost_cyst_gcnr_and_lock_micro_calcification():
    iq, gt, m = _make_synthetic_iq()
    eng = EchoZeroIQEngine()
    das_db = np.clip(20.0 * np.log10(np.maximum(np.abs(np.mean(iq, axis=0)), 1e-5)), -55.0, 0.0)
    gt_db = np.clip(20.0 * np.log10(np.maximum(gt, 1e-5)), -55.0, 0.0)
    res = eng.process_frame(iq)
    g_das = compute_gcnr(das_db[m["cyst"]], das_db[m["cyst_bg"]])
    g_ez = compute_gcnr(res.bmode_db[m["cyst"]], res.bmode_db[m["cyst_bg"]])
    calc_err = float(np.mean(np.abs(res.bmode_db[m["calc"]] - gt_db[m["calc"]])))
    assert g_ez > g_das + 0.25 and g_ez > 0.90, f"Expected big gCNR jump: {g_ez:.3f} vs {g_das:.3f}"
    assert calc_err < 1.5, f"0.5mm calcification blurred: {calc_err:.2f} dB"


def test_law4_active_fda_dose_cap_stays_below_one():
    iq, _, _ = _make_synthetic_iq()
    eng = EchoZeroIQEngine()
    doses = []
    skip = None
    for _ in range(7):
        res = eng.process_frame(iq, skip_mask=skip)
        doses.append(res.mean_next_dose)
        skip = res.next_dose_map < 0.5
    assert float(np.mean(doses[-3:])) <= 1.000, f"Steady-state FDA dose exceeded 1.000: {doses}"


def test_npz_and_rf_hilbert_loader(tmp_path: Path):
    t = np.linspace(0, 1, 64, dtype=np.float32)
    rf = np.cos(2 * np.pi * 8.0 * t)[None, :, None] * np.ones((4, 64, 16), dtype=np.float32)
    iq_h = analytic_iq_from_rf(rf)
    assert iq_h.shape == (4, 64, 16) and np.iscomplexobj(iq_h)
    # Envelope of pure carrier cos(wt) via Hilbert transform should be ~1.0 in interior
    assert abs(float(np.mean(np.abs(iq_h[:, 8:-8, :]))) - 1.0) < 0.08
    p = tmp_path / "sample_rf.npz"
    np.savez(p, rf=rf)
    loaded = load_iq_npz(p)
    assert loaded.shape == (4, 64, 16) and np.iscomplexobj(loaded)


def test_receipt_canonical_sha256_and_tamper_detection(tmp_path: Path):
    obj = {"schema_version": "echozero.gpu_bench.v1", "version": "1.0.0", "dose": 0.94}
    obj["sha256"] = compute_canonical_sha256(obj)
    p = tmp_path / "rec.json"
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    ok, schema, _, _ = verify_receipt(p)
    assert ok and schema == "echozero.gpu_bench.v1"
    obj["dose"] = 0.42
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    ok2, _, _, _ = verify_receipt(p)
    assert not ok2

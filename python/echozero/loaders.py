"""Real-Sensor Pre-Log Ultrasound IQ / RF Loaders (Verasonics / PICMUS NPZ & HDF5)."""

from __future__ import annotations

from pathlib import Path
import numpy as np


def analytic_iq_from_rf(rf_channels: np.ndarray) -> np.ndarray:
    """Convert real-valued radio-frequency (RF) ultrasound array [N_el, H, W] to complex analytic IQ
    via exact FFT Hilbert transform along axial depth axis 1 (zero SciPy required!)."""
    rf = np.asarray(rf_channels, dtype=np.float32)
    if rf.ndim != 3:
        raise ValueError("rf_channels must have shape [N_el, H, W]")
    h = rf.shape[1]
    spec = np.fft.fft(rf, axis=1)
    filt = np.zeros(h, dtype=np.float32)
    if h % 2 == 0:
        filt[0] = 1.0
        filt[h // 2] = 1.0
        filt[1 : h // 2] = 2.0
    else:
        filt[0] = 1.0
        filt[1 : (h + 1) // 2] = 2.0
    iq = np.fft.ifft(spec * filt[None, :, None], axis=1)
    return iq.astype(np.complex64)


def load_iq_npz(path: str | Path) -> np.ndarray:
    """Load pre-log complex IQ [N_el, H, W] from a standard .npz file (supports complex `iq`,
    split `i`/`q` arrays, or real `rf` data auto-converted via FFT Hilbert transform)."""
    data = np.load(str(path))
    if "iq" in data:
        return np.asarray(data["iq"], dtype=np.complex64)
    if "i" in data and "q" in data:
        return (np.asarray(data["i"], dtype=np.float32) + 1j * np.asarray(data["q"], dtype=np.float32)).astype(np.complex64)
    if "rf" in data:
        return analytic_iq_from_rf(data["rf"])
    raise KeyError(f"Expected 'iq', ('i','q'), or 'rf' arrays in {path}; found {list(data.keys())}")


def load_picmus_rf_or_iq(path: str | Path) -> np.ndarray:
    """Load PICMUS / Verasonics ultrasound dataset (.npz or optional h5py .hdf5)."""
    p = Path(path)
    if p.suffix.lower() == ".npz":
        return load_iq_npz(p)
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Reading .hdf5 PICMUS datasets requires optional `h5py` (pip install h5py). "
            "Standard .npz IQ/RF archives work with zero extra dependencies."
        ) from exc
    with h5py.File(str(p), "r") as f:
        if "US/US_DATASET0000/data/real" in f and "US/US_DATASET0000/data/imag" in f:
            re = np.asarray(f["US/US_DATASET0000/data/real"], dtype=np.float32)
            im = np.asarray(f["US/US_DATASET0000/data/imag"], dtype=np.float32)
            return (re + 1j * im).astype(np.complex64)
        for key in ("iq", "IQ", "rf", "RF"):
            if key in f:
                arr = np.asarray(f[key])
                return arr.astype(np.complex64) if np.iscomplexobj(arr) else analytic_iq_from_rf(arr)
    raise KeyError(f"Unrecognized HDF5 acoustic dataset layout in {p}")

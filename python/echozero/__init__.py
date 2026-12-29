"""EchoZero v1.0.0 Pure-NumPy Phased-Array Ultrasound & Acoustic Reverberation Unfolding SDK.

Zero neural weights (0.0 MB PyTorch / ONNX / TensorFlow). Runs strictly on CPU NumPy.
"""

from .iq_engine import EchoZeroFrameResult, EchoZeroIQEngine, compute_gcnr, compute_slsc
from .loaders import load_iq_npz, load_picmus_rf_or_iq

__version__ = "1.0.0"
__all__ = [
    "EchoZeroIQEngine",
    "EchoZeroFrameResult",
    "compute_gcnr",
    "compute_slsc",
    "load_iq_npz",
    "load_picmus_rf_or_iq",
    "__version__",
]

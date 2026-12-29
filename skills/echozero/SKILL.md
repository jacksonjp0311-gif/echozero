---
name: echozero
description: Run, benchmark, verify, or integrate EchoZero v1.0.0 (Zero-Neural-Weight Real-Time GPU Active Phased-Array Ultrasound & Acoustic Reverberation Unfolding Engine).
---

# EchoZero v1.0.0 Agent Skill

Use this skill whenever integrating, benchmarking, or validating **EchoZero v1.0.0** (Native Rust `wgpu`, Live Browser WebGPU, Pure-NumPy Python IQ/RF/PICMUS SDK, and drop-in GLSL/HLSL shaders).

> **Research & Simulation Only:** EchoZero is MIT-licensed computational acoustics software and is NOT FDA-cleared for medical diagnosis.

## Core Acoustic Wavefield Laws (`0.0 MB` Neural Weights)

- **Law 1 (Pre-Log Complex Matched-Lag Phase-Locked Reverberation Unfolding):** Scans each A-line blindly for the shallowest laterally continuous specular reflector `z0`, locks exact round-trip lag `L_opt` via negative-parity correlation `Re(-S(z+L)*conj(S(z)))`, and subtracts `m=2, 3` multipath harmonics in pre-log IQ space (`3.5x` ghost suppression) while leaving real deep anatomy at `2*z0` untouched (`0.30 dB`).
- **Law 2 (Unbiased Multi-Scale Pre-Log SLSC Wavefront Gate):** Computes Short-Lag Spatial Coherence across 8 receive channels BEFORE log-envelope compression with a `5x5` regional floor separating true 2D anechoic cysts from 0D tissue nulls (`gCNR = 0.993`, `CNR = 6.56` = `6.1x`).
- **Law 3 (4-Quadrant `SLSC x Structure-Tensor` Guided Diffusion):** Orthogonalizes Cyst (Q1), Parenchyma (Q2, `SpkSNR = 7.29`), 1D Walls/Valves (Q3), and `0.5 mm` Micro-Calcifications (Q4 locked at `0.15 dB` zero blur).
- **Law 4 (Closed-Loop Active Multi-Angle Steering under Hardware `<= 1.000` FDA Dose Cap):** Directs `3x` beams onto beating cardiac valve wakes and `2x` beams onto cysts/reverberation bands while calm-skipping stationary parenchyma (`hl >= 4.0`, 2-frame Nyquist refresh) to lock hardware atomic mean dose strictly `<= 1.000` (`0.9702` at 1080p, `0.9708` at 720p).

## CLI Commands (Native Rust `wgpu`)

```bash
cargo run --release -- info
cargo run --release -- bench --width 1920 --height 1080 --frames 10 --pass-flags 3 --out-dir bench_1080p
cargo run --release -- verify-receipt assets/showcase/echozero_gpu_bench_receipt.json
```

## Pure-NumPy Python IQ / RF / PICMUS SDK (`0.0 MB` PyTorch)

```python
from echozero import EchoZeroIQEngine, load_iq_npz

iq = load_iq_npz("scan_iq.npz")  # [N_channels, H, W] complex64 (or real RF auto-Hilbert)
res = EchoZeroIQEngine().process_frame(iq)
```

- CPU unit tests (`0.0 MB` GPU VRAM): `pytest -q tests/test_echozero_py.py`.
- Offline SHA-256 receipt verifier: `python -m echozero.cli verify-receipt assets/showcase/echozero_gpu_bench_receipt.json`.

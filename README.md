<p align="center">
  <img src="assets/banner.svg" alt="EchoZero v1.0 Active Phased-Array Ultrasound & Acoustic Reverberation Unfolding Engine Banner" width="100%" />
</p>

<p align="center">
  <a href="https://jacksonjp0311-gif.github.io/echozero/"><img src="https://img.shields.io/badge/Live_WebGPU_v1.0-Launch_Ultrasound_Sim-00f5c4?style=for-the-badge&logo=webgl&logoColor=020612" alt="Live WebGPU Simulator" /></a>
  <a href="paper/echozero_paper.pdf"><img src="https://img.shields.io/badge/Technical_Paper-PDF_(v1.0)-38bdf8?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Technical Paper PDF" /></a>
  <a href="assets/showcase/echozero_gpu_bench_receipt.json"><img src="https://img.shields.io/badge/SHA--256_Receipt-1080p_Verified-a78bfa?style=for-the-badge" alt="SHA-256 Receipt" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-fbbf24?style=for-the-badge" alt="MIT License" /></a>
</p>

<p align="center">
  <b>0.0 MB Neural Weights</b> | <b>2.59 ms @ 1080p (290 FPS)</b> | <b>0.993 Cyst gCNR (6.1x CNR)</b> | <b>3.5x Reverb Cut</b> | <b>Strict &lt;= 1.000 FDA Dose</b>
</p>

> **Non-Clinical Research Scope:** EchoZero is open-source computational acoustics and GPU beamforming research software (MIT License). It is **not** FDA-cleared or validated for clinical medical diagnosis. See [`docs/CLAIMS_AND_SCOPE.md`](docs/CLAIMS_AND_SCOPE.md).

---

## Why EchoZero?

Conventional ultrasound B-mode pipelines compute `20 * log10(|mean(S_k)|)` right at the front end, then run post-log despeckling filters (Lee/Frost, bilateral, temporal EMA) or heavy neural networks on the resulting greyscale image. Doing so violates four fundamental laws of acoustic wave physics:

1. **Log-Envelope Compression Destroys Spatial Phase Coherence Permanently:** Off-axis sidelobe clutter fills dark anechoic cysts and blood vessels with grey haze (`gCNR = 0.472`). Once phase across phased-array receive channels is discarded, post-log filters cannot distinguish true anechoic cavities from diffuse tissue (`X2` falsification: `gCNR = 0.492`).
2. **Periodic `2*z0` & `3*z0` Reverberation Ghosts Masquerade as Anatomy:** Strong planar acoustic impedance mismatches (pleural line, rib/fascia interfaces, industrial NDT weld plates) trap waves bouncing between the probe and reflector. Blind depth-notch filters erase real deep anatomy located at `2*z0` (`X4` falsification: `16.81 dB` error!).
3. **Isotropic Despeckling Blurs `0.5 mm` Micro-Calcifications & Beating Valves:** Standard variance filters and Gaussian despecklers smear sub-millimeter point scatterers (`2.93 dB` to `10.98 dB` loss) while temporal EMA smears rapidly beating cardiac valves (`7.66 dB` to `9.68 dB` blur).
4. **Strict Acoustic Energy Budgets (FDA Mechanical Index / Thermal Cap):** Firing multi-angle compounded plane waves everywhere exceeds fixed acoustic dose budgets unless stationary parenchyma is throttled safely without lagging fast cyclic heart motion.

**EchoZero v1.0** operates directly in **pre-log 8-channel complex IQ wavefield space** with **zero neural weights (`0.0 MB` AI VRAM)** and **100% hardware-enforced zero-oracle inference** (`gt_acoustic_buf` is physically unbound from Passes 2-4). Running in one cross-vendor GPU compute encoder (`DX12`, `Vulkan`, `Metal`, and live browser `WebGPU`), EchoZero achieves **`2.59 ms` (`289.7 FPS` total) at `1920x1080`** and **`1.02 ms` (`709.1 FPS` total) at `1280x720`** on an integrated AMD Radeon 8060S while keeping hardware-counted FDA acoustic dose strictly **`<= 1.000`** (`0.9702` at 1080p).

<p align="center">
  <img src="assets/showcase/echozero_showcase_compare.webp" alt="EchoZero v1.0 2x2 1080p Comparison" width="100%" />
</p>

> **Live Zero-Install Browser WebGPU Simulator:** [**Launch EchoZero v1.0 in your browser**](https://jacksonjp0311-gif.github.io/echozero/) (Chrome 113+ / Edge 113+ / Safari 26+) to drag/tilt the virtual phased-array probe, toggle **2z0/3z0 Reverberation Ghosts** and **Cyst Clutter**, watch the **beating cardiac valve** tracked live under `<= 1.000` FDA dose, and inspect the **Pre-Log SLSC + Reverb Overlay** directly on your own GPU.

<p align="center">
  <img src="assets/showcase/echozero_webgpu_live.webp" alt="Live Browser WebGPU EchoZero v1.0 Ultrasound Simulator Screenshot" width="100%" />
</p>

---

## Verified Bare-Metal GPU Benchmarks (SHA-256 Sealed)

All measurements below were captured on an **AMD Radeon(TM) 8060S Graphics (DX12)** using `10 ns` hardware GPU `TimestampQuery` counters, hardware `atomicAdd` FDA acoustic dose accounting (`scene_state[0]`), and `10`-frame blind 8-channel pre-log IQ sequences containing an **Anechoic Cyst with Off-Axis Clutter, Pleural Reflector with `2z0` & `3z0` Harmonic Reverberation Ghosts, a Real Deep Vessel placed right at `2z0`, Three `0.5 mm` Micro-Calcifications, an Angled Biopsy Needle, and a Rapidly Beating Cardiac Valve**.

### 1920x1080 Full HD (`flags=3`, Receipt [`86988e48f1d22f43`](assets/showcase/echozero_gpu_bench_receipt.json))

| Method | Mean FDA Dose | Cyst gCNR | Cyst CNR | Reverb 2z0/3z0 (dB) | Real Deep 2z0 (dB) | 0.5mm Calc (dB) | Beating Valve (dB) | Speckle SNR | Filter GPU (ms) | Total FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_raw_das_bmode` | `1.0000` | `0.472` | `1.07` | `9.00` | `0.25` | `0.17` | `0.32` | `1.94` | `0.36` | `893` |
| `1_lee_frost_despeckle` | `1.0000` | `0.861` | `2.49` | `6.64` | `2.12` | `2.93` | `2.27` | `5.78` | `0.82` | `410` |
| `2_temporal_ema` | `1.0000` | `0.620` | `1.42` | `8.97` | `0.15` | `0.11` | `7.66` | `1.98` | `0.54` | `832` |
| `3_echozero_passive_1dose` | `1.0000` | `0.993` | `5.70` | `2.40` | `0.30` | `0.15` | `0.82` | `6.75` | `6.28` | `140` |
| **`4_echozero_active_closed_loop`** | **`0.9702`** | **`0.993`** | **`6.56` (6.1x)** | **`2.55` (3.5x)** | **`0.30`** | **`0.15` (19.5x vs LF)** | **`0.89` (8.6x vs EMA)** | **`7.29` (3.8x)** | **`2.59 ms`** | **`289.7 FPS`** |

### 1280x720 HD (`flags=3`, Receipt [`ae62c88b22ab462f`](assets/showcase/echozero_gpu_bench_720p_receipt.json))

| Method | Mean FDA Dose | Cyst gCNR | Cyst CNR | Reverb 2z0/3z0 (dB) | Real Deep 2z0 (dB) | 0.5mm Calc (dB) | Beating Valve (dB) | Speckle SNR | Filter GPU (ms) | Total FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_raw_das_bmode` | `1.0000` | `0.472` | `1.07` | `9.56` | `0.25` | `0.17` | `0.32` | `1.94` | `1.05` | `310` |
| `1_lee_frost_despeckle` | `1.0000` | `0.862` | `2.49` | `7.25` | `2.05` | `2.92` | `2.27` | `5.80` | `0.18` | `2164` |
| `3_echozero_passive_1dose` | `1.0000` | `0.991` | `5.66` | `2.46` | `0.32` | `0.15` | `0.82` | `6.79` | `0.93` | `843` |
| **`4_echozero_active_closed_loop`** | **`0.9708`** | **`0.992`** | **`6.48` (6.1x)** | **`2.62` (3.6x)** | **`0.31`** | **`0.15`** | **`0.90`** | **`7.34` (3.8x)** | **`1.02 ms`** | **`709.1 FPS`** |

> Under **3.0% LESS total acoustic energy** (`0.9702 <= 1.000` MI), **EchoZero Active Closed-Loop outperforms even EchoZero Passive** on Cyst CNR (`6.56` vs `5.70`) and Parenchyma Speckle SNR (`7.29` vs `6.75`) while matching Passive on `0.5 mm` Micro-Calcification lock (`0.15 dB`) and Real Deep `2z0` preservation (`0.30 dB`).

<p align="center">
  <img src="assets/showcase/echozero_gpu_proof_card.svg" alt="EchoZero v1.0 Hardware Proof Card SVG" width="100%" />
</p>

---

## Visual Forensics: 1:1 1080p Loupe, 15 dB Error Map & Active FDA Dose Steering

<p align="center">
  <img src="assets/showcase/echozero_loupe_1to1.webp" alt="1:1 Native 1080p Ultrasound Crop Comparison" width="100%" />
</p>

<p align="center">
  <img src="assets/showcase/echozero_error_heatmap.webp" alt="15 dB Acoustic Error Heatmap Comparison" width="100%" />
</p>

<p align="center">
  <img src="assets/showcase/echozero_dose_and_slsc.webp" alt="Active FDA Acoustic Dose Map and Pre-Log SLSC Overlay" width="100%" />
</p>

---

## Four Blind Acoustic Laws & Four Honest Falsifications

Every law in EchoZero was discovered and stress-tested inside a blind zero-oracle Python IQ wavefield lab before writing a single GPU compute shader, alongside four honest empirical falsifications (`X1-X4`).

<p align="center">
  <img src="assets/echozero-math.svg" alt="EchoZero Four Acoustic Laws and Four Honest Falsifications" width="100%" />
</p>

---

## Single-Encoder Closed-Loop Pre-Log IQ Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="EchoZero v1.0 Single-Encoder GPU Architecture" width="100%" />
</p>

- **Strictly `<= 4` storage buffers per compute pass:** 100% compatible with default WebGPU limits across Chrome, Edge, Safari, and desktop/mobile GPUs.
- **Hardware-Isolated Zero-Oracle Verification:** `gt_acoustic_buf` is physically absent from Passes 2, 3, and 4.

---

## Quickstart: Clone & Drop In Anywhere

### 1. Native Rust `wgpu` CLI (DX12 / Vulkan / Metal)

```bash
git clone https://github.com/jacksonjp0311-gif/echozero.git
cd echozero

# Inspect GPU adapter & 10 ns hardware timestamp support
cargo run --release -- info

# Reproduce the 1080p bare-metal acoustic benchmark + SHA-256 receipt
cargo run --release -- bench --width 1920 --height 1080 --frames 10 --pass-flags 3 --out-dir bench_1080p

# Verify sealed hardware receipt offline
cargo run --release -- verify-receipt assets/showcase/echozero_gpu_bench_receipt.json
```

### 2. Pure-NumPy Python IQ / RF / PICMUS SDK (`0.0 MB` PyTorch)

```bash
pip install -e .
pytest -q tests/test_echozero_py.py
```

```python
from echozero import EchoZeroIQEngine, load_iq_npz, load_picmus_rf_or_iq

# Load pre-log multi-channel complex IQ [N_channels, H, W] (or real RF auto-converted via FFT Hilbert!)
iq = load_iq_npz("verasonics_iq.npz")
res = EchoZeroIQEngine().process_frame(iq)
# res.bmode_db, res.slsc, res.reverb_mask, res.next_dose_map (mean <= 1.000!)
```

- **Cross-Language Receipt Verification:**
  ```bash
  python -m echozero.cli verify-receipt assets/showcase/echozero_gpu_bench_receipt.json
  ```

### 3. Drop-In Shaders for Medical Research, NDT, & GPU Ultrasound Stacks

| Target | Path | Purpose |
| :--- | :--- | :--- |
| **Canonical WGSL** | [`shaders/wgsl/acoustic_common.wgsl`](shaders/wgsl/acoustic_common.wgsl) | Identical source compiled by Rust `wgpu` and Live WebGPU |
| **Vulkan / OpenGL GLSL 450** | [`shaders/glsl/echozero_aniso_slsc.comp`](shaders/glsl/echozero_aniso_slsc.comp) | Standalone Law 3 4-Quadrant Anisotropic SLSC compute shader |
| **DX12 / NDT HLSL SM6** | [`shaders/hlsl/echozero_aniso_slsc.hlsl`](shaders/hlsl/echozero_aniso_slsc.hlsl) | Standalone HLSL compute shader |

---

## Documentation, Provenance & Scope

- **Technical Paper (v1.0):** [`paper/echozero_paper.pdf`](paper/echozero_paper.pdf) | Markdown source: [`paper/ECHOZERO_PAPER.md`](paper/ECHOZERO_PAPER.md)
- **Claims, Provenance & Non-Clinical Notice:** [`docs/CLAIMS_AND_SCOPE.md`](docs/CLAIMS_AND_SCOPE.md)
- **Agent Integration Skill:** [`skills/echozero/SKILL.md`](skills/echozero/SKILL.md)
- **Sealed Hardware Receipts:** [`1080p Receipt JSON`](assets/showcase/echozero_gpu_bench_receipt.json) | [`720p Receipt JSON`](assets/showcase/echozero_gpu_bench_720p_receipt.json)

## License

Released under the [MIT License](LICENSE). Built by James Jackson (`@unifiedenergy11`).

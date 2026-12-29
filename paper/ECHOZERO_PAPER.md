# EchoZero v1.0: Zero-Neural-Weight Real-Time GPU Active Phased-Array Ultrasound, Pre-Log Reverberation Unfolding, and 4-Quadrant Coherence Control

**James Jackson (`@unifiedenergy11`)**
Independent Computational Acoustics & GPU Wave-Physics Research | Repository: `github.com/jacksonjp0311-gif/echozero` | Version 1.0.0
*Research & Simulation Scope Notice: Open-source MIT computational acoustics software. Not FDA-cleared for clinical medical diagnosis.*

---

## Abstract

Conventional diagnostic and industrial phased-array ultrasound pipelines compute Delay-and-Sum (DAS) log-envelope images (`20 * log10(|mean(S_k)|)`) immediately after receive beamforming and attempt to suppress speckle, clutter, and multipath artifacts in post-log greyscale space. This order of operations irreversibly destroys inter-element wavefront phase coherence, leaving post-log filters and deep B-mode denoisers unable to separate off-axis anechoic cyst fill-in from diffuse soft tissue, unable to unfold periodic `2*z0 / 3*z0` harmonic reverberation ghosts without erasing real deep anatomy, and prone to blurring sub-millimeter micro-calcifications and rapidly beating cardiac valves. We present **EchoZero v1.0**, a zero-neural-weight (`0.0 MB` AI VRAM), hardware-enforced zero-oracle GPU wavefield perception engine operating directly in **pre-log 8-channel complex IQ space (`S_k = I_k + i Q_k`)** inside a single cross-vendor compute encoder (`<= 4` storage buffers/pass on DX12, Vulkan, Metal, and live browser WebGPU). EchoZero integrates **four blind acoustic laws** alongside **four empirically falsified baselines (`X1-X4`)**: (1) complex matched-lag phase-locked harmonic reverberation unfolding (`3.5x` ghost suppression with `0.30 dB` preservation of real deep anatomy at `2*z0`); (2) unbiased multi-scale pre-log Short-Lag Spatial Coherence (`SLSC`) wavefront gating (`gCNR 0.993` vs `0.472` DAS, `6.1x` CNR); (3) 4-quadrant `(SLSC x Structure-Tensor Anisotropy)` diffusion orthogonalizing cysts, parenchyma (`Speckle SNR 7.29`, `3.8x`), 1D walls, and `0.5 mm` micro-calcifications (`0.15 dB` error, `19.5x` sharper than Lee/Frost); and (4) closed-loop active multi-angle plane-wave steering locked strictly below `<= 1.000` normalized FDA mechanical/thermal acoustic dose via hardware GPU `atomicAdd`. On a bare-metal AMD Radeon 8060S, EchoZero runs in **`2.59 ms` (`289.7 FPS` total) at `1920x1080`** and **`1.02 ms` (`709.1 FPS` total) at `1280x720`** at **`0.9702 <= 1.000` FDA dose**, verified by canonical SHA-256 hardware receipts.

---

## 1. Acoustic Wavefield Bottlenecks and Blind Zero-Oracle Isolation

In phased-array ultrasound (`N_el` coherent receive sub-apertures sampling tissue at acoustic speed `c = 1540 m/s`), four distinct physical signal components superpose in complex baseband IQ space before log compression:

1. **Coherent Specular Anatomy & Point Scatterers:** Pleural interfaces, arterial walls, swinging cardiac valve leaflets, biopsy needles, and `0.5 mm` hyperechoic micro-calcifications reflect spatially phase-aligned wavefronts across receive channels (`arg(S_k)` tightly clustered).
2. **Multiplicative Rayleigh Parenchyma Speckle:** Sub-wavelength soft-tissue scatterers generate granular constructive/destructive interference with moderate spatial coherence (`SLSC ~ 0.30..0.68`) and low raw speckle SNR (`~1.94`).
3. **Incoherent Off-Axis Sidelobe Clutter:** Inside dark fluid-filled anechoic cysts and cardiac chambers, off-axis beam sidelobes inject spatially uncorrelated acoustic energy across elements (`SLSC < 0.22`), filling cavities with grey haze (`gCNR = 0.472`).
4. **Periodic Harmonic Multipath Reverberation Ghosts:** Strong planar impedance mismatches at depth `z0` trap waves between the probe face (`z = 0`) and reflector (`z = z0`), generating phase-locked harmonic copies at exact rigid round-trip shifts `z_m = z + (m - 1)*z0` (`m = 2, 3`) with alternating reflection polarity `(-1)^(m-1)`.

**Hardware-Enforced Zero-Oracle Isolation:** To prevent benchmark leakage, the exact noise-free acoustic echogenicity ground truth (`gt_acoustic_buf`) is written strictly in Pass 1 and read strictly in Pass 5 (metrics and error heatmap). Passes 2, 3, and 4 declare zero bind group entries for `gt_acoustic_buf`, enforcing 100% blind inference at the GPU pipeline layout level.

![EchoZero v1.0 2x2 1080p Comparison](../assets/showcase/echozero_showcase_compare.webp)
*Figure 1: Native 1920x1080 bare-metal Radeon 8060S comparison (`flags=3`, 8-channel pre-log IQ). Top row: Raw DAS B-Mode suffers cyst clutter (`gCNR 0.472`) and bright `2z0/3z0` pleural reverberations (`9.00 dB`); Lee/Frost blurs `0.5 mm` micro-calcifications (`2.93 dB`) while leaving ghosts intact (`6.64 dB`). Bottom left: EchoZero Active (`0.970 MI`, `2.59 ms`) clears the anechoic cyst (`gCNR 0.993`, `CNR 6.56`), unfolds both `2z0` and `3z0` ghosts (`2.55 dB`), preserves the real deep vessel at `2z0` (`0.30 dB`), and locks all three `0.5 mm` calcifications (`0.15 dB`).*

---

## 2. The Four Blind Acoustic Wavefield Laws

### Law 1: Pre-Log Complex Matched-Lag Phase-Locked Reverberation Unfolding

A blind depth-notch filter at `2*z0` fails catastrophically whenever real deep anatomy sits at the same depth (`X4` falsification: `16.81 dB` error). Furthermore, reverberation waves from a finite-thickness pulse at `z0` translate rigidly by `(m - 1)*L_opt` rather than stretching pixel coordinates (`2*z`). Pass 2a scans each A-line column `x` blindly for the shallowest laterally continuous primary specular reflector (`|S| > 0.44`, `SLSC > 0.62`, `>= 3/5` horizontal neighbors), computes its weighted centroid `z0_c(x)`, and solves the exact physical round-trip lag `L_opt` via complex negative-parity matched filtering:

$$L_{\text{opt}}(x) = \arg\max_{L \in [z_0 - \Delta, z_0 + \Delta]} \sum_{z \in \mathcal{W}(z_0)} \operatorname{Re}\!\left(-S(z + L, x)\, S^*(z, x)\right)$$

Harmonic reflection gains `alpha_m` (`m = 2` with sign `-1`, `m = 3` with sign `+1`) are estimated across the primary pulse window and subtracted directly in pre-log complex IQ space ONLY when phase alignment `cos(phi_m) > 0.48` and physical decay `alpha_m in (0.08, 0.88)` hold:

$$S_{\text{unfold}}(z + (m - 1) L_{\text{opt}}, x) = S(z + (m - 1) L_{\text{opt}}, x) - (-1)^{m-1} \alpha_m \, S(z, x)$$

Columns lacking a primary specular interface above `2*z0` receive `L_opt = 0`, guaranteeing zero false subtraction on real deep vessels (`0.30 dB` MAE).

### Law 2: Unbiased Multi-Scale Pre-Log SLSC Wavefront Coherence Gate

Strictly BEFORE log-envelope compression, Pass 1 evaluates normalized complex Short-Lag Spatial Coherence (`SLSC`) across the `N_el = 8` unit-phasor receive channels `u_k = S_k / |S_k|` over lags `m = 1..M` (`M = 3`):

$$\text{SLSC}(z, x) = \frac{1}{M} \sum_{m=1}^{M} \frac{1}{N_{\text{el}} - m} \sum_{i=1}^{N_{\text{el}} - m} \operatorname{Re}\!\left(u_i(z, x)\, u_{i+m}^*(z, x)\right)$$

Naive per-pixel `SLSC` gating punches isolated dark pinholes at `0D` Rayleigh destructive-interference nulls inside soft tissue. Pass 2b therefore applies a `5x5` regional floor `SLSC_eff = max(SLSC_sm, 0.85 * SLSC_reg)` inside an unbiased smoothstep gate saturating at `1.000` for `SLSC_eff >= 0.38`. True 2D anechoic cysts maintain low `5x5` regional coherence and drop cleanly to velvet black (`gCNR = 0.993`, `CNR = 6.56 = 6.1x`), while parenchyma retains zero pinhole artifacts.

### Law 3: 4-Quadrant `(SLSC x Structure-Tensor Anisotropy)` Guided Diffusion

Pass 4 computes the smoothed `2x2` local structure tensor `J = G * (grad u grad u^T)` in log-impedance space, extracting eigenvalues `(lam1, lam2)`, anisotropy `C = ((lam1 - lam2)/(lam1 + lam2 + 1.2))^2`, and tangent/normal unit frames `(t, n)`. Coupling `SLSC` with `C` orthogonalizes all four ultrasound tissue regimes cleanly:

1. **Q1 (`SLSC < 0.24`):** Incoherent anechoic cyst & chamber clutter (already collapsed by Law 2).
2. **Q2 (`SLSC in [0.25, 0.70]`):** Multiplicative Rayleigh parenchyma speckle -> edge-stopped anisotropic diffusion raises speckle SNR **`3.8x`** (`7.29` vs `1.94` DAS, beating Lee/Frost `5.78`).
3. **Q3 (`SLSC > 0.70`, `C > 0.60`):** 1D specular contours (arterial walls, cardiac valve, biopsy needle, deep vessel) -> tight `3.2 dB` tangent-only polish preserves sharp wall peaks (`0.30 - 0.89 dB`).
4. **Q4 (`SLSC > 0.70`, `C <= 0.60`):** `0.5 mm` isotropic hyperechoic micro-calcifications -> point-scatterer lock applies **zero spatial blur** (`0.15 dB` error vs `2.93 dB` Lee/Frost and `10.98 dB` isotropic Gaussian).

### Law 4: Closed-Loop Active Multi-Angle Steering under Hardware `<= 1.000` FDA Dose Cap

Pass 0 and Pass 3 implement closed-loop transmit allocation governed by our **Kinematic Stationarity Theorem**: a pixel qualifies for `0x` blue-noise calm skipping ONLY when its coherent persistence `hl >= 4.0`, and skipped pixels clamp output `hl = 3.0` to enforce an exact 2-frame Nyquist refresh (`skip -> 3 -> 4 -> eligible`). Saved acoustic dose is reallocated dynamically into **`3x` multi-angle plane-wave compounding** on the coherent beating cardiac valve wake (`3x3` smoothed shift `> 9.0 dB` & `SLSC > 0.45`) and **`2x` multi-angle clearing** on anechoic cyst interiors and `2z0/3z0` reverberation shadow bands, while hardware `atomicAdd(&scene_state[0], dose)` and a closed-loop PI controller lock mean emitted acoustic dose strictly `<= 1.000`:

$$\bar{D}_{\text{FDA}} = \frac{\text{scene\_state}[0]}{W \cdot H} \le 1.000, \quad \sigma_{\text{clutter}}(D) \propto \frac{1}{\sqrt{\max(1, D)}}$$

![EchoZero v1.0 Architecture](../assets/architecture.svg)
*Figure 2: Single-encoder closed-loop pre-log IQ GPU architecture (`<= 4` storage buffers per pass, `0.0 MB` AI weights, hardware-isolated ground truth).*

---

## 3. Four Honest Empirical Falsifications (`X1-X4`)

Every intuitive ultrasound heuristic that failed blind quantitative testing in `lab_echozero.py` is documented below:

| ID | Falsified Hypothesis | Measured Failure Mode (Blind Lab) | Acoustic Law Replacing It |
| :--- | :--- | :--- | :--- |
| **X1** | Heavy temporal averaging (`0.85/0.15` EMA) | Smeared beating cardiac valve into a thick double-ghost (`Valve MAE 9.68 dB`) | **Law 4** (coherent innovation snap + `3x` wake) |
| **X2** | Post-log coherence proxy after `log(abs(sum S_k))` | Phase destroyed by envelope log; zero cyst clutter cut (`gCNR 0.492` vs `0.497` DAS) | **Law 2** (pre-log 8-ch complex SLSC) |
| **X3** | Isotropic Gaussian despeckling | Erased `0.5 mm` hyperechoic micro-calcifications (`Calc MAE 10.98 dB`, `Valve 5.70 dB`) | **Law 3** (4-quadrant Q4 point-scatterer lock) |
| **X4** | Blind magnitude depth notch at `2*z0` & `3*z0` | Erased real deep anatomical vessel sitting at `2*z0` (`Deep2z0 MAE 16.81 dB`!) | **Law 1** (complex matched-lag phase-lock) |

---

## 4. Bare-Metal GPU Benchmarks & Visual Forensics

We evaluated five complete modes on bare-metal **AMD Radeon(TM) 8060S Graphics (DX12)** with `10 ns` hardware `TimestampQuery` steady-state timers across `1920x1080` and `1280x720` (`flags=3`, 10 frames):

| Resolution & Mode | Mean FDA Dose | Cyst gCNR | Cyst CNR | Reverb (dB) | Deep 2z0 (dB) | 0.5mm Calc (dB) | Valve (dB) | Speckle SNR | Filter (ms) | Total FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1080p** `0_raw_das_bmode` | `1.0000` | `0.472` | `1.07` | `9.00` | `0.25` | `0.17` | `0.32` | `1.94` | `0.36` | `893.0` |
| **1080p** `1_lee_frost_despeckle` | `1.0000` | `0.861` | `2.49` | `6.64` | `2.12` | `2.93` | `2.27` | `5.78` | `0.82` | `410.0` |
| **1080p** `2_temporal_ema` | `1.0000` | `0.620` | `1.42` | `8.97` | `0.15` | `0.11` | `7.66` | `1.98` | `0.54` | `832.0` |
| **1080p** `3_echozero_passive_1dose` | `1.0000` | `0.993` | `5.70` | `2.40` | `0.30` | `0.15` | `0.82` | `6.75` | `6.28` | `140.0` |
| **1080p `4_echozero_active_closed_loop`** | **`0.9702`** | **`0.993`** | **`6.56`** | **`2.55`** | **`0.30`** | **`0.15`** | **`0.89`** | **`7.29`** | **`2.59`** | **`289.7`** |
| **720p** `0_raw_das_bmode` | `1.0000` | `0.472` | `1.07` | `9.56` | `0.25` | `0.17` | `0.32` | `1.94` | `1.05` | `310.0` |
| **720p** `1_lee_frost_despeckle` | `1.0000` | `0.862` | `2.49` | `7.25` | `2.05` | `2.92` | `2.27` | `5.80` | `0.18` | `2164.0` |
| **720p** `3_echozero_passive_1dose` | `1.0000` | `0.991` | `5.66` | `2.46` | `0.32` | `0.15` | `0.82` | `6.79` | `0.93` | `843.0` |
| **720p `4_echozero_active_closed_loop`** | **`0.9708`** | **`0.992`** | **`6.48`** | **`2.62`** | **`0.31`** | **`0.15`** | **`0.90`** | **`7.34`** | **`1.02`** | **`709.1`** |

![15 dB Acoustic Error Heatmap](../assets/showcase/echozero_error_heatmap.webp)
*Figure 3: `15 dB` acoustic echogenicity error heatmap (`1920x1080`). Left: Raw DAS exhibits severe yellow error inside the anechoic cyst, cardiac chamber, and `2z0/3z0` pleural ghosts. Right: EchoZero Active collapses reverberation ghosts `3.5x`, boosts cyst CNR `6.1x`, and keeps parenchyma quiet (`Speckle SNR 7.29`) at `0.9702` FDA dose.*

![Active FDA Dose Map and Pre-Log SLSC Overlay](../assets/showcase/echozero_dose_and_slsc.webp)
*Figure 4: Left: Active FDA acoustic dose steering (`0.9702 <= 1.000`) focusing gold `3x` beams onto the beating cardiac valve and cyan `2x` beams onto the anechoic cyst and `2z0/3z0` reverberation bands while dark navy `0x` skips calm tissue. Right: Pre-log SLSC coherence map highlighting unfolded harmonic reverberation ghosts in crimson while leaving the real deep `2z0` vessel emerald.*

---

## 5. Research Ecosystem, Limitations, and Reproducibility

Alongside the native Rust `wgpu` engine and zero-install live browser WebGPU simulator (`68 FPS` at `960x540`, `0` console/network errors), EchoZero ships a Pure-NumPy Python SDK (`0.0 MB` PyTorch) with FFT Hilbert RF-to-IQ conversion and Verasonics/PICMUS `.npz`/`.hdf5` loaders (`python/echozero/loaders.py`), plus standalone GLSL 450 and HLSL SM6 compute shaders.

**Honest Scope and Non-Clinical Notice:** EchoZero is research and simulation software, NOT an FDA-cleared diagnostic medical device. Law 1 targets axial planar reverberations (`z + (m-1)*L_opt`); oblique curved double-bounce scatterers between internal structures require 2D Kirchhoff migration. All bare-metal receipts (`86988e48f1d22f43` for 1080p, `ae62c88b22ab462f` for 720p) verify offline in both Rust (`echozero verify-receipt`) and Python (`python -m echozero.cli verify-receipt`).

---

## References

1. Lediju, M. A., Trahey, G. E., Byram, B. C., Dahl, J. J. "Short-Lag Spatial Coherence of Backscattered Echoes: Imaging Characteristics," *IEEE TUFFC*, 2011.
2. Rodriguez-Molares, A., Rindal, O. M. H., D'hooge, J., et al. "The Generalized Contrast-to-Noise Ratio: A Formal Definition for Lesion Detectability," *IEEE TUFFC*, 2020.
3. Montaldo, G., Tanter, M., Bercoff, J., Benech, N., Fink, M. "Coherent Plane-Wave Compounding for Very High Frame Rate Ultrasonography and Transient Elastography," *IEEE TUFFC*, 2009.
4. Weickert, J. "Coherence-Enhancing Diffusion Filtering," *International Journal of Computer Vision*, 1999.
5. U.S. FDA, *Marketing Clearance of Diagnostic Ultrasound Systems and Transducers* (Mechanical Index & Thermal Index Acoustic Output Limits).

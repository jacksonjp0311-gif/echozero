// ============================================================================
// Pass 1: 8-Channel Pre-Log Complex IQ Phased-Array Ultrasound Acquisition
//   + Pre-Log Short-Lag Spatial Coherence (SLSC, lags m=1..3)
//   + Hardware-Isolated Exact Acoustic Echogenicity Ground Truth (gt_acoustic_buf)!
// Strictly 3 storage buffers! gt_acoustic_buf is NEVER bound to Passes 2, 3, or 4!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> dose_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> raw_iq_slsc: array<vec4<f32>>; // (das_re, das_im, slsc, dose)
@group(0) @binding(3) var<storage, read_write> gt_acoustic_buf: array<vec4<f32>>; // (gt_db, region_id, is_reverb_zone, gt_amp)

fn eval_true_field(px: u32, py: u32, a: AnatomySample) -> vec2<f32> {
    // Deterministic anatomical tissue scatterer lattice (resolution-independent quantized grid!)
    let gx = u32(clamp(f32(px) * (320.0 / f32(u.width)), 0.0, 319.0));
    let gy = u32(clamp(f32(py) * (256.0 / f32(u.height)), 0.0, 255.0));
    let stat_seed = gx * 1973u + gy * 9277u + 1337u;
    let base_phi = (rand01(stat_seed) * 2.0 - 1.0) * PI;
    let e_base = vec2<f32>(cos(base_phi), sin(base_phi));
    if (a.is_coherent > 0.5) {
        return a.gt_amp * e_base;
    }
    let sp = randn_pair(stat_seed ^ 0x517CC1B7u) * 0.70710678;
    return a.gt_amp * (0.45 * e_base + 0.85 * sp);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let d_info = dose_buf[idx];
    let dose = d_info.x;

    let an = sample_anatomy(gid.x, gid.y, u.width, u.height, u.time_val, u.probe_x, u.probe_tilt);
    let gt_db = bmode_db(an.gt_amp);
    gt_acoustic_buf[idx] = vec4<f32>(gt_db, an.region_id, an.is_reverb_zone, an.gt_amp);

    // 0x calm skipped pixel -> sensor does not emit acoustic energy!
    if (dose < 0.5) {
        raw_iq_slsc[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let true_iq = eval_true_field(gid.x, gid.y, an);

    // Periodic phase-locked pleural reverberation ghosts at exact rigid shifts +z0 (m=2) & +2*z0 (m=3)!
    var reverb_iq = vec2<f32>(0.0, 0.0);
    let reverb_on = (u.pass_flags & 1u) != 0u;
    if (reverb_on) {
        let z0_px = u32(round(22.0 * f32(u.height) / DEPTH_MM));
        if (gid.y >= z0_px) {
            let py1 = gid.y - z0_px;
            let a1 = sample_anatomy(gid.x, py1, u.width, u.height, u.time_val, u.probe_x, u.probe_tilt);
            if (a1.region_id > 0.5 && a1.region_id < 1.5) {
                let s1 = eval_true_field(gid.x, py1, a1);
                reverb_iq = reverb_iq + (-0.58) * s1; // exact pi phase inversion (-1)^1
            }
        }
        if (gid.y >= 2u * z0_px) {
            let py2 = gid.y - 2u * z0_px;
            let a2 = sample_anatomy(gid.x, py2, u.width, u.height, u.time_val, u.probe_x, u.probe_tilt);
            if (a2.region_id > 0.5 && a2.region_id < 1.5) {
                let s2 = eval_true_field(gid.x, py2, a2);
                reverb_iq = reverb_iq + 0.34 * s2; // exact (-1)^2 polarity
            }
        }
        // Multi-angle plane-wave transmit parallax attenuates multipath reverberation cleanly!
        let rev_atten = select(1.0, 0.72, dose >= 1.5);
        reverb_iq = reverb_iq * rev_atten;
    }

    // Off-axis sidelobe clutter & thermal electronics noise (incoherent across the 8 sub-aperture elements!)
    let clutter_on = (u.pass_flags & 2u) != 0u;
    let is_cyst = select(0.0, 1.0, an.region_id > 1.5 && an.region_id < 2.5);
    let is_dark = select(0.0, 1.0, an.gt_amp < 0.02);
    let clut_base = select(0.030, 0.088 + 0.048 * is_cyst + 0.036 * is_dark, clutter_on);
    let clut_amp = clut_base / sqrt(max(1.0, dose));

    // Synthesize 8 coherent sub-aperture receive channels S_0..S_7 -> DAS + Pre-Log SLSC (lags 1..3)!
    var unit_ch: array<vec2<f32>, 8>;
    var sum_iq = vec2<f32>(0.0, 0.0);
    let pix_seed = (gid.x * 374761393u) ^ (gid.y * 668265263u) ^ (u.frame_idx * 2246822519u);

    for (var el: u32 = 0u; el < 8u; el = el + 1u) {
        let es = pix_seed ^ (el * 3266489917u + 1013904223u);
        let n_ab = randn_pair(es);
        let aberr = 0.14 * n_ab.x;
        let ca = cos(aberr);
        let sa = sin(aberr);
        // Primary coherent echo rotated by element phase aberration
        let p_iq = vec2<f32>(true_iq.x * ca - true_iq.y * sa, true_iq.x * sa + true_iq.y * ca);
        // Multipath reverberation echo
        let ca_r = cos(0.06 * aberr);
        let sa_r = sin(0.06 * aberr);
        let r_iq = vec2<f32>(reverb_iq.x * ca_r - reverb_iq.y * sa_r, reverb_iq.x * sa_r + reverb_iq.y * ca_r);
        // Spatially incoherent off-axis sidelobe clutter
        let cl = randn_pair(es ^ 0xA5A5A5A5u) * (clut_amp * 0.70710678);

        let s_el = p_iq + r_iq + cl;
        sum_iq = sum_iq + s_el;
        let m_el = max(length(s_el), 1e-6);
        unit_ch[el] = s_el / m_el;
    }

    let das_iq = sum_iq * 0.125;

    // Exact Pre-Log Short-Lag Spatial Coherence (SLSC) over lags m = 1, 2, 3!
    var c1: f32 = 0.0;
    for (var i: u32 = 0u; i < 7u; i = i + 1u) { c1 = c1 + dot(unit_ch[i], unit_ch[i + 1u]); }
    var c2: f32 = 0.0;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) { c2 = c2 + dot(unit_ch[i], unit_ch[i + 2u]); }
    var c3: f32 = 0.0;
    for (var i: u32 = 0u; i < 5u; i = i + 1u) { c3 = c3 + dot(unit_ch[i], unit_ch[i + 3u]); }
    let slsc = clamp((c1 / 7.0 + c2 / 6.0 + c3 / 5.0) / 3.0, 0.0, 1.0);

    raw_iq_slsc[idx] = vec4<f32>(das_iq.x, das_iq.y, slsc, dose);
}

// ============================================================================
// EchoZero v1.0.0: Canonical Acoustic Wavefield Physics & Shared Uniforms
// Zero Neural Weights | Hardware-Isolated Ground Truth | Strictly <= 5 Buffers
// ============================================================================

struct Uniforms {
    width: u32,
    height: u32,
    frame_idx: u32,
    mode: u32,       // 0=Raw DAS, 1=Lee/Frost, 2=Temp EMA, 3=EchoZero Passive, 4=EchoZero Active, 5=GT
    time_val: f32,
    dt_step: f32,
    p_skip: f32,
    view_mode: u32,  // 0=B-Mode, 1=15dB Error, 2=Active FDA Dose, 3=SLSC+Reverb Overlay, 4=4-Quad Phase
    probe_x: f32,    // Interactive lateral probe pan (mm)
    probe_tilt: f32, // Interactive probe steer angle (rad)
    gain_db: f32,    // Interactive TGC/gain trim (dB)
    split_x: f32,
    pass_flags: u32, // bit 0: pleural reverberation ghosts ON, bit 1: strong off-axis cyst clutter ON
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

const DR_DB: f32 = 55.0;
const DEPTH_MM: f32 = 80.0;
const WIDTH_MM: f32 = 80.0;
const PI: f32 = 3.14159265359;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: u32) -> f32 {
    return f32(pcg_hash(seed) & 0x00FFFFFFu) / 16777216.0;
}

fn randn_pair(seed: u32) -> vec2<f32> {
    let u1 = max(1e-6, rand01(seed));
    let u2 = rand01(seed ^ 0x9E3779B9u);
    let r = sqrt(-2.0 * log(u1));
    let ang = 6.283185307 * u2;
    return vec2<f32>(r * cos(ang), r * sin(ang));
}

fn bmode_db(amp: f32) -> f32 {
    let db = 20.0 * log(max(amp, 1e-5)) / 2.302585093;
    return clamp(db, -DR_DB, 0.0);
}

struct AnatomySample {
    gt_amp: f32,
    region_id: f32,     // 0=tissue_bg, 1=pleura, 2=cyst, 3=cyst_bg, 4=valve_wall, 5=deep_real_2z0, 6=calc_0p5mm, 7=needle, 8=art_lumen
    is_coherent: f32,   // 1.0 for deterministic specular structures, 0.0 for Rayleigh parenchyma/clutter
    is_reverb_zone: f32,// 1.0 strictly on exact 2*z0 & 3*z0 reverberation ghost bands under pleura
};

fn sample_anatomy(px: u32, py: u32, w: u32, h: u32, t_val: f32, probe_x: f32, probe_tilt: f32) -> AnatomySample {
    let u_n = (f32(px) + 0.5) / f32(w);
    let v_n = (f32(py) + 0.5) / f32(h);
    let z_raw = v_n * DEPTH_MM;
    let x_raw = (u_n - 0.5) * WIDTH_MM + probe_x;

    // Subtle probe tilt transformation around transducer center (0, 0)
    let ct = cos(probe_tilt);
    let st = sin(probe_tilt);
    let x_mm = x_raw * ct - z_raw * st;
    let z_mm = x_raw * st + z_raw * ct;

    let dz_f = (z_mm - 56.0) / 7.0;
    var amp = 0.125 + 0.025 * exp(-(dz_f * dz_f));
    var rid = 0.0;
    var coh = 0.0;

    // 1. Strong horizontal pleural / rib fascia reflector at z0 = 22.0 mm, x in [-30, +4] mm
    let z0_mm = 22.0;
    let is_pleura = abs(z_mm - z0_mm) < 0.85 && x_mm > -30.0 && x_mm < 4.0;
    if (is_pleura) {
        amp = 0.92;
        rid = 1.0;
        coh = 1.0;
    }

    // 2. Anechoic cyst (dark fluid cavity -46 dB = 0.005)
    let cyst_d = length(vec2<f32>(x_mm - 16.0, z_mm - 32.0));
    if (cyst_d > 10.5 && cyst_d < 16.0 && z_mm > 24.5 && z_mm < 44.0 && x_mm > 5.0 && rid == 0.0) {
        rid = 3.0; // cyst reference background ring for gCNR / CNR!
    }
    if (cyst_d < 8.0) {
        amp = 0.005;
        rid = 2.0;
        coh = 0.0;
    } else if (cyst_d >= 7.8 && cyst_d <= 8.8) {
        amp = 0.34;
        rid = 3.5;
        coh = 1.0;
    }

    // 3. Pulsing cardiac / arterial chamber + rapidly beating valve leaflet!
    let phase = 2.0 * PI * (t_val / 8.0);
    let r_art = 6.8 + 1.25 * sin(phase);
    let art_cx = -14.0;
    let art_cz = 56.0;
    let art_d = length(vec2<f32>(x_mm - art_cx, z_mm - art_cz));
    if (art_d < r_art) {
        amp = 0.006;
        rid = 8.0;
        coh = 0.0;
    } else if (art_d >= r_art - 0.5 && art_d <= r_art + 1.0) {
        amp = 0.44;
        rid = 4.0;
        coh = 1.0;
    }

    let ang = -0.55 + 0.95 * sin(phase);
    let vx = x_mm - (art_cx - 4.2);
    let vz = z_mm - art_cz;
    let ca = cos(ang);
    let sa = sin(ang);
    let along = vx * ca + vz * sa;
    let perp = -vx * sa + vz * ca;
    if (along >= 0.0 && along <= 8.6 && abs(perp) <= 0.72) {
        amp = 0.84;
        rid = 4.0;
        coh = 1.0;
    }

    // 4. REAL deep anatomical vessel wall placed right at z = 2 * z0 = 44.0 mm, x in [+6, +28] mm!
    if (abs(z_mm - 2.0 * z0_mm) < 0.95 && x_mm > 6.0 && x_mm < 28.0) {
        amp = 0.64;
        rid = 5.0;
        coh = 1.0;
    }

    // 5. Three 0.5 mm hyperechoic micro-calcifications (point scatterers!)
    let c0 = length(vec2<f32>(x_mm - 14.0, z_mm - 54.0));
    let c1 = length(vec2<f32>(x_mm - 20.0, z_mm - 58.0));
    let c2 = length(vec2<f32>(x_mm - 8.0,  z_mm - 62.0));
    if (c0 <= 0.75 || c1 <= 0.75 || c2 <= 0.75) {
        amp = 0.96;
        rid = 6.0;
        coh = 1.0;
    }

    // 6. Angled hyperechoic biopsy needle shaft entering from upper right toward cyst
    let s_n = (x_mm - 33.0) * (-0.78) + (z_mm - 8.0) * 0.625;
    let p_n = -(x_mm - 33.0) * 0.625 + (z_mm - 8.0) * (-0.78);
    if (s_n >= 0.0 && s_n <= 24.0 && abs(p_n) <= 0.55) {
        amp = 0.88;
        rid = 7.0;
        coh = 1.0;
    }

    // Exact reverberation ghost zones under the pleura at 2*z0 & 3*z0 (only for metric evaluation in Pass 5!)
    let in_rev2 = abs(z_mm - 2.0 * z0_mm) < 1.05 && x_mm > -30.0 && x_mm < 4.0;
    let in_rev3 = abs(z_mm - 3.0 * z0_mm) < 1.05 && x_mm > -30.0 && x_mm < 4.0;
    let rev_z = select(0.0, 1.0, in_rev2 || in_rev3);

    // Clean parenchyma background tag (rid == 9.0 for tissue speckle SNR evaluation)
    if (rid == 0.0 && rev_z < 0.5 && z_mm > 26.0 && z_mm < 40.0 && x_mm > -28.0 && x_mm < -2.0) {
        rid = 9.0;
    }

    var out: AnatomySample;
    out.gt_amp = amp;
    out.region_id = rid;
    out.is_coherent = coh;
    out.is_reverb_zone = rev_z;
    return out;
}

// ============================================================================
// Pass 5: EchoZero Clinical Ultrasound Visualizer (5 Live View Modes!)
//   0 = Clinical B-Mode Phosphor Display (with crisp millimeter depth ticks)
//   1 = 15 dB Acoustic Error Heatmap (Magma vs Exact Echogenicity GT)
//   2 = Active FDA Acoustic Dose Steering Map (0x-3x <= 1.000 MI Cap!)
//   3 = Pre-Log SLSC Phase Coherence + Unfolded Reverberation Overlay
//   4 = 4-Quadrant Acoustic Phase Plane (Cyst / Parenchyma / 1D Wall / 0.5mm Calc)
// Strictly 4 storage buffers!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> curr_state: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gt_acoustic_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dose_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_rgba: array<vec4<f32>>;

fn bmode_phosphor(db_val: f32) -> vec3<f32> {
    let n = clamp((db_val + u.gain_db + DR_DB) / DR_DB, 0.0, 1.0);
    // Clean medical blue-slate high-contrast clinical B-mode LUT
    return vec3<f32>(
        clamp(pow(n, 1.04) * 0.94, 0.0, 1.0),
        clamp(pow(n, 0.98) * 0.98, 0.0, 1.0),
        clamp(pow(n, 0.90) * 1.00, 0.0, 1.0)
    );
}

fn magma_err_db(err_db: f32) -> vec3<f32> {
    let v = clamp(err_db / 15.0, 0.0, 1.0);
    let r = clamp(v * 2.25 - 0.10, 0.0, 1.0);
    let g = clamp(v * 1.55 - 0.34, 0.0, 1.0);
    let b = clamp(0.10 + v * 1.35 - max(0.0, v - 0.55) * 2.0, 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let cs = curr_state[idx];
    let gt = gt_acoustic_buf[idx];
    let dm = dose_buf[idx];

    let db_show = select(cs.x, gt.x, u.mode == 5u);
    var col = bmode_phosphor(db_show);

    if (u.view_mode == 1u) {
        // 15 dB Acoustic Error Heatmap vs Exact Echogenicity GT
        col = magma_err_db(abs(db_show - gt.x));
    } else if (u.view_mode == 2u) {
        // Active FDA Acoustic Dose Steering Map (0x-3x <= 1.000 Cap)
        let d = dm.x;
        if (d < 0.5) {
            col = mix(col * 0.25, vec3<f32>(0.04, 0.08, 0.20), 0.82); // 0x Calm Parenchyma Skip
        } else if (d < 1.5) {
            col = mix(col * 0.45, vec3<f32>(0.05, 0.38, 0.48), 0.58); // 1x Nominal / Primary Lock
        } else if (d < 2.5) {
            col = mix(col * 0.45, vec3<f32>(0.16, 0.80, 0.99), 0.82); // 2x Cyst Clutter & Reverb Clearing
        } else {
            col = mix(col * 0.45, vec3<f32>(1.00, 0.78, 0.12), 0.90); // 3x Beating Cardiac Valve Wake!
        }
    } else if (u.view_mode == 3u) {
        // Pre-Log SLSC Phase Coherence + Unfolded Reverberation Ghost Overlay
        let slsc = clamp(cs.z, 0.0, 1.0);
        let flags = u32(round(cs.w));
        let is_rev = (flags & 2u) != 0u;
        let is_innov = (flags & 1u) != 0u;
        col = mix(vec3<f32>(0.02, 0.04, 0.10), vec3<f32>(0.0, 0.94, 0.76), pow(slsc, 0.85));
        if (is_rev) {
            col = mix(col, vec3<f32>(0.98, 0.28, 0.44), 0.84); // Crimson = Unfolded Harmonic Ghost!
        } else if (is_innov) {
            col = mix(col, vec3<f32>(1.0, 0.76, 0.14), 0.80);  // Gold = Beating Valve Motion!
        }
    } else if (u.view_mode == 4u) {
        // 4-Quadrant Acoustic Phase Plane Visualization
        let slsc = cs.z;
        if (slsc < 0.24) {
            col = vec3<f32>(0.04, 0.06, 0.18); // Q1: Anechoic Incoherent Clutter Cavity
        } else if (slsc > 0.70 && db_show > -12.0) {
            col = vec3<f32>(0.00, 0.96, 0.78); // Q3/Q4: Specular Anatomy & 0.5mm Calc Lock
        } else {
            col = mix(vec3<f32>(0.08, 0.20, 0.34), vec3<f32>(0.24, 0.64, 0.86), (db_show + DR_DB) / DR_DB); // Q2: Parenchyma
        }
    }

    // Subtle right-edge clinical centimeter depth ruler ticks (every 10 mm along 80 mm depth)
    let z_mm = (f32(gid.y) + 0.5) * (DEPTH_MM / f32(u.height));
    let near_cm = abs(fract(z_mm / 10.0 + 0.5) - 0.5) * 10.0 < 0.22;
    let tick_w = max(6u, u.width / 120u);
    if (near_cm && gid.x + tick_w >= u.width && u.view_mode == 0u) {
        col = mix(col, vec3<f32>(0.0, 0.96, 0.77), 0.65);
    }

    out_rgba[idx] = vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), db_show);
}

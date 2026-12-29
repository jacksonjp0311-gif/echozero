// ============================================================================
// Pass 0 (Law 4): Closed-Loop Active Phased-Array Multi-Angle Beam Budget
//   under Strict Hardware <= 1.000 FDA Acoustic Dose Cap + Kinematic Stationarity!
// Strictly 3 storage buffers! gt_acoustic_buf NEVER bound!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> prev_state: array<vec4<f32>>;  // (final_db, hl, slsc, flags)
@group(0) @binding(2) var<storage, read_write> dose_buf: array<vec4<f32>>; // (dose, is_wake, is_rev, is_prim)
@group(0) @binding(3) var<storage, read_write> scene_state: array<atomic<u32>>;

// Entry 0a: Reset per-frame hardware acoustic dose atomic counters
@compute @workgroup_size(64, 1, 1)
fn main_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < 32u) {
        atomicStore(&scene_state[gid.x], 0u);
    }
}

// Entry 0b: Closed-Loop Multi-Angle FDA Dose Allocator + Hardware atomicAdd Accounting
@compute @workgroup_size(8, 8, 1)
fn main_beam_budget(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;

    // Modes 0..3 & cold frames 0..1 emit nominal 1.0x single-angle transmit dose
    if (u.mode != 4u || u.frame_idx < 2u) {
        dose_buf[idx] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        atomicAdd(&scene_state[0], 1u);
        return;
    }

    let st = i32(max(1u, u.width / 320u));
    let ps = prev_state[idx];
    let prev_db = ps.x;
    let prev_hl = ps.y;
    let prev_slsc = ps.z;
    let pflags = u32(round(ps.w));

    // Dilate prior coherent beating-valve wake (5x5) & reverberation shadow band (3x3)
    var wake_hits: u32 = 0u;
    var rev_hits: u32 = 0u;
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let yy = u32(clamp(i32(gid.y) + dy * st, 0, i32(u.height) - 1));
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let xx = u32(clamp(i32(gid.x) + dx * st, 0, i32(u.width) - 1));
            let nf = u32(round(prev_state[yy * u.width + xx].w));
            if ((nf & 1u) != 0u) {
                wake_hits = wake_hits + 1u;
            }
            if (abs(dx) <= 1 && abs(dy) <= 1 && (nf & 2u) != 0u) {
                rev_hits = rev_hits + 1u;
            }
        }
    }

    let is_wake = wake_hits >= 2u;
    let is_rev = rev_hits >= 1u;
    let is_dark_lumen = (prev_db < -31.0) && (prev_slsc < 0.28);
    // Protect primary strong specular reflectors (keeps fresh complex phase S(z0) for Law 1!)
    let is_prim = ((pflags & 4u) != 0u) || (prev_db > -7.0 && prev_slsc > 0.65);

    var dose: u32 = 1u;
    if (is_wake) {
        dose = 3u;
        atomicAdd(&scene_state[1], 1u);
    } else if (is_rev || is_dark_lumen) {
        dose = 2u;
        atomicAdd(&scene_state[2], 1u);
    } else if (!is_prim && prev_hl >= 4.0) {
        // Kinematic Stationarity Theorem (pred_hl >= 4.0) + exact 2-frame Nyquist refresh!
        atomicAdd(&scene_state[3], 1u);
        let h = rand01((gid.x * 73856093u) ^ (gid.y * 19349663u) ^ (u.frame_idx * 83492791u + 17u));
        if (h < u.p_skip) {
            dose = 0u;
        }
    }

    atomicAdd(&scene_state[0], dose);
    dose_buf[idx] = vec4<f32>(
        f32(dose),
        select(0.0, 1.0, is_wake),
        select(0.0, 1.0, is_rev || is_dark_lumen),
        select(0.0, 1.0, is_prim)
    );
}

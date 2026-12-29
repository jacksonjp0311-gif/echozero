// ============================================================================
// Pass 4 (Law 3): 4-Quadrant (SLSC x Structure-Tensor Anisotropy) Coherence-Guided
//   Diffusion in Log-Impedance Space + Fair Baseline Modes (DAS / Lee-Frost / EMA)!
//   - Q1 Low SLSC (<0.24): Anechoic cyst off-axis clutter (crushed by Law 2)
//   - Q2 Mid SLSC (0.25..0.70): Soft-tissue Rayleigh speckle -> smooth parenchyma!
//   - Q3 High SLSC (>0.70) + High Anisotropy: 1D walls/valves/needle -> 1D tangent polish!
//   - Q4 High SLSC (>0.70) + Low Anisotropy: 0.5mm micro-calcifications -> LOCKED (0 blur!)
// Strictly 4 storage buffers! gt_acoustic_buf is NEVER bound!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> temp_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> raw_iq_slsc: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> prev_state: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> curr_state: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let st = i32(max(1u, u.width / 320u));

    // Mode 0: Conventional Raw Delay-and-Sum (DAS) B-Mode
    if (u.mode == 0u) {
        let rq = raw_iq_slsc[idx];
        let raw_db = bmode_db(length(rq.xy));
        curr_state[idx] = vec4<f32>(raw_db, 1.0, rq.z, 0.0);
        return;
    }

    // Mode 1: Classic Post-Log Lee / Frost Adaptive Variance Despeckling (5x5)
    if (u.mode == 1u) {
        let rq0 = raw_iq_slsc[idx];
        let z0 = bmode_db(length(rq0.xy));
        var s1: f32 = 0.0;
        var s2: f32 = 0.0;
        var n_c: f32 = 0.0;
        for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
            let yy = u32(clamp(i32(gid.y) + dy * st, 0, i32(u.height) - 1));
            for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
                let xx = u32(clamp(i32(gid.x) + dx * st, 0, i32(u.width) - 1));
                let v = bmode_db(length(raw_iq_slsc[yy * u.width + xx].xy));
                s1 = s1 + v;
                s2 = s2 + v * v;
                n_c = n_c + 1.0;
            }
        }
        let mu = s1 / n_c;
        let var_v = max(0.0, s2 / n_c - mu * mu);
        let k = clamp((var_v - 28.0) / (var_v + 1e-4), 0.0, 1.0);
        curr_state[idx] = vec4<f32>(clamp(mu + k * (z0 - mu), -DR_DB, 0.0), 1.0, rq0.z, 0.0);
        return;
    }

    // Mode 2: Classic Post-Log Temporal EMA B-Mode (0.55 history / 0.45 new)
    if (u.mode == 2u) {
        let rq0 = raw_iq_slsc[idx];
        let raw_db = bmode_db(length(rq0.xy));
        let out_db = select(0.55 * prev_state[idx].x + 0.45 * raw_db, raw_db, u.frame_idx == 0u);
        curr_state[idx] = vec4<f32>(out_db, 1.0, rq0.z, 0.0);
        return;
    }

    // Modes 3 & 4: EchoZero Law 3 -> 4-Quadrant (SLSC x Structure-Tensor) Guided Diffusion!
    let tf = temp_buf[idx];
    let uc = tf.x;
    let slsc = tf.z;

    // 1. Compute local 2x2 Structure Tensor J = G * (grad u grad u^T) over 3x3 window
    var jxx: f32 = 0.0;
    var jzz: f32 = 0.0;
    var jxz: f32 = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let y0 = clamp(i32(gid.y) + dy * st, 0, i32(u.height) - 1);
        let ym = u32(clamp(y0 - st, 0, i32(u.height) - 1));
        let yp = u32(clamp(y0 + st, 0, i32(u.height) - 1));
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let x0 = clamp(i32(gid.x) + dx * st, 0, i32(u.width) - 1);
            let xm = u32(clamp(x0 - st, 0, i32(u.width) - 1));
            let xp = u32(clamp(x0 + st, 0, i32(u.width) - 1));
            let gx = 0.5 * (temp_buf[u32(y0) * u.width + xp].x - temp_buf[u32(y0) * u.width + xm].x);
            let gz = 0.5 * (temp_buf[yp * u.width + u32(x0)].x - temp_buf[ym * u.width + u32(x0)].x);
            let gw = select(select(1.0, 2.0, dx == 0 || dy == 0), 4.0, dx == 0 && dy == 0) / 16.0;
            jxx = jxx + gw * gx * gx;
            jzz = jzz + gw * gz * gz;
            jxz = jxz + gw * gx * gz;
        }
    }

    let tr = jxx + jzz;
    let disc = sqrt(max(0.0, (jxx - jzz) * (jxx - jzz) + 4.0 * jxz * jxz));
    let lam1 = 0.5 * (tr + disc);
    let lam2 = 0.5 * (tr - disc);
    let coh = pow((lam1 - lam2) / (lam1 + lam2 + 1.2), 2.0);
    let theta = 0.5 * atan2(2.0 * jxz, jxx - jzz + 1e-8);
    let tx = -sin(theta);
    let tz = cos(theta);
    let nx = cos(theta);
    let nz = sin(theta);

    // 4-Quadrant Phase Plane Protection Locks!
    let spec_mask = clamp((slsc - 0.68) / 0.14, 0.0, 1.0) * clamp((uc + 13.0) / 5.0, 0.0, 1.0);
    // Q4: 0.5 mm isotropic micro-calcifications (High SLSC + Low Anisotropy) -> ZERO blur!
    let point_lock = spec_mask * clamp((0.60 - coh) / 0.30, 0.0, 1.0);
    // Q3: 1D Specular contours (valve, needle, deep vessel wall) -> tight tangent polish!
    let wall_lock = spec_mask * (1.0 - point_lock);

    let sig_t = 1.9 + 1.5 * coh;
    let sig_n = 1.9 - 1.45 * coh;
    let inv_t2 = 0.5 / (sig_t * sig_t);
    let inv_n2 = 0.5 / (sig_n * sig_n);
    let sig_r = select(9.0, 3.2, wall_lock > 0.3);
    let inv_r2 = 0.5 / (sig_r * sig_r);
    let hard_r = select(14.5, 5.5, wall_lock > 0.3);

    var acc: f32 = 0.0;
    var wsum: f32 = 0.0;
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let yy = u32(clamp(i32(gid.y) + dy * st, 0, i32(u.height) - 1));
        let fy = f32(dy);
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let xx = u32(clamp(i32(gid.x) + dx * st, 0, i32(u.width) - 1));
            let fx = f32(dx);
            let un = temp_buf[yy * u.width + xx].x;
            let du = un - uc;
            if (abs(du) > hard_r) {
                continue;
            }
            let dt = fx * tx + fy * tz;
            let dn = fx * nx + fy * nz;
            let w = exp(-(dt * dt * inv_t2 + dn * dn * inv_n2 + du * du * inv_r2));
            acc = acc + w * un;
            wsum = wsum + w;
        }
    }

    let u_filt = acc / max(1e-6, wsum);
    let keep_raw = clamp(point_lock + 0.55 * wall_lock, 0.0, 1.0);
    let out_db = clamp(keep_raw * uc + (1.0 - keep_raw) * u_filt, -DR_DB, 0.0);

    curr_state[idx] = vec4<f32>(out_db, tf.y, slsc, tf.w);
}

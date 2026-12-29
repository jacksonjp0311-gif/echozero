// ============================================================================
// Pass 3 (Kinematic Stationarity & Coherent Signed Innovation Field):
//   Detects rapidly beating cardiac valves & moving vessel walls strictly from
//   coherent acoustic shifts while locking calm pixels to exact 2-frame Nyquist
//   refresh (out_hl = 3.0 on skip -> never skips 2 consecutive frames!).
// Strictly 4 storage buffers! gt_acoustic_buf is NEVER bound!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> unfolded_buf: array<vec4<f32>>;  // (cur_db, slsc_sm, rev_flag, is_prim)
@group(0) @binding(2) var<storage, read> prev_state: array<vec4<f32>>;    // (final_db, hl, slsc, flags)
@group(0) @binding(3) var<storage, read> raw_iq_slsc: array<vec4<f32>>;   // (das_re, das_im, slsc, dose)
@group(0) @binding(4) var<storage, read_write> temp_buf: array<vec4<f32>>;// (fused_db, out_hl, slsc_out, flags)

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let uf = unfolded_buf[idx];
    let rq = raw_iq_slsc[idx];
    let skipped = rq.w < 0.5;

    if (u.frame_idx == 0u) {
        let pflg = select(0u, 2u, uf.z > 0.5) | select(0u, 4u, uf.w > 0.5);
        temp_buf[idx] = vec4<f32>(uf.x, 1.0, uf.y, f32(pflg));
        return;
    }

    let ps = prev_state[idx];
    let cur_db = select(uf.x, ps.x, skipped);
    let cur_slsc = select(uf.y, ps.z, skipped);
    let rev_flag = select(uf.z, select(0.0, 1.0, (u32(round(ps.w)) & 2u) != 0u), skipped);
    let prim_flag = select(uf.w, select(0.0, 1.0, (u32(round(ps.w)) & 4u) != 0u), skipped);

    // 3x3 Gaussian-smoothed temporal difference so single-pixel speckle twinkle NEVER triggers fake wakes!
    let st = i32(max(1u, u.width / 320u));
    var c_sm: f32 = 0.0;
    var p_sm: f32 = 0.0;
    var w_sm: f32 = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let yy = u32(clamp(i32(gid.y) + dy * st, 0, i32(u.height) - 1));
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let xx = u32(clamp(i32(gid.x) + dx * st, 0, i32(u.width) - 1));
            let ni = yy * u.width + xx;
            let gw = select(select(1.0, 2.0, dx == 0 || dy == 0), 4.0, dx == 0 && dy == 0);
            let n_sk = raw_iq_slsc[ni].w < 0.5;
            let n_ps = prev_state[ni].x;
            let n_cu = select(unfolded_buf[ni].x, n_ps, n_sk);
            c_sm = c_sm + gw * n_cu;
            p_sm = p_sm + gw * n_ps;
            w_sm = w_sm + gw;
        }
    }
    let diff_sm = abs(c_sm - p_sm) / max(1e-5, w_sm);
    let coh_any = max(cur_slsc, ps.z);
    let is_innov = (!skipped) && (diff_sm > 9.0) && (coh_any > 0.45);

    // Instant snap on coherent beating valve & specular targets; smooth EMA on stationary parenchyma!
    var alpha_t: f32 = 0.35;
    if (skipped) {
        alpha_t = 0.0;
    } else if (is_innov || cur_slsc > 0.72) {
        alpha_t = 0.96;
    }
    let fused_db = (1.0 - alpha_t) * ps.x + alpha_t * cur_db;

    // Kinematic Stationarity counter with exact 2-frame Nyquist refresh (out_hl = 3.0 on skip!)
    var out_hl: f32 = min(ps.y + 1.0, 12.0);
    if (is_innov) {
        out_hl = 0.0;
    } else if (skipped) {
        out_hl = 3.0;
    }

    let flags: u32 = select(0u, 1u, is_innov) | select(0u, 2u, rev_flag > 0.5) | select(0u, 4u, prim_flag > 0.5);
    temp_buf[idx] = vec4<f32>(fused_db, out_hl, cur_slsc, f32(flags));
}

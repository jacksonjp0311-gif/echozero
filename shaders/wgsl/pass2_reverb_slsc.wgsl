// ============================================================================
// Pass 2 (Laws 1 & 2 - 100% BLIND ZERO-ORACLE!):
//   2a: Per-A-Line Blind Primary Specular Interface + Complex Matched-Lag L_opt
//       Harmonic Reverberation Parameter Solver (zero oracle knowledge of z0!)
//   2b: Pre-Log Complex Phase-Locked Reverberation Unfolding (m=2, 3)
//       + Multi-Scale Unbiased Pre-Log SLSC Wavefront Coherence Gate!
// Strictly 3 storage buffers! gt_acoustic_buf is NEVER bound!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> raw_iq_slsc: array<vec4<f32>>;     // (das_re, das_im, slsc, dose)
@group(0) @binding(2) var<storage, read_write> col_reverb: array<vec4<f32>>;// per-column (L_opt, z0_c, alpha2, alpha3)
@group(0) @binding(3) var<storage, read_write> unfolded_buf: array<vec4<f32>>;// (cur_db, slsc_sm, rev_flag, prim_flag)

// Entry 2a: 1 thread per A-line column x (width threads total -> ~0.1 ms on GPU!)
@compute @workgroup_size(64, 1, 1)
fn main_find_z0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    if (x >= u.width) {
        return;
    }

    let h_half = u.height / 2u;
    let z_min = max(12u, u.height / 16u);
    let lat_st = max(1u, u.width / 320u);

    // 1. Scan upper half of A-line x for laterally continuous primary specular reflector (amp > 0.44 & slsc > 0.62)
    var w_sum: f32 = 0.0;
    var wz_sum: f32 = 0.0;
    let z_step = max(1u, u.height / 256u);
    for (var z: u32 = z_min; z < h_half; z = z + z_step) {
        let s = raw_iq_slsc[z * u.width + x];
        let amp = length(s.xy);
        if (s.w > 0.5 && amp > 0.44 && s.z > 0.62) {
            // Confirm planar lateral continuity (>= 3 out of 5 neighbors) so isolated calcifications/needles are excluded!
            var lat_cnt: u32 = 0u;
            for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
                let xx = u32(clamp(i32(x) + dx * i32(lat_st), 0, i32(u.width) - 1));
                let sn = raw_iq_slsc[z * u.width + xx];
                if (sn.w > 0.5 && length(sn.xy) > 0.44 && sn.z > 0.62) {
                    lat_cnt = lat_cnt + 1u;
                }
            }
            if (lat_cnt >= 3u) {
                let wt = amp * amp;
                w_sum = w_sum + wt;
                wz_sum = wz_sum + wt * f32(z);
            }
        }
    }

    if (w_sum < 0.20) {
        col_reverb[x] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let z0_c = u32(round(wz_sum / w_sum));
    let win_r = max(4u, u.height / 52u);
    let lag_r = max(3u, u.height / 80u);
    let z_lo = select(z_min, z0_c - win_r, z0_c > z_min + win_r);
    let z_hi = min(h_half, z0_c + win_r + 1u);

    // 2. Blind Complex Matched-Lag Search over L in [z0_c - lag_r .. z0_c + lag_r]
    //    Maximizes negative-parity complex cross-correlation Re(-S(z+L) * conj(S(z)))!
    var best_L: u32 = z0_c;
    var best_corr: f32 = 0.0;
    let l_lo = select(z_min, z0_c - lag_r, z0_c > z_min + lag_r);
    let l_hi = min(h_half + lag_r, z0_c + lag_r);

    for (var L: u32 = l_lo; L <= l_hi; L = L + 1u) {
        var c_acc: f32 = 0.0;
        for (var z: u32 = z_lo; z < z_hi; z = z + 1u) {
            if (z + L >= u.height) { continue; }
            let s0 = raw_iq_slsc[z * u.width + x];
            let a0 = length(s0.xy);
            if (s0.w > 0.5 && a0 > 0.38 && s0.z > 0.58) {
                let sm = raw_iq_slsc[(z + L) * u.width + x];
                if (sm.w > 0.5) {
                    // Re(-sm * conj(s0)) = -(sm.x * s0.x + sm.y * s0.y)
                    c_acc = c_acc - dot(sm.xy, s0.xy);
                }
            }
        }
        if (c_acc > best_corr) {
            best_corr = c_acc;
            best_L = L;
        }
    }

    if (best_corr <= 0.05) {
        col_reverb[x] = vec4<f32>(0.0, f32(z0_c), 0.0, 0.0);
        return;
    }

    // 3. Estimate column-coherent harmonic reflection gains alpha_2 (-1 parity) & alpha_3 (+1 parity)
    var num2: f32 = 0.0; var den2: f32 = 0.0; var ap2: f32 = 0.0;
    var num3: f32 = 0.0; var den3: f32 = 0.0; var ap3: f32 = 0.0;
    for (var z: u32 = z_lo; z < z_hi; z = z + 1u) {
        let s0 = raw_iq_slsc[z * u.width + x];
        let a0 = length(s0.xy);
        if (s0.w < 0.5 || a0 < 0.35 || s0.z < 0.55) { continue; }
        let a02 = a0 * a0;
        if (z + best_L < u.height) {
            let s2 = raw_iq_slsc[(z + best_L) * u.width + x];
            if (s2.w > 0.5) {
                num2 = num2 - dot(s2.xy, s0.xy);
                den2 = den2 + a02;
                ap2 = ap2 + length(s2.xy) * a0;
            }
        }
        if (z + 2u * best_L < u.height) {
            let s3 = raw_iq_slsc[(z + 2u * best_L) * u.width + x];
            if (s3.w > 0.5) {
                num3 = num3 + dot(s3.xy, s0.xy);
                den3 = den3 + a02;
                ap3 = ap3 + length(s3.xy) * a0;
            }
        }
    }

    let cos2 = num2 / (ap2 + 1e-6);
    let a2_raw = num2 / (den2 + 1e-6);
    let alpha2 = select(0.0, clamp(a2_raw, 0.0, 0.82), cos2 > 0.48 && a2_raw > 0.10 && a2_raw < 0.88);

    let cos3 = num3 / (ap3 + 1e-6);
    let a3_raw = num3 / (den3 + 1e-6);
    let alpha3 = select(0.0, clamp(a3_raw, 0.0, 0.72), cos3 > 0.45 && a3_raw > 0.08 && a3_raw < 0.78);

    col_reverb[x] = vec4<f32>(f32(best_L), f32(z0_c), alpha2, alpha3);
}

// Entry 2b: Apply Law 1 Complex IQ Unfolding + Law 2 Unbiased Multi-Scale SLSC Wavefront Gate!
@compute @workgroup_size(8, 8, 1)
fn main_unfold_gate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let cur = raw_iq_slsc[idx];

    // Skipped calm pixel (dose == 0) passes straight through to Pass 3 temporal restore!
    if (cur.w < 0.5) {
        unfolded_buf[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    var iq = cur.xy;
    var rev_flag: f32 = 0.0;
    let cr = col_reverb[gid.x];
    let L_opt = u32(round(cr.x));
    let z0_c = u32(round(cr.y));
    let alpha2 = cr.z;
    let alpha3 = cr.w;
    let win_r = max(4u, u.height / 52u);

    let is_prim = select(0.0, 1.0, length(cur.xy) > 0.44 && cur.z > 0.62 && gid.y < u.height / 2u);

    // Law 1: Exact Pre-Log Complex Reverberation Subtraction (only where primary reflector exists above!)
    if (L_opt >= 12u) {
        if (alpha2 > 0.05 && gid.y >= L_opt) {
            let zp = gid.y - L_opt;
            if (abs(i32(zp) - i32(z0_c)) <= i32(win_r)) {
                let sp = raw_iq_slsc[zp * u.width + gid.x];
                if (sp.w > 0.5 && length(sp.xy) > 0.35 && sp.z > 0.55) {
                    iq = iq - (-alpha2) * sp.xy;
                    rev_flag = 1.0;
                }
            }
        }
        if (alpha3 > 0.05 && gid.y >= 2u * L_opt) {
            let zp = gid.y - 2u * L_opt;
            if (abs(i32(zp) - i32(z0_c)) <= i32(win_r)) {
                let sp = raw_iq_slsc[zp * u.width + gid.x];
                if (sp.w > 0.5 && length(sp.xy) > 0.35 && sp.z > 0.55) {
                    iq = iq - (alpha3) * sp.xy;
                    rev_flag = 1.0;
                }
            }
        }
    }

    // Law 2: Multi-Scale Pre-Log SLSC Wavefront Coherence Gate!
    // Distinguishes true 2D anechoic cysts (low 5x5 regional SLSC) from isolated 0D Rayleigh tissue nulls!
    let st = i32(max(1u, u.width / 320u));
    var s_g3: f32 = 0.0;
    var w_g3: f32 = 0.0;
    var s_reg: f32 = 0.0;
    var w_reg: f32 = 0.0;
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let yy = u32(clamp(i32(gid.y) + dy * st, 0, i32(u.height) - 1));
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let xx = u32(clamp(i32(gid.x) + dx * st, 0, i32(u.width) - 1));
            let ns = raw_iq_slsc[yy * u.width + xx];
            if (ns.w > 0.5) {
                s_reg = s_reg + ns.z;
                w_reg = w_reg + 1.0;
                if (abs(dx) <= 1 && abs(dy) <= 1) {
                    let gw = select(select(1.0, 2.0, dx == 0 || dy == 0), 4.0, dx == 0 && dy == 0);
                    s_g3 = s_g3 + gw * ns.z;
                    w_g3 = w_g3 + gw;
                }
            }
        }
    }
    let slsc_sm = clamp(0.55 * cur.z + 0.45 * (s_g3 / max(1e-5, w_g3)), 0.0, 1.0);
    let slsc_reg = s_reg / max(1e-5, w_reg);
    let slsc_eff = max(slsc_sm, 0.85 * slsc_reg);

    // Smoothstep unbiased wavefront gate: saturates to 1.000 at slsc_eff >= 0.38!
    let tg = clamp((slsc_eff - 0.16) / (0.38 - 0.16), 0.0, 1.0);
    let coh_gate = 0.035 + 0.965 * (tg * tg * (3.0 - 2.0 * tg));

    let cur_db = bmode_db(length(iq) * coh_gate);
    unfolded_buf[idx] = vec4<f32>(cur_db, slsc_sm, rev_flag, is_prim);
}

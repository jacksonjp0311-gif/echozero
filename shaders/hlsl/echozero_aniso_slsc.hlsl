// ============================================================================
// EchoZero v1.0.0 Drop-In HLSL Compute Shader (DX12 / SM 6.0 / Medical & NDT SDKs)
// Implements Law 3: 4-Quadrant (SLSC x Structure-Tensor Anisotropy) Coherence-Guided
// Diffusion in Log-Impedance Space with 0.5 mm Micro-Calcification Point-Peak Lock!
// Zero neural weights (0.0 MB AI VRAM).
// ============================================================================

cbuffer EchoParams : register(b0) {
    uint width;
    uint height;
    float dr_db;
    float pad0;
};

StructuredBuffer<float4> in_buf : register(t0);    // (log_db, hl, slsc_coherence, flags)
RWStructuredBuffer<float4> out_buf : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= width || gid.y >= height) return;

    uint idx = gid.y * width + gid.x;
    int st = int(max(1u, width / 320u));
    float4 tf = in_buf[idx];
    float uc = tf.x;
    float slsc = tf.z;

    float jxx = 0.0, jzz = 0.0, jxz = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        int y0 = clamp(int(gid.y) + dy * st, 0, int(height) - 1);
        uint ym = uint(clamp(y0 - st, 0, int(height) - 1));
        uint yp = uint(clamp(y0 + st, 0, int(height) - 1));
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int x0 = clamp(int(gid.x) + dx * st, 0, int(width) - 1);
            uint xm = uint(clamp(x0 - st, 0, int(width) - 1));
            uint xp = uint(clamp(x0 + st, 0, int(width) - 1));
            float gx = 0.5 * (in_buf[uint(y0) * width + xp].x - in_buf[uint(y0) * width + xm].x);
            float gz = 0.5 * (in_buf[yp * width + uint(x0)].x - in_buf[ym * width + uint(x0)].x);
            float gw = ((dx == 0 && dy == 0) ? 4.0 : ((dx == 0 || dy == 0) ? 2.0 : 1.0)) / 16.0;
            jxx += gw * gx * gx;
            jzz += gw * gz * gz;
            jxz += gw * gx * gz;
        }
    }

    float tr = jxx + jzz;
    float disc = sqrt(max(0.0, (jxx - jzz) * (jxx - jzz) + 4.0 * jxz * jxz));
    float lam1 = 0.5 * (tr + disc);
    float lam2 = 0.5 * (tr - disc);
    float coh = pow((lam1 - lam2) / (lam1 + lam2 + 1.2), 2.0);
    float theta = 0.5 * atan2(2.0 * jxz, jxx - jzz + 1e-8);
    float tx = -sin(theta), tz = cos(theta);
    float nx = cos(theta), nz = sin(theta);

    float spec_mask = saturate((slsc - 0.68) / 0.14) * saturate((uc + 13.0) / 5.0);
    float point_lock = spec_mask * saturate((0.60 - coh) / 0.30);
    float wall_lock = spec_mask * (1.0 - point_lock);

    float sig_t = 1.9 + 1.5 * coh;
    float sig_n = 1.9 - 1.45 * coh;
    float inv_t2 = 0.5 / (sig_t * sig_t);
    float inv_n2 = 0.5 / (sig_n * sig_n);
    float sig_r = (wall_lock > 0.3) ? 3.2 : 9.0;
    float inv_r2 = 0.5 / (sig_r * sig_r);
    float hard_r = (wall_lock > 0.3) ? 5.5 : 14.5;

    float acc = 0.0, wsum = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        uint yy = uint(clamp(int(gid.y) + dy * st, 0, int(height) - 1));
        for (int dx = -2; dx <= 2; ++dx) {
            uint xx = uint(clamp(int(gid.x) + dx * st, 0, int(width) - 1));
            float un = in_buf[yy * width + xx].x;
            float du = un - uc;
            if (abs(du) > hard_r) continue;
            float dt = float(dx) * tx + float(dy) * tz;
            float dn = float(dx) * nx + float(dy) * nz;
            float w = exp(-(dt * dt * inv_t2 + dn * dn * inv_n2 + du * du * inv_r2));
            acc += w * un;
            wsum += w;
        }
    }

    float u_filt = acc / max(1e-6, wsum);
    float keep_raw = saturate(point_lock + 0.55 * wall_lock);
    float out_db = clamp(keep_raw * uc + (1.0 - keep_raw) * u_filt, -dr_db, 0.0);
    out_buf[idx] = float4(out_db, tf.y, slsc, tf.w);
}

const MOE_DT: u32 = 12u;
@compute @workgroup_size(256)
fn swiglu_mul(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        let a = f_a[p.off0 + i];
        f_c[p.off0 + i] = silu_f(a) * f_b[p.off0 + i];
    }
}

@compute @workgroup_size(256)
fn sum_w(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n1) {
        return;
    }
    var s = 0.0;
    for (var k = 0u; k < p.n0; k++) {
        s = fma(f_a[k * p.n1 + i], f_b[k], s);
    }
    f_c[p.off0 + i] = s;
}

fn mw_word(shard: u32, w_idx: u32) -> u32 {
    if (shard == 0u) { return u32_a[w_idx]; }
    if (shard == 1u) { return bitcast<u32>(f_d[w_idx]); }
    if (shard == 2u) { return bitcast<u32>(f_e[w_idx]); }
    return bitcast<u32>(f_f[w_idx]);
}

fn mw_u16(shard: u32, byte_off: u32) -> u32 {
    return mw_u8(shard, byte_off) | (mw_u8(shard, byte_off + 1u) << 8u);
}

fn mw_u8(shard: u32, byte_off: u32) -> u32 {
    let w = mw_word(shard, byte_off >> 2u);
    return (w >> ((byte_off & 3u) * 8u)) & 255u;
}

fn mf16(bits: u32) -> f32 {
    let exp = (bits >> 10u) & 31u;
    let mant = bits & 1023u;
    let sign = (bits >> 15u) & 1u;
    var val = f32(mant) * 5.9604644775390625e-8;
    if (exp != 0u) {
        val = bitcast<f32>(((exp + 112u) << 23u) | (mant << 13u));
    }
    return select(val, -val, sign == 1u);
}

fn m_sm_k4(j: u32, sb: u32, shard: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(mw_u8(shard, sb + j) & 63u, mw_u8(shard, sb + j + 4u) & 63u);
    }
    let d = (mw_u8(shard, sb + j + 4u) & 15u) | ((mw_u8(shard, sb + j - 4u) >> 6u) << 4u);
    let m = (mw_u8(shard, sb + j + 4u) >> 4u) | ((mw_u8(shard, sb + j) >> 6u) << 4u);
    return vec2<u32>(d, m);
}

var<workgroup> m_part: array<f32, 256>;

@compute @workgroup_size(256)
fn moe_gemv(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let lanes = 16u;
    let lane = lid % lanes;
    let rpw = 256u / lanes;
    let row_in_wg = lid / lanes;
    let total_rows = p.n1 * p.n0;
    let row = wid.x * rpw + row_in_wg;
    var acc = 0.0;
    var k_hit = 0u;
    var shard = 0u;
    var row_b = 0u;
    if (row < total_rows) {
        k_hit = row / p.n0;
        let r_local = row % p.n0;
        let packed = bitcast<u32>(f_c[p.i2 + k_hit]);
        shard = packed >> 28u;
        let slot_byte_off = (packed & 0x0FFFFFFFu) << 4u;
        row_b = slot_byte_off + p.off2 + r_local * p.n2;
        let n_sub_blocks = p.i0 >> 5u;
        for (var sub = lane; sub < n_sub_blocks; sub += lanes) {
            acc += m_sub32_hit(row_b, sub, shard, k_hit);
        }
    }
    m_part[lid] = acc;
    workgroupBarrier();
    var s = lanes / 2u;
    loop {
        if (s == 0u) { break; }
        if (lane < s) {
            m_part[lid] = m_part[lid] + m_part[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (lane == 0u && row < total_rows) {
        f_b[p.off1 + row] = m_part[row_in_wg * lanes];
    }
}

fn m_sub32_hit(row_b: u32, sub: u32, shard: u32, k_hit: u32) -> f32 {
    let blk = sub >> 3u;
    let sb = sub & 7u;
    let g = sb >> 1u;
    let high_run = (sb & 1u) != 0u;
    var bb = row_b + blk * 144u;
    var ql_b = bb + 16u + g * 32u;
    if (MOE_DT == 13u) {
        bb = row_b + blk * 176u;
        ql_b = bb + 48u + g * 32u;
    }
    let d = mf16(mw_u16(shard, bb));
    let dmin = mf16(mw_u16(shard, bb + 2u));
    let sm = m_sm_k4(sb, bb + 4u, shard);
    let bit_mask = 1u << (2u * g + select(0u, 1u, high_run));
    var qx = 0.0;
    var sx = 0.0;
    let x_base = p.off0 + k_hit * p.n3;
    let x_rel = sub * 32u;
    for (var w = 0u; w < 8u; w++) {
        let ql_w = mw_word(shard, (ql_b >> 2u) + w);
        var qh_w = 0u;
        if (MOE_DT == 13u) {
            qh_w = mw_word(shard, ((bb + 16u) >> 2u) + w);
        }
        for (var b = 0u; b < 4u; b++) {
            let l = w * 4u + b;
            let qlb = (ql_w >> (b * 8u)) & 255u;
            var low4 = select(qlb >> 4u, qlb & 15u, !high_run);
            if (MOE_DT == 13u) {
                let qhb = (qh_w >> (b * 8u)) & 255u;
                low4 += select(0u, 16u, (qhb & bit_mask) != 0u);
            }
            let xv = f_a[x_base + x_rel + l];
            qx = fma(f32(low4), xv, qx);
            sx += xv;
        }
    }
    return (d * f32(sm.x)) * qx - (dmin * f32(sm.y)) * sx;
}

@compute @workgroup_size(256)
fn sum3_combine(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n0 * p.n1) {
        return;
    }
    let c = i / p.n0;
    let d = i % p.n0;
    let m = f_b[p.off1 + d] + f_c[p.off2 + d] + f_d[p.off3 + d];
    let w = 2.0 * sigmoid_f(f_e[p.i2 + c]);
    f_a[p.off0 + i] = f_a[p.off0 + i] + m * w;
}

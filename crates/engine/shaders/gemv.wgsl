const DTYPE: u32 = 0u;
const LANES: u32 = 32u;

fn ld_u8(byte_off: u32) -> u32 {
    let w = u32_a[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 255u;
}

fn ld_u16(byte_off: u32) -> u32 {
    return ld_u8(byte_off) | (ld_u8(byte_off + 1u) << 8u);
}

fn f16_f(bits: u32) -> f32 {
    let sign = (bits >> 15u) & 1u;
    let exp = (bits >> 10u) & 31u;
    let mant = bits & 1023u;
    var val = 0.0;
    if (exp == 0u) {
        val = f32(mant) * 5.9604644775390625e-8;
    } else {
        val = bitcast<f32>(((exp + 112u) << 23u) | (mant << 13u));
    }
    if (sign == 1u) {
        return -val;
    }
    return val;
}

fn sm_k4(j: u32, sb: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(ld_u8(sb + j) & 63u, ld_u8(sb + j + 4u) & 63u);
    }
    let d = (ld_u8(sb + j + 4u) & 15u) | ((ld_u8(sb + j - 4u) >> 6u) << 4u);
    let m = (ld_u8(sb + j + 4u) >> 4u) | ((ld_u8(sb + j) >> 6u) << 4u);
    return vec2<u32>(d, m);
}

fn iq4_lut(code: u32) -> f32 {
    var t = array<f32, 16>(
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
        1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
    );
    return t[code];
}

fn deq_elem(row_b: u32, idx: u32) -> f32 {
    if (DTYPE == 0u) {
        return bitcast<f32>(u32_a[(row_b + idx * 4u) >> 2u]);
    }
    if (DTYPE == 1u) {
        return f16_f(ld_u16(row_b + idx * 2u));
    }
    if (DTYPE == 30u) {
        return bitcast<f32>(ld_u16(row_b + idx * 2u) << 16u);
    }
    if (DTYPE == 8u) {
        let b = idx >> 5u;
        let bb = row_b + b * 34u;
        let d = f16_f(ld_u16(bb));
        let q = ld_u8(bb + 2u + (idx & 31u));
        let sq = f32(q) - select(0.0, 256.0, q >= 128u);
        return d * sq;
    }
    if (DTYPE == 20u) {
        let b = idx >> 5u;
        let rem = idx & 31u;
        let bb = row_b + b * 18u;
        let d = f16_f(ld_u16(bb));
        let low = rem < 16u;
        let byte_off = select(rem - 16u, rem, low);
        let raw = ld_u8(bb + 2u + byte_off);
        let code = select(raw >> 4u, raw & 15u, low);
        return d * iq4_lut(code);
    }
    if (DTYPE == 12u) {
        let b = idx >> 8u;
        let r = idx & 255u;
        let bb = row_b + b * 144u;
        let d = f16_f(ld_u16(bb));
        let dmin = f16_f(ld_u16(bb + 2u));
        let sm = sm_k4(r >> 5u, bb + 4u);
        let qb = ((r >> 6u) * 32u) + (r & 31u);
        let raw = ld_u8(bb + 16u + qb);
        let q = select(raw >> 4u, raw & 15u, (r & 32u) == 0u);
        return (d * f32(sm.x)) * f32(q) - (dmin * f32(sm.y));
    }
    if (DTYPE == 13u) {
        let b = idx >> 8u;
        let r = idx & 255u;
        let bb = row_b + b * 176u;
        let d = f16_f(ld_u16(bb));
        let dmin = f16_f(ld_u16(bb + 2u));
        let sm = sm_k4(r >> 5u, bb + 4u);
        let qb = ((r >> 6u) * 32u) + (r & 31u);
        let raw_l = ld_u8(bb + 48u + qb);
        let low_q = select(raw_l >> 4u, raw_l & 15u, (r & 32u) == 0u);
        let qh = ld_u8(bb + 16u + (r & 31u));
        let bit_pos = 2u * (r >> 6u) + ((r >> 5u) & 1u);
        let hi = select(0u, 16u, (qh & (1u << bit_pos)) != 0u);
        return (d * f32(sm.x)) * f32(low_q + hi) - (dmin * f32(sm.y));
    }
    if (DTYPE == 14u) {
        let b = idx >> 8u;
        let y = idx & 255u;
        let bb = row_b + b * 210u;
        let d = f16_f(ld_u16(bb + 208u));
        let ql_idx = (y >> 7u) * 64u + (y & 63u);
        let qh_idx = (y >> 7u) * 32u + (y & 31u);
        let which = (y >> 5u) & 3u;
        let qlb = ld_u8(bb + ql_idx);
        let low4 = select(qlb >> 4u, qlb & 15u, (y & 64u) == 0u);
        let qhb = ld_u8(bb + 128u + qh_idx);
        let q = low4 | (((qhb >> (which * 2u)) & 3u) << 4u);
        let sc_idx = (y >> 7u) * 8u + ((y & 31u) >> 4u) + which * 2u;
        let scb = ld_u8(bb + 192u + sc_idx);
        let scf = f32(scb) - select(0.0, 256.0, scb >= 128u);
        return d * scf * (f32(q) - 32.0);
    }
    return 0.0;
}

fn ld32(bo: u32) -> u32 {
    let w = bo >> 2u;
    let sh = (bo & 3u) * 8u;
    if (sh == 0u) {
        return u32_a[w];
    }
    return (u32_a[w] >> sh) | (u32_a[w + 1u] << (32u - sh));
}

fn sub_dot_32(row_b: u32, sub: u32, x_base: u32) -> f32 {
    let lane_x = x_base + sub * 32u;
    var qx = 0.0;
    var sx = 0.0;

    if (DTYPE == 8u) {
        let bb = row_b + sub * 34u;
        let d = f16_f(ld_u16(bb));
        for (var w = 0u; w < 8u; w++) {
            let word = ld32(bb + 2u + w * 4u);
            for (var b = 0u; b < 4u; b++) {
                let qb = (word >> (b * 8u)) & 255u;
                let sq = f32(qb) - select(0.0, 256.0, qb >= 128u);
                let xv = f_a[lane_x + w * 4u + b];
                qx = fma(sq, xv, qx);
            }
        }
        return d * qx;
    }
    if (DTYPE == 20u) {
        let bb = row_b + sub * 18u;
        let d = f16_f(ld_u16(bb));
        for (var w = 0u; w < 4u; w++) {
            let word = ld32(bb + 2u + w * 4u);
            for (var b = 0u; b < 4u; b++) {
                let qb = (word >> (b * 8u)) & 255u;
                let q_lo = iq4_lut(qb & 15u);
                let q_hi = iq4_lut(qb >> 4u);
                let base_i = lane_x + w * 4u + b;
                qx += q_lo * f_a[base_i] + q_hi * f_a[base_i + 16u];
            }
        }
        return d * qx;
    }
    if (DTYPE == 12u || DTYPE == 13u) {
        let blk = sub >> 3u;
        let sb = sub & 7u;
        let g = sb >> 1u;
        let high_run = (sb & 1u) != 0u;
        var bb = row_b + blk * 144u;
        var ql_off = bb + 16u + g * 32u;
        var qh_off = bb + 16u;
        if (DTYPE == 13u) {
            bb = row_b + blk * 176u;
            ql_off = bb + 48u + g * 32u;
            qh_off = bb + 16u;
        }
        let d = f16_f(ld_u16(bb));
        let dmin = f16_f(ld_u16(bb + 2u));
        let sm = sm_k4(sb, bb + 4u);
        let bit_mask = 1u << (2u * g + select(0u, 1u, high_run));
        for (var w = 0u; w < 8u; w++) {
            let ql_w = u32_a[((ql_off >> 2u) + w)];
            var qh_w = 0u;
            if (DTYPE == 13u) {
                qh_w = u32_a[((qh_off >> 2u) + w)];
            }
            for (var b = 0u; b < 4u; b++) {
                let l = w * 4u + b;
                let qlb = (ql_w >> (b * 8u)) & 255u;
                var low4 = select(qlb >> 4u, qlb & 15u, !high_run);
                if (DTYPE == 13u) {
                    let qhb = (qh_w >> (b * 8u)) & 255u;
                    low4 += select(0u, 16u, (qhb & bit_mask) != 0u);
                }
                let xv = f_a[lane_x + l];
                qx = fma(f32(low4), xv, qx);
                sx += xv;
            }
        }
        return (d * f32(sm.x)) * qx - (dmin * f32(sm.y)) * sx;
    }
    for (var i = 0u; i < 32u; i++) {
        let e = sub * 32u + i;
        qx += f_a[lane_x + i] * deq_elem(row_b, e);
    }
    return qx;
}

var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let lane = lid % LANES;
    let rows_per_wg = 256u / LANES;
    let row_in_wg = lid / LANES;
    let row = wid.x * rows_per_wg + row_in_wg;
    var acc = 0.0;
    if (row < p.n1) {
        let row_b = p.off0 + row * p.n2;
        let n_sub = p.n0 >> 5u;
        if (DTYPE == 8u || DTYPE == 12u || DTYPE == 13u || DTYPE == 20u) {
            for (var sub = lane; sub < n_sub; sub += LANES) {
                acc += sub_dot_32(row_b, sub, p.off1);
            }
        } else {
            for (var idx = lane; idx < p.n0; idx += LANES) {
                acc = fma(f_a[p.off1 + idx], deq_elem(row_b, idx), acc);
            }
        }
    }
    part[lid] = acc;
    workgroupBarrier();
    var s = LANES / 2u;
    loop {
        if (s == 0u) { break; }
        if (lane < s) {
            part[lid] = part[lid] + part[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (lane == 0u && row < p.n1) {
        f_b[p.off2 + row] = part[row_in_wg * LANES];
    }
}

const DTYPE: u32 = 0u;
const LANES: u32 = 32u;

fn xin(rel: u32) -> f32 {
    let x = f_a[p.off1 + rel];
    if (p.i0 == 1u) {
        return x * sigmoid_f(f_c[p.off3 + rel]);
    }
    if (p.i0 == 2u) {
        return silu_f(x) * f_c[p.off3 + rel];
    }
    return x;
}

fn sub_dot_32(row_b: u32, sub: u32) -> f32 {
    let lane_x = sub * 32u;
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
                let xv = xin(lane_x + w * 4u + b);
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
                qx += q_lo * xin(base_i) + q_hi * xin(base_i + 16u);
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
                let xv = xin(lane_x + l);
                qx = fma(f32(low4), xv, qx);
                sx += xv;
            }
        }
        return (d * f32(sm.x)) * qx - (dmin * f32(sm.y)) * sx;
    }
    for (var i = 0u; i < 32u; i++) {
        let e = sub * 32u + i;
        qx += xin(e) * deq_elem(row_b, e);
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
                acc += sub_dot_32(row_b, sub);
            }
        } else {
            for (var idx = lane; idx < p.n0; idx += LANES) {
                acc = fma(xin(idx), deq_elem(row_b, idx), acc);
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
        var val = part[row_in_wg * LANES];
        if (p.i1 == 1u) {
            val = val * pf0();
            if (row < p.n3) {
                val = silu_f(val);
            }
        }
        f_b[p.off2 + row] = val;
    }
}

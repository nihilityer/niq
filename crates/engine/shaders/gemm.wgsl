fn w_row_bytes(k_len: u32) -> u32 {
    if (DTYPE == 0u) { return k_len * 4u; }
    if (DTYPE == 1u || DTYPE == 30u) { return k_len * 2u; }
    if (DTYPE == 8u) { return (k_len / 32u) * 34u; }
    if (DTYPE == 20u) { return (k_len / 32u) * 18u; }
    if (DTYPE == 12u) { return (k_len / 256u) * 144u; }
    if (DTYPE == 13u) { return (k_len / 256u) * 176u; }
    return (k_len / 256u) * 210u;
}

fn x_elem(t: u32, k: u32) -> f32 {
    let base = p.off1 + t * p.i2 + k;
    let x = f_a[base];
    if (p.i0 == 1u) {
        return x * sigmoid_f(f_c[p.off3 + t * p.i3 + k]);
    }
    if (p.i0 == 2u) {
        return silu_f(x) * f_c[p.off3 + t * p.i3 + k];
    }
    return x;
}

fn byte_of(w: u32, j: u32) -> u32 {
    return (w >> (j * 8u)) & 255u;
}

fn fill_w32(row: u32, row_b: u32, k0: u32, part: u32, ok: bool) {
    let out0 = row * 33u + part * 8u;
    if (!ok) {
        for (var j = 0u; j < 8u; j++) { gw_sh[out0 + j] = 0.0; }
        return;
    }
    if (DTYPE == 8u) {
        let bb = row_b + (k0 >> 5u) * 34u;
        let d = f16_f(ld_u16(bb));
        let w0 = ld32(bb + 2u + part * 8u);
        let w1 = ld32(bb + 6u + part * 8u);
        for (var j = 0u; j < 4u; j++) {
            let q0 = byte_of(w0, j);
            let q1 = byte_of(w1, j);
            gw_sh[out0 + j] = d * (f32(q0) - select(0.0, 256.0, q0 >= 128u));
            gw_sh[out0 + 4u + j] = d * (f32(q1) - select(0.0, 256.0, q1 >= 128u));
        }
        return;
    }
    if (DTYPE == 12u || DTYPE == 13u) {
        let blk = k0 >> 8u;
        let sub8 = (k0 & 255u) >> 5u;
        let g = sub8 >> 1u;
        let high_run = (sub8 & 1u) != 0u;
        var bb = row_b + blk * 144u;
        var ql_b = bb + 16u + g * 32u;
        if (DTYPE == 13u) {
            bb = row_b + blk * 176u;
            ql_b = bb + 48u + g * 32u;
        }
        let d = f16_f(ld_u16(bb));
        let dmin = f16_f(ld_u16(bb + 2u));
        let sm = sm_k4(sub8, bb + 4u);
        let ds = d * f32(sm.x);
        let dm = dmin * f32(sm.y);
        let bit_mask = 1u << sub8;
        let w0 = ld32(ql_b + part * 8u);
        let w1 = ld32(ql_b + 4u + part * 8u);
        let qh0 = ld32(bb + 16u + part * 8u);
        let qh1 = ld32(bb + 20u + part * 8u);
        for (var j = 0u; j < 4u; j++) {
            let b0 = byte_of(w0, j);
            let b1 = byte_of(w1, j);
            var q0 = select(b0 & 15u, b0 >> 4u, high_run);
            var q1 = select(b1 & 15u, b1 >> 4u, high_run);
            if (DTYPE == 13u) {
                let h0 = select(0u, 16u, (byte_of(qh0, j) & bit_mask) != 0u);
                let h1 = select(0u, 16u, (byte_of(qh1, j) & bit_mask) != 0u);
                q0 += h0;
                q1 += h1;
            }
            gw_sh[out0 + j] = ds * f32(q0) - dm;
            gw_sh[out0 + 4u + j] = ds * f32(q1) - dm;
        }
        return;
    }
    for (var j = 0u; j < 8u; j++) {
        gw_sh[out0 + j] = deq_elem(row_b, k0 + part * 8u + j);
    }
}

fn store_out(col: u32, row: u32, val: f32) {
    if (col < p.n2 && row < p.n1) {
        var v = val;
        if (p.i1 == 1u) {
            v = v * pf0();
            if (row < p.n3) {
                v = silu_f(v);
            }
        }
        f_b[p.off2 + col * p.n1 + row] = v;
    }
}

var<workgroup> gw_sh: array<f32, 2112>;
var<workgroup> gx_sh: array<f32, 2112>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let wr = lid >> 2u;
    let wpart = lid & 3u;
    let xk = lid & 31u;
    let xt = lid >> 5u;
    let row_b_stride = w_row_bytes(p.n0);
    let tile_r0 = wid.x * 64u;
    let tile_t0 = wid.y * 64u;

    var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
    var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
    var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
    var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;

    let r0 = (lid >> 4u) * 4u;
    let c0 = (lid & 15u) * 4u;
    let n_k_tiles = p.n0 / 32u;

    for (var kt = 0u; kt < n_k_tiles; kt++) {
        let k0 = kt * 32u;
        let gr = tile_r0 + wr;
        fill_w32(wr, p.off0 + gr * row_b_stride, k0, wpart, gr < p.n1);
        for (var it = 0u; it < 8u; it++) {
            let tt = xt + it * 8u;
            let gt = tile_t0 + tt;
            var xv = 0.0;
            if (gt < p.n2) {
                xv = x_elem(gt, k0 + xk);
            }
            gx_sh[xk * 65u + tt] = xv;
        }
        workgroupBarrier();

        let gw0 = r0 * 33u;
        let gx0 = c0;
        for (var k4 = 0u; k4 < 8u; k4++) {
            let kb = k4 * 4u;
            for (var u = 0u; u < 4u; u++) {
                let k = kb + u;
                let x_base = k * 65u + gx0;
                let w0 = gw_sh[gw0 + k];
                let w1 = gw_sh[gw0 + 33u + k];
                let w2 = gw_sh[gw0 + 66u + k];
                let w3 = gw_sh[gw0 + 99u + k];
                let x0 = gx_sh[x_base];
                let x1 = gx_sh[x_base + 1u];
                let x2 = gx_sh[x_base + 2u];
                let x3 = gx_sh[x_base + 3u];
            a00 = fma(w0, x0, a00); a01 = fma(w0, x1, a01); a02 = fma(w0, x2, a02); a03 = fma(w0, x3, a03);
            a10 = fma(w1, x0, a10); a11 = fma(w1, x1, a11); a12 = fma(w1, x2, a12); a13 = fma(w1, x3, a13);
            a20 = fma(w2, x0, a20); a21 = fma(w2, x1, a21); a22 = fma(w2, x2, a22); a23 = fma(w2, x3, a23);
            a30 = fma(w3, x0, a30); a31 = fma(w3, x1, a31); a32 = fma(w3, x2, a32); a33 = fma(w3, x3, a33);
            }
        }
        workgroupBarrier();
    }

    let br = tile_r0 + r0;
    let bc = tile_t0 + c0;
    store_out(bc, br, a00); store_out(bc + 1u, br, a01); store_out(bc + 2u, br, a02); store_out(bc + 3u, br, a03);
    store_out(bc, br + 1u, a10); store_out(bc + 1u, br + 1u, a11); store_out(bc + 2u, br + 1u, a12); store_out(bc + 3u, br + 1u, a13);
    store_out(bc, br + 2u, a20); store_out(bc + 1u, br + 2u, a21); store_out(bc + 2u, br + 2u, a22); store_out(bc + 3u, br + 2u, a23);
    store_out(bc, br + 3u, a30); store_out(bc + 1u, br + 3u, a31); store_out(bc + 2u, br + 3u, a32); store_out(bc + 3u, br + 3u, a33);
}

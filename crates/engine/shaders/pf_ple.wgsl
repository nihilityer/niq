fn plb_u8(byte_off: u32) -> u32 {
    let w = u32_a[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 255u;
}

fn plb_f16(bo: u32) -> f32 {
    let bits = plb_u8(bo) | (plb_u8(bo + 1u) << 8u);
    let exp = (bits >> 10u) & 31u;
    let mant = bits & 1023u;
    let sign = (bits >> 15u) & 1u;
    var val = f32(mant) * 5.9604644775390625e-8;
    if (exp != 0u) {
        val = bitcast<f32>(((exp + 112u) << 23u) | (mant << 13u));
    }
    return select(val, -val, sign == 1u);
}

fn plb_lut(code: u32) -> f32 {
    var t = array<f32, 16>(
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
        1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
    );
    return t[code];
}

@compute @workgroup_size(256)
fn ple_unpack_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n0 * p.n1) {
        return;
    }
    let t = i / p.n0;
    let e = i % p.n0;
    let r = e / p.i1;
    let ei = e % p.i1;
    let base = t * p.n3 + r * p.i0 + (ei / 32u) * 18u;
    let d = plb_f16(base);
    let rem = ei % 32u;
    let low = rem < 16u;
    let qoff = select(rem - 16u, rem, low);
    let raw = plb_u8(base + 2u + qoff);
    let code = select(raw >> 4u, raw & 15u, low);
    f_a[p.off1 + i] = d * plb_lut(code);
}

var<workgroup> pg_red: array<f32, 256>;
var<workgroup> pg_g: f32;

@compute @workgroup_size(256)
fn ple_gate_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let g = wid.x;
    if (g >= p.n1 * p.n2) {
        return;
    }
    let t = g / p.n1;
    let c = g % p.n1;
    let hd = p.n0;
    let kb = (t * p.n1 + c) * hd;
    var acc = 0.0;
    for (var i = lid; i < hd; i += 256u) {
        acc = fma(f_a[kb + i], f_b[kb + i], acc);
    }
    pg_red[lid] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            pg_red[lid] = pg_red[lid] + pg_red[lid + s];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let s = pg_red[0] * pf0();
        let mag = sqrt(max(abs(s), 1e-6));
        let sg = select(-1.0, 1.0, s >= 0.0) * mag;
        pg_g = sigmoid_f(sg);
    }
    workgroupBarrier();
    for (var i = lid; i < hd; i += 256u) {
        f_d[kb + i] = f_c[t * hd + i] * pg_g;
    }
}

fn ptap(ch: u32, in_stride: u32, t: u32, lag: u32, c: u32) -> f32 {
    if (t >= lag) {
        return f_a[(t - lag) * in_stride + c];
    }
    let r_init = t + (p.n3 - lag);
    return f_c[r_init * ch + c];
}

@compute @workgroup_size(256)
fn ple_conv_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    let ch = p.n0;
    if (i >= ch * p.n1) {
        return;
    }
    let t = u32(i / ch);
    let c = u32(i % ch);
    let dil = p.i0;
    let lag0 = 3u * dil;
    let lag1 = 2u * dil;
    let lag2 = dil;
    let v0 = ptap(ch, ch, t, lag0, c);
    let v1 = ptap(ch, ch, t, lag1, c);
    let v2 = ptap(ch, ch, t, lag2, c);
    let x = f_a[t * ch + c];
    let wb = c * 4u;
    let acc = v0 * f_b[wb] + v1 * f_b[wb + 1u] + v2 * f_b[wb + 2u] + x * f_b[wb + 3u];
    f_d[t * ch + c] = silu_f(acc);
}

@compute @workgroup_size(256)
fn ple_conv_state_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let c = wid.x * 256u + lid;
    let ch = p.n0;
    if (c >= ch) {
        return;
    }
    let t_len = i32(p.n1);
    var nv = array<f32, 9>(
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    );
    for (var k = 0u; k < p.n3; k++) {
        let rel = i32(k) + t_len - i32(p.n3);
        if (rel >= 0) {
            nv[k] = f_a[u32(rel) * ch + c];
        } else {
            nv[k] = f_c[u32(i32(p.n3) + rel) * ch + c];
        }
    }
    for (var k = 0u; k < p.n3; k++) {
        f_c[k * ch + c] = nv[k];
    }
}

@compute @workgroup_size(256)
fn add3_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        f_a[p.off0 + i] = f_a[p.off0 + i] + f_b[p.off1 + i] + f_c[p.off2 + i];
    }
}

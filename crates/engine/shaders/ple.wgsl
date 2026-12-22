fn pld_u8(byte_off: u32) -> u32 {
    let w = u32_a[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 255u;
}

fn plf16(bo: u32) -> f32 {
    let bits = pld_u8(bo) | (pld_u8(bo + 1u) << 8u);
    let exp = (bits >> 10u) & 31u;
    let mant = bits & 1023u;
    let sign = (bits >> 15u) & 1u;
    var val = f32(mant) * 5.9604644775390625e-8;
    if (exp != 0u) {
        val = bitcast<f32>(((exp + 112u) << 23u) | (mant << 13u));
    }
    return select(val, -val, sign == 1u);
}

fn pl_lut(code: u32) -> f32 {
    var t = array<f32, 16>(
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
        1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
    );
    return t[code];
}

@compute @workgroup_size(256)
fn unpack(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n0) {
        return;
    }
    let rd = p.i1;
    let r = i / rd;
    let e = i % rd;
    let blk = e / 32u;
    let rem = e % 32u;
    let base = r * p.i0 + blk * 18u;
    let d = plf16(base);
    let low = rem < 16u;
    let qoff = select(rem - 16u, rem, low);
    let raw = pld_u8(base + 2u + qoff);
    let code = select(raw >> 4u, raw & 15u, low);
    f_a[p.off1 + i] = d * pl_lut(code);
}

var<workgroup> red: array<f32, 256>;
var<workgroup> gval: f32;

@compute @workgroup_size(256)
fn gate(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let c = wid.x;
    if (c >= p.n1) {
        return;
    }
    let hd = p.n0;
    var acc = 0.0;
    for (var i = lid; i < hd; i += 256u) {
        acc = fma(f_a[p.off0 + c * hd + i], f_b[p.off0 + c * hd + i], acc);
    }
    red[lid] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            red[lid] = red[lid] + red[lid + s];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let s = red[0] * pf0();
        let mag = sqrt(max(abs(s), 1e-6));
        let sg = select(-1.0, 1.0, s >= 0.0) * mag;
        gval = sigmoid_f(sg);
    }
    workgroupBarrier();
    for (var i = lid; i < hd; i += 256u) {
        f_d[p.off2 + c * hd + i] = f_c[p.off1 + i] * gval;
    }
}

@compute @workgroup_size(256)
fn conv_step(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let c = wid.x * 256u + lid;
    if (c >= p.n0) {
        return;
    }
    let sb = p.off0;
    let x = f_a[p.off1 + c];
    let w0 = f_b[p.off3 + c * 4u];
    let w1 = f_b[p.off3 + c * 4u + 1u];
    let w2 = f_b[p.off3 + c * 4u + 2u];
    let w3 = f_b[p.off3 + c * 4u + 3u];
    var acc = x * w3;
    for (var k = 0u; k < 3u; k++) {
        let slot = k * p.i0;
        acc += f_c[sb + slot * p.n0 + c] * f_b[p.off3 + c * 4u + k];
    }
    for (var s = 0u; s + 1u < p.n1; s++) {
        f_c[sb + s * p.n0 + c] = f_c[sb + (s + 1u) * p.n0 + c];
    }
    f_c[sb + (p.n1 - 1u) * p.n0 + c] = x;
    let out = acc;
    f_d[p.off2 + c] = silu_f(out);
}

@compute @workgroup_size(256)
fn add_back(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        f_a[p.off0 + i] = f_a[p.off0 + i] + f_b[p.off1 + i] + f_c[p.off2 + i];
    }
}

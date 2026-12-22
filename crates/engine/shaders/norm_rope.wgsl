var<workgroup> red: array<f32, 256>;
var<workgroup> inv_v: f32;

@compute @workgroup_size(256)
fn rmsnorm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let g = wid.x;
    let base = p.off0 + g * p.n0;
    var sum = 0.0;
    for (var i = lid; i < p.n0; i += 256u) {
        let v = f_a[base + i];
        sum = fma(v, v, sum);
    }
    red[lid] = sum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            red[lid] = red[lid] + red[lid + s];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let denom = select(red[0] / f32(p.n0), red[0], p.i2 == 1u);
        inv_v = inverseSqrt(denom + pf0());
    }
    workgroupBarrier();
    for (var i = lid; i < p.n0; i += 256u) {
        var w = 1.0;
        if (p.i1 == 0u) {
            w = f_b[p.off2 + p.i0 * g + i];
        }
        f_c[p.off1 + g * p.n0 + i] = f_a[base + i] * inv_v * w;
    }
}

@compute @workgroup_size(64)
fn rope_inplace(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let half = p.i0 / 2u;
    let pid = wid.x * 64u + lid;
    if (pid >= p.n1 * half) {
        return;
    }
    let h = pid / half;
    let ic = pid % half;
    let base = p.off0 + h * p.n0;
    let theta = pf0() * pow(pf1(), -2.0 * f32(ic) / f32(p.i0));
    let c = cos(theta);
    let s = sin(theta);
    let x0 = f_a[base + ic];
    let x1 = f_a[base + ic + half];
    f_a[base + ic] = x0 * c - x1 * s;
    f_a[base + ic + half] = x0 * s + x1 * c;
}

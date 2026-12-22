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

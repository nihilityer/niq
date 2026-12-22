@compute @workgroup_size(256)
fn copy_v(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        f_b[p.off1 + i] = f_a[p.off0 + i];
    }
}

@compute @workgroup_size(256)
fn scale_inplace(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        f_a[p.off0 + i] = f_a[p.off0 + i] * pf0();
    }
}

@compute @workgroup_size(256)
fn silu_inplace(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        let v = f_a[p.off0 + i];
        f_a[p.off0 + i] = silu_f(v);
    }
}

@compute @workgroup_size(256)
fn add_into(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        f_b[p.off1 + i] = f_b[p.off1 + i] + f_a[p.off0 + i];
    }
}

@compute @workgroup_size(256)
fn sigmoid_mul(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        f_c[p.off1 + i] = f_a[p.off0 + i] * sigmoid_f(f_b[p.off2 + i]);
    }
}

@compute @workgroup_size(256)
fn hc_mix(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let d = wid.x * 256u + lid;
    if (d >= p.n0) {
        return;
    }
    var acc = 0.0;
    for (var c = 0u; c < p.n1; c++) {
        let idx = c * p.n0 + d;
        acc += f_a[p.off0 + idx] * sigmoid_f(f_b[p.off1 + idx]);
    }
    f_c[p.off2 + d] = acc / f32(p.n1);
    if (p.i0 == 1u && d < p.n1) {
        f_e[p.off3 + d] = f_d[p.i1 + d];
    }
}

@compute @workgroup_size(256)
fn hc_combine(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n0 * p.n1) {
        return;
    }
    let c = i / p.n0;
    let d = i % p.n0;
    let w = 2.0 * sigmoid_f(f_c[p.off2 + c]);
    f_a[p.off0 + i] = f_a[p.off0 + i] + f_b[p.off1 + d] * w;
}

@compute @workgroup_size(256)
fn unpack_qg(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n0) {
        return;
    }
    let hd = p.i1;
    let h = i / hd;
    let d = i % hd;
    f_b[p.off1 + i] = f_a[p.off0 + h * 2u * hd + d];
    f_c[p.off2 + i] = f_a[p.off0 + h * 2u * hd + hd + d];
}

@compute @workgroup_size(256)
fn mul_v(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        f_c[p.off1 + i] = f_a[p.off0 + i] * f_b[p.off2 + i];
    }
}

@compute @workgroup_size(256)
fn scale_sigmoid(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0) {
        let g = sigmoid_f(f_c[p.off2]);
        f_d[p.off1 + i] = f_a[p.off0 + i] * g;
    }
}

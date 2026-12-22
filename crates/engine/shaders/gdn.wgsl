@compute @workgroup_size(256)
fn conv_step(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let c = wid.x * 256u + lid;
    if (c >= p.n0) {
        return;
    }
    let sb = p.off0;
    let h0 = f_c[sb + c];
    let h1 = f_c[sb + p.n0 + c];
    let h2 = f_c[sb + 2u * p.n0 + c];
    let x = f_a[p.off1 + c];
    f_c[sb + c] = h1;
    f_c[sb + p.n0 + c] = h2;
    f_c[sb + 2u * p.n0 + c] = x;
    let w0 = f_b[p.off3 + c * 4u];
    let w1 = f_b[p.off3 + c * 4u + 1u];
    let w2 = f_b[p.off3 + c * 4u + 2u];
    let w3 = f_b[p.off3 + c * 4u + 3u];
    f_d[p.off2 + c] = silu_f(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);
}

@compute @workgroup_size(32)
fn bg_step(@builtin(local_invocation_index) lid: u32) {
    if (lid >= 32u) {
        return;
    }
    let beta = sigmoid_f(f_a[p.off0 + lid]);
    let x = f_a[p.off1 + lid] + f_c[p.off2 + lid];
    let sp = max(x, 0.0) + log(1.0 + exp(-abs(x)));
    let g = f_b[p.off3 + lid] * sp;
    f_d[lid] = beta;
    f_d[32u + lid] = exp(g);
}

var<workgroup> k_sh: array<f32, 128>;
var<workgroup> q_sh: array<f32, 128>;

@compute @workgroup_size(128)
fn delta_step(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let h = wid.x;
    if (h >= p.n0) {
        return;
    }
    let ik = h % p.i1;
    k_sh[lid] = f_c[p.off2 + ik * 128u + lid];
    q_sh[lid] = f_b[p.off1 + ik * 128u + lid];
    workgroupBarrier();

    let beta = f_e[h];
    let decay = f_e[32u + h];
    let st_base = p.off0 + h * 16384u;
    var kvm = 0.0;
    for (var i = 0u; i < 128u; i++) {
        let idx = st_base + i * 128u + lid;
        let sd = f_a[idx] * decay;
        f_a[idx] = sd;
        kvm = fma(sd, k_sh[i], kvm);
    }
    let delta = (f_d[p.off3 + h * 128u + lid] - kvm) * beta;
    var acc = 0.0;
    for (var i = 0u; i < 128u; i++) {
        let idx = st_base + i * 128u + lid;
        let sn = f_a[idx] + k_sh[i] * delta;
        f_a[idx] = sn;
        acc = fma(sn, q_sh[i], acc);
    }
    f_f[p.i0 + h * 128u + lid] = acc * pf0();
}

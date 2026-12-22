var<workgroup> cr_red: array<f32, 256>;
var<workgroup> cr_inv: f32;

@compute @workgroup_size(256)
fn rmsnorm_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let g = wid.x;
    if (g >= p.n1 * p.n2) {
        return;
    }
    let t = g / p.n1;
    let gt = g % p.n1;
    let xb = p.off0 + t * p.i2 + gt * p.n0;
    let yb = p.off1 + t * p.i3 + gt * p.n0;
    let wb = p.off2 + gt * p.n3;
    var sum = 0.0;
    for (var i = lid; i < p.n0; i += 256u) {
        let v = f_a[xb + i];
        sum = fma(v, v, sum);
    }
    cr_red[lid] = sum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            cr_red[lid] = cr_red[lid] + cr_red[lid + s];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let denom = select(cr_red[0] / f32(p.n0), cr_red[0], p.i0 == 1u);
        cr_inv = inverseSqrt(denom + pf0());
    }
    workgroupBarrier();
    for (var i = lid; i < p.n0; i += 256u) {
        var w = 1.0;
        if (p.i1 == 1u) {
            w = f_b[wb + i];
        }
        f_c[yb + i] = f_a[xb + i] * cr_inv * w;
    }
}

@compute @workgroup_size(256)
fn hc_mix_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n0 * p.n2) {
        return;
    }
    let t = i / p.n0;
    let d = i % p.n0;
    let stride = p.n0 * p.n1;
    let tb = t * stride;
    var acc = 0.0;
    for (var c = 0u; c < p.n1; c++) {
        let idx = tb + c * p.n0 + d;
        acc += f_a[idx] * sigmoid_f(f_b[idx]);
    }
    f_c[p.off0 + i] = acc / f32(p.n1);
    if (p.i0 == 1u && d < p.n1) {
        f_d[p.off1 + t * p.n1 + d] = f_e[p.off2 + t * p.i1 + p.n3 + d];
    }
}

@compute @workgroup_size(256)
fn hc_combine_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    let tot = p.n0 * p.n1 * p.n2;
    if (i >= tot) {
        return;
    }
    let t = i / (p.n0 * p.n1);
    let c = (i % (p.n0 * p.n1)) / p.n0;
    let d = i % p.n0;
    let w = 2.0 * sigmoid_f(f_c[p.off2 + t * p.n1 + c]);
    f_a[p.off0 + i] = f_a[p.off0 + i] + f_b[p.off1 + t * p.n0 + d] * w;
}

@compute @workgroup_size(256)
fn moe_combine_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n0 * p.n1 * p.n2) {
        return;
    }
    let t = i / (p.n0 * p.n1);
    let c = (i % (p.n0 * p.n1)) / p.n0;
    let d = i % p.n0;
    let m = f_b[p.off1 + t * p.n0 + d] + f_c[p.off2 + t * p.n0 + d];
    let w = 2.0 * sigmoid_f(f_d[p.off3 + t * p.n1 + c]);
    f_a[p.off0 + i] = f_a[p.off0 + i] + m * w;
}

@compute @workgroup_size(256)
fn copy_rows_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n0 * p.n1) {
        return;
    }
    let t = i / p.n0;
    let d = i % p.n0;
    f_b[p.off1 + t * p.i1 + d] = f_a[p.off0 + t * p.i0 + d];
}

@compute @workgroup_size(64)
fn rope_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let half = p.i0 / 2u;
    let pid = wid.x * 64u + lid;
    if (pid >= p.n1 * p.n2 * half) {
        return;
    }
    let ic = pid % half;
    let gh = pid / half;
    let h = gh % p.n1;
    let t = gh / p.n1;
    let pos_f = f32(p.n3 + t * p.i2);
    let theta = pos_f * pow(pf0(), -2.0 * f32(ic) / f32(p.i0));
    let c = cos(theta);
    let s = sin(theta);
    let base = p.off0 + t * p.i1 + h * p.n0;
    let x0 = f_a[base + ic];
    let x1 = f_a[base + ic + half];
    f_a[base + ic] = x0 * c - x1 * s;
    f_a[base + ic + half] = x0 * s + x1 * c;
}

fn conv_hist(in_off: u32, in_stride: u32, t: i32, c: u32, ch: u32, s0: f32, s1: f32, s2: f32) -> f32 {
    if (t >= 0) {
        return f_a[in_off + u32(t) * in_stride + c];
    }
    if (t == -1) {
        return s2;
    }
    if (t == -2) {
        return s1;
    }
    return s0;
}

@compute @workgroup_size(256)
fn gdn_conv_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    let ch = p.n0;
    if (i >= ch * p.n1) {
        return;
    }
    let t = i / ch;
    let c = i % ch;
    let sb = p.off2;
    let s0 = f_c[sb + c];
    let s1 = f_c[sb + ch + c];
    let s2 = f_c[sb + 2u * ch + c];
    let ti = i32(t);
    let h0 = conv_hist(p.off0, p.i0, ti - 3, c, ch, s0, s1, s2);
    let h1 = conv_hist(p.off0, p.i0, ti - 2, c, ch, s0, s1, s2);
    let h2 = conv_hist(p.off0, p.i0, ti - 1, c, ch, s0, s1, s2);
    let x = f_a[p.off0 + t * p.i0 + c];
    let wb = p.off3 + c * 4u;
    let acc = h0 * f_b[wb] + h1 * f_b[wb + 1u] + h2 * f_b[wb + 2u] + x * f_b[wb + 3u];
    f_d[p.off1 + t * ch + c] = silu_f(acc);
}

@compute @workgroup_size(256)
fn gdn_conv_state_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let c = wid.x * 256u + lid;
    let ch = p.n0;
    if (c >= ch) {
        return;
    }
    let sb = p.off2;
    let s0 = f_c[sb + c];
    let s1 = f_c[sb + ch + c];
    let s2 = f_c[sb + 2u * ch + c];
    let ti = i32(p.n1);
    let n0v = conv_hist(p.off0, p.i0, ti - 3, c, ch, s0, s1, s2);
    let n1v = conv_hist(p.off0, p.i0, ti - 2, c, ch, s0, s1, s2);
    let n2v = conv_hist(p.off0, p.i0, ti - 1, c, ch, s0, s1, s2);
    f_c[sb + c] = n0v;
    f_c[sb + ch + c] = n1v;
    f_c[sb + 2u * ch + c] = n2v;
}

@compute @workgroup_size(32)
fn gdn_bg_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    if (lid >= 32u) {
        return;
    }
    let t = wid.x;
    if (t >= p.n0) {
        return;
    }
    let base = t * p.i0;
    let beta = sigmoid_f(f_a[base + lid]);
    let x = f_a[base + 32u + lid] + f_c[p.off0 + lid];
    let sp = max(x, 0.0) + log(1.0 + exp(-abs(x)));
    let g = f_b[p.off1 + lid] * sp;
    let ob = t * 64u;
    f_d[ob + lid] = beta;
    f_d[ob + 32u + lid] = exp(g);
}

var<workgroup> dk0: array<f32, 128>;
var<workgroup> dq0: array<f32, 128>;
var<workgroup> dk1: array<f32, 128>;
var<workgroup> dq1: array<f32, 128>;

@compute @workgroup_size(128)
fn gdn_delta_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let h = wid.x;
    if (h >= p.n0) {
        return;
    }
    let ik = h % p.i0;
    let st_base = h * 16384u;
    let kb0 = ik * 128u;
    let scale = pf0();
    for (var t = 0u; t < p.n1; t++) {
        if ((t & 1u) == 0u) {
            dk0[lid] = f_c[kb0 + t * p.i1 + lid];
            dq0[lid] = f_b[kb0 + t * p.i1 + lid];
        } else {
            dk1[lid] = f_c[kb0 + t * p.i1 + lid];
            dq1[lid] = f_b[kb0 + t * p.i1 + lid];
        }
        workgroupBarrier();
        let beta = f_e[t * 64u + h];
        let decay = f_e[t * 64u + 32u + h];
        let vb = t * p.i3 + p.i2 + h * 128u + lid;
        let vcur = f_d[vb];
        var kvm0 = 0.0; var kvm1 = 0.0; var kvm2 = 0.0; var kvm3 = 0.0;
        var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;
        for (var i4 = 0u; i4 < 32u; i4++) {
            let i = i4 * 4u;
            if ((t & 1u) == 0u) {
                let a0 = f_a[st_base + i * 128u + lid] * decay;
                let a1 = f_a[st_base + (i + 1u) * 128u + lid] * decay;
                let a2 = f_a[st_base + (i + 2u) * 128u + lid] * decay;
                let a3 = f_a[st_base + (i + 3u) * 128u + lid] * decay;
                f_a[st_base + i * 128u + lid] = a0;
                f_a[st_base + (i + 1u) * 128u + lid] = a1;
                f_a[st_base + (i + 2u) * 128u + lid] = a2;
                f_a[st_base + (i + 3u) * 128u + lid] = a3;
                kvm0 = fma(a0, dk0[i], kvm0); kvm1 = fma(a1, dk0[i + 1u], kvm1);
                kvm2 = fma(a2, dk0[i + 2u], kvm2); kvm3 = fma(a3, dk0[i + 3u], kvm3);
            } else {
                let a0 = f_a[st_base + i * 128u + lid] * decay;
                let a1 = f_a[st_base + (i + 1u) * 128u + lid] * decay;
                let a2 = f_a[st_base + (i + 2u) * 128u + lid] * decay;
                let a3 = f_a[st_base + (i + 3u) * 128u + lid] * decay;
                f_a[st_base + i * 128u + lid] = a0;
                f_a[st_base + (i + 1u) * 128u + lid] = a1;
                f_a[st_base + (i + 2u) * 128u + lid] = a2;
                f_a[st_base + (i + 3u) * 128u + lid] = a3;
                kvm0 = fma(a0, dk1[i], kvm0); kvm1 = fma(a1, dk1[i + 1u], kvm1);
                kvm2 = fma(a2, dk1[i + 2u], kvm2); kvm3 = fma(a3, dk1[i + 3u], kvm3);
            }
        }
        let kvm = (kvm0 + kvm1) + (kvm2 + kvm3);
        let delta = (vcur - kvm) * beta;
        for (var i4 = 0u; i4 < 32u; i4++) {
            let i = i4 * 4u;
            if ((t & 1u) == 0u) {
                let s0 = f_a[st_base + i * 128u + lid] + dk0[i] * delta;
                let s1 = f_a[st_base + (i + 1u) * 128u + lid] + dk0[i + 1u] * delta;
                let s2 = f_a[st_base + (i + 2u) * 128u + lid] + dk0[i + 2u] * delta;
                let s3 = f_a[st_base + (i + 3u) * 128u + lid] + dk0[i + 3u] * delta;
                f_a[st_base + i * 128u + lid] = s0;
                f_a[st_base + (i + 1u) * 128u + lid] = s1;
                f_a[st_base + (i + 2u) * 128u + lid] = s2;
                f_a[st_base + (i + 3u) * 128u + lid] = s3;
                acc0 = fma(s0, dq0[i], acc0); acc1 = fma(s1, dq0[i + 1u], acc1);
                acc2 = fma(s2, dq0[i + 2u], acc2); acc3 = fma(s3, dq0[i + 3u], acc3);
            } else {
                let s0 = f_a[st_base + i * 128u + lid] + dk1[i] * delta;
                let s1 = f_a[st_base + (i + 1u) * 128u + lid] + dk1[i + 1u] * delta;
                let s2 = f_a[st_base + (i + 2u) * 128u + lid] + dk1[i + 2u] * delta;
                let s3 = f_a[st_base + (i + 3u) * 128u + lid] + dk1[i + 3u] * delta;
                f_a[st_base + i * 128u + lid] = s0;
                f_a[st_base + (i + 1u) * 128u + lid] = s1;
                f_a[st_base + (i + 2u) * 128u + lid] = s2;
                f_a[st_base + (i + 3u) * 128u + lid] = s3;
                acc0 = fma(s0, dq1[i], acc0); acc1 = fma(s1, dq1[i + 1u], acc1);
                acc2 = fma(s2, dq1[i + 2u], acc2); acc3 = fma(s3, dq1[i + 3u], acc3);
            }
        }
        f_f[t * (p.n0 * 128u) + h * 128u + lid] = ((acc0 + acc1) + (acc2 + acc3)) * scale;
    }
}

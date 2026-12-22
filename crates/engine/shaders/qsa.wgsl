@compute @workgroup_size(128)
fn pool_mean(@builtin(local_invocation_index) lid: u32) {
    if (lid >= 128u) {
        return;
    }
    let pos = p.n2;
    var acc = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let row = pos - 3u + j;
        acc += f_a[p.off0 + row * 128u + lid];
    }
    f_b[p.off1 + lid] = acc * 0.25;
}

@compute @workgroup_size(256)
fn idx_score(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let b = wid.x * 256u + lid;
    if (b >= p.n0) {
        return;
    }
    var s = 0.0;
    for (var h = 0u; h < p.n1; h++) {
        var dot = 0.0;
        for (var d = 0u; d < p.i0; d++) {
            dot = fma(f_a[p.off1 + h * p.i0 + d], f_b[p.off0 + b * p.i0 + d], dot);
        }
        s += max(dot, 0.0);
    }
    f_c[p.off2 + b] = s * pf0();
}

var<workgroup> sc: array<f32, 4096>;
var<workgroup> red: array<f32, 256>;
var<workgroup> mx: f32;
var<workgroup> sm: f32;

@compute @workgroup_size(256)
fn attn(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let h = wid.x;
    if (h >= p.n1) {
        return;
    }
    let hd = p.n0;
    let kv_h = h / p.i1;
    let kv_stride = p.i3;
    let pos_cnt = p.n2;

    for (var s = lid; s < pos_cnt; s += 256u) {
        var pos_kv = s;
        if (p.i0 == 0u) {
            pos_kv = u32_a[p.i2 + s];
        }
        var dot = 0.0;
        let qb = p.off0 + h * hd;
        let kb = p.off1 + pos_kv * kv_stride + kv_h * hd;
        for (var d = 0u; d < hd; d++) {
            dot = fma(f_a[qb + d], f_b[kb + d], dot);
        }
        sc[s] = dot * pf0();
    }
    workgroupBarrier();

    var mloc = -1.0e30;
    for (var s = lid; s < pos_cnt; s += 256u) {
        mloc = max(mloc, sc[s]);
    }
    red[lid] = mloc;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            red[lid] = max(red[lid], red[lid + stride]);
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        mx = red[0];
    }
    workgroupBarrier();

    var eloc = 0.0;
    for (var s = lid; s < pos_cnt; s += 256u) {
        let e = exp(sc[s] - mx);
        sc[s] = e;
        eloc += e;
    }
    red[lid] = eloc;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        sm = red[0];
    }
    workgroupBarrier();

    let sum = sm;
    for (var d = lid; d < hd; d += 256u) {
        var acc = 0.0;
        for (var s = 0u; s < pos_cnt; s++) {
            var pos_kv = s;
            if (p.i0 == 0u) {
                pos_kv = u32_a[p.i2 + s];
            }
            let vb = p.off2 + pos_kv * kv_stride + kv_h * hd;
            acc = fma(sc[s] / sum, f_c[vb + d], acc);
        }
        f_d[p.off3 + h * hd + d] = acc;
    }
}

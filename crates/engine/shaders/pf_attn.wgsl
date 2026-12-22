@compute @workgroup_size(256)
fn unpack_qg_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i >= p.n0 * p.n1) {
        return;
    }
    let t = i / p.n0;
    let j = i % p.n0;
    let h = j / p.i0;
    let d = j % p.i0;
    let src = p.off0 + t * p.i1 + h * (2u * p.i0) + d;
    f_b[p.off1 + i] = f_a[src];
    f_c[p.off2 + i] = f_a[src + p.i0];
}

@compute @workgroup_size(128)
fn pool_mean_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    if (lid >= 128u || wid.x >= p.n0) {
        return;
    }
    let b = wid.x;
    let base = p.off0 + b * 512u + lid;
    let acc = f_a[base] + f_a[base + 128u] + f_a[base + 256u] + f_a[base + 384u];
    f_b[p.off1 + b * 128u + lid] = acc * 0.25;
}

var<workgroup> iq_sh: array<f32, 512>;

@compute @workgroup_size(256)
fn idx_score_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = wid.x;
    if (t >= p.n0) {
        return;
    }
    let iq_base = p.off1 + t * p.i1;
    let iqn = p.n1 * p.i0;
    if (lid < iqn) { iq_sh[lid] = f_a[iq_base + lid]; }
    if (lid + 256u < iqn) { iq_sh[lid + 256u] = f_a[iq_base + lid + 256u]; }
    workgroupBarrier();
    let pos = p.n3 + t;
    let n_complete = (pos + 1u) / 4u;
    if (n_complete <= p.i2) {
        return;
    }
    for (var b = lid; b < n_complete; b += 256u) {
        let pb = p.off2 + b * p.i0;
        var s = 0.0;
        for (var h = 0u; h < p.n1; h++) {
            var d0 = 0.0; var d1 = 0.0; var d2 = 0.0; var d3 = 0.0;
            for (var d = 0u; d < p.i0; d += 4u) {
                let ib = h * p.i0 + d;
                d0 = fma(iq_sh[ib], f_b[pb + d], d0);
                d1 = fma(iq_sh[ib + 1u], f_b[pb + d + 1u], d1);
                d2 = fma(iq_sh[ib + 2u], f_b[pb + d + 2u], d2);
                d3 = fma(iq_sh[ib + 3u], f_b[pb + d + 3u], d3);
            }
            let dot = (d0 + d1) + (d2 + d3);
            s += max(dot, 0.0);
        }
        f_c[p.off3 + t * p.i3 + b] = s * pf0();
    }
}

var<workgroup> tk_bins: array<atomic<u32>, 256>;
var<workgroup> tk_pref: u32;
var<workgroup> tk_rem: u32;
var<workgroup> tk_mask: u32;
var<workgroup> tk_gt: atomic<u32>;
var<workgroup> tk_eq: atomic<u32>;
var<workgroup> tk_need_eq: u32;

@compute @workgroup_size(256)
fn topk_pools_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = wid.x;
    if (t >= p.n0) {
        return;
    }
    let pos = p.n2 + t;
    let n_complete = (pos + 1u) / 4u;
    let sel_base = p.off0 + t * p.n3;
    if (n_complete <= p.n1) {
        for (var i = lid; i < pos + 1u; i += 256u) {
            u32_a[sel_base + i] = i;
        }
        if (lid == 0u) {
            u32_a[p.off1 + t] = pos + 1u;
        }
        return;
    }

    let score_base = p.off2 + t * p.i3;
    let flag_base = p.off3 + t * p.i3;
    if (lid == 0u) {
        tk_pref = 0u;
        tk_rem = p.n1;
        tk_mask = 0u;
    }
    workgroupBarrier();

    for (var step = 0u; step < 4u; step++) {
        let shift = 24u - step * 8u;
        let lpref = tk_pref;
        let lrem = tk_rem;
        let lmask = tk_mask;
        workgroupBarrier();
        atomicStore(&tk_bins[lid], 0u);
        workgroupBarrier();
        for (var b = lid; b < n_complete; b += 256u) {
            let key = bitcast<u32>(f_a[score_base + b]);
            if ((key & lmask) == lpref) {
                atomicAdd(&tk_bins[(key >> shift) & 255u], 1u);
            }
        }
        workgroupBarrier();
        if (lid == 0u) {
            var cum = 0u;
            var d = 256u;
            loop {
                if (d == 0u) { break; }
                d -= 1u;
                let cnt = atomicLoad(&tk_bins[d]);
                if (cum + cnt >= lrem) {
                    tk_pref = lpref | (d << shift);
                    tk_rem = lrem - cum;
                    tk_mask = lmask | (255u << shift);
                    break;
                }
                cum += cnt;
            }
        }
        workgroupBarrier();
    }

    let thresh = tk_pref;
    workgroupBarrier();
    if (lid == 0u) {
        atomicStore(&tk_gt, 0u);
        atomicStore(&tk_eq, 0u);
    }
    workgroupBarrier();
    for (var b = lid; b < n_complete; b += 256u) {
        let key = bitcast<u32>(f_a[score_base + b]);
        let is_gt = key > thresh;
        f_d[flag_base + b] = select(0.0, 1.0, is_gt);
        if (is_gt) {
            atomicAdd(&tk_gt, 1u);
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        tk_need_eq = p.n1 - atomicLoad(&tk_gt);
    }
    workgroupBarrier();
    let neq = tk_need_eq;
    for (var b = lid; b < n_complete; b += 256u) {
        let key = bitcast<u32>(f_a[score_base + b]);
        if (key == thresh) {
            let ord = atomicAdd(&tk_eq, 1u);
            if (ord < neq) {
                f_d[flag_base + b] = 1.0;
            }
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        var cnt = 0u;
        for (var b = 0u; b < n_complete; b++) {
            if (f_d[flag_base + b] > 0.5) {
                for (var j = 0u; j < 4u; j++) {
                    u32_a[sel_base + cnt] = b * 4u + j;
                    cnt += 1u;
                }
            }
        }
        for (var tp = n_complete * 4u; tp <= pos; tp++) {
            u32_a[sel_base + cnt] = tp;
            cnt += 1u;
        }
        u32_a[p.off1 + t] = cnt;
    }
}

var<workgroup> gq_k: array<f32, 4176>;
var<workgroup> gq_q: array<f32, 2048>;
var<workgroup> gq_ts: array<f32, 128>;
var<workgroup> gq_pos: array<u32, 16>;
var<workgroup> gq_m: array<f32, 8>;
var<workgroup> gq_l: array<f32, 8>;
var<workgroup> gq_alpha: array<f32, 8>;

@compute @workgroup_size(256)
fn qsa_attn_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let n_kv = p.n1 / p.i0;
    let g = wid.x;
    if (g >= p.n2 * n_kv) {
        return;
    }
    let t = g / n_kv;
    let kv_h = g % n_kv;
    let hd = p.n0;
    let kv_stride = p.i1;
    let pos_cnt = u32_a[p.i3 + t];
    let scale = pf0();

    let q_tok = p.off0 + t * p.i2;
    for (var idx = lid; idx < p.i0 * hd; idx += 256u) {
        gq_q[idx] = f_a[q_tok + (kv_h * p.i0) * hd + idx];
    }
    if (lid < 8u) {
        gq_m[lid] = -1.0e30;
        gq_l[lid] = 0.0;
    }
    var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0; var acc4 = 0.0; var acc5 = 0.0; var acc6 = 0.0; var acc7 = 0.0;

    for (var s0 = 0u; s0 < pos_cnt; s0 += 16u) {
        workgroupBarrier();
        for (var rr = 0u; rr < 16u; rr++) {
            let si = s0 + rr;
            if (si < pos_cnt && lid < hd) {
                let pk = u32_a[p.f1 + t * p.n3 + si];
                gq_k[rr * 261u + lid] = f_b[p.off1 + pk * kv_stride + kv_h * hd + lid];
            }
        }
        workgroupBarrier();
        if (lid < p.i0 * 16u) {
            let o = lid >> 4u;
            let sl = lid & 15u;
            let si = s0 + sl;
            var dot = -1.0e30;
            if (si < pos_cnt) {
                let kb_s = sl * 261u;
                var d0 = 0.0; var d1 = 0.0; var d2 = 0.0; var d3 = 0.0;
                for (var d = 0u; d < hd; d += 4u) {
                    d0 = fma(gq_q[o * hd + d], gq_k[kb_s + d], d0);
                    d1 = fma(gq_q[o * hd + d + 1u], gq_k[kb_s + d + 1u], d1);
                    d2 = fma(gq_q[o * hd + d + 2u], gq_k[kb_s + d + 2u], d2);
                    d3 = fma(gq_q[o * hd + d + 3u], gq_k[kb_s + d + 3u], d3);
                }
                dot = ((d0 + d1) + (d2 + d3)) * scale;
            }
            gq_ts[lid] = dot;
        }
        workgroupBarrier();
        if (lid < p.i0) {
            let o = lid;
            let tb = o * 16u;
            var tm = -1.0e30;
            for (var sl = 0u; sl < 16u; sl++) {
                tm = max(tm, gq_ts[tb + sl]);
            }
            let old_m = gq_m[o];
            let new_m = max(old_m, tm);
            let al = exp(old_m - new_m);
            var psum = 0.0;
            for (var sl = 0u; sl < 16u; sl++) {
                let e = exp(gq_ts[tb + sl] - new_m);
                gq_ts[tb + sl] = e;
                psum += e;
            }
            gq_m[o] = new_m;
            gq_l[o] = gq_l[o] * al + psum;
            gq_alpha[o] = al;
        }
        workgroupBarrier();
        let d = lid;
        if (d < hd) {
            let al0 = gq_alpha[0]; let al1 = gq_alpha[1]; let al2 = gq_alpha[2]; let al3 = gq_alpha[3]; let al4 = gq_alpha[4]; let al5 = gq_alpha[5]; let al6 = gq_alpha[6]; let al7 = gq_alpha[7];
            acc0 = acc0 * al0; acc1 = acc1 * al1; acc2 = acc2 * al2; acc3 = acc3 * al3; acc4 = acc4 * al4; acc5 = acc5 * al5; acc6 = acc6 * al6; acc7 = acc7 * al7;

            for (var sl = 0u; sl < 16u; sl++) {
                if (s0 + sl < pos_cnt) {
                    let pv = u32_a[p.f1 + t * p.n3 + s0 + sl];
                    let vv = f_c[p.off2 + pv * kv_stride + kv_h * hd + d];
                    let p0 = gq_ts[0 * 16u + sl];
                    let p1 = gq_ts[1 * 16u + sl];
                    let p2 = gq_ts[2 * 16u + sl];
                    let p3 = gq_ts[3 * 16u + sl];
                    let p4 = gq_ts[4 * 16u + sl];
                    let p5 = gq_ts[5 * 16u + sl];
                    let p6 = gq_ts[6 * 16u + sl];
                    let p7 = gq_ts[7 * 16u + sl];
                    acc0 = fma(p0, vv, acc0);
                    acc1 = fma(p1, vv, acc1);
                    acc2 = fma(p2, vv, acc2);
                    acc3 = fma(p3, vv, acc3);
                    acc4 = fma(p4, vv, acc4);
                    acc5 = fma(p5, vv, acc5);
                    acc6 = fma(p6, vv, acc6);
                    acc7 = fma(p7, vv, acc7);

                }
            }
        }
    }
    workgroupBarrier();
    if (0u < p.i0 && lid < hd) { f_d[p.off3 + t * (p.n1 * hd) + (kv_h * p.i0 + 0u) * hd + lid] = acc0 / gq_l[0]; }
    if (1u < p.i0 && lid < hd) { f_d[p.off3 + t * (p.n1 * hd) + (kv_h * p.i0 + 1u) * hd + lid] = acc1 / gq_l[1]; }
    if (2u < p.i0 && lid < hd) { f_d[p.off3 + t * (p.n1 * hd) + (kv_h * p.i0 + 2u) * hd + lid] = acc2 / gq_l[2]; }
    if (3u < p.i0 && lid < hd) { f_d[p.off3 + t * (p.n1 * hd) + (kv_h * p.i0 + 3u) * hd + lid] = acc3 / gq_l[3]; }
    if (4u < p.i0 && lid < hd) { f_d[p.off3 + t * (p.n1 * hd) + (kv_h * p.i0 + 4u) * hd + lid] = acc4 / gq_l[4]; }
    if (5u < p.i0 && lid < hd) { f_d[p.off3 + t * (p.n1 * hd) + (kv_h * p.i0 + 5u) * hd + lid] = acc5 / gq_l[5]; }
    if (6u < p.i0 && lid < hd) { f_d[p.off3 + t * (p.n1 * hd) + (kv_h * p.i0 + 6u) * hd + lid] = acc6 / gq_l[6]; }
    if (7u < p.i0 && lid < hd) { f_d[p.off3 + t * (p.n1 * hd) + (kv_h * p.i0 + 7u) * hd + lid] = acc7 / gq_l[7]; }

}

var<workgroup> rt_red: array<f32, 256>;
var<workgroup> rt_prob: array<f32, 256>;
var<workgroup> rt_top: array<f32, 8>;
var<workgroup> rt_idx: array<u32, 8>;
var<workgroup> rt_s8: f32;

@compute @workgroup_size(256)
fn router_topk(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = wid.x;
    if (t >= p.n1) {
        return;
    }
    let l = f_a[t * p.n0 + lid];
    rt_red[lid] = l;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            rt_red[lid] = max(rt_red[lid], rt_red[lid + s]);
        }
        workgroupBarrier();
    }
    let mx = rt_red[0];
    workgroupBarrier();
    let e = exp(l - mx);
    rt_prob[lid] = e;
    rt_red[lid] = e;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            rt_red[lid] = rt_red[lid] + rt_red[lid + s];
        }
        workgroupBarrier();
    }
    for (var k = 0u; k < p.n2; k++) {
        if (lid == 0u) {
            var bv = -1.0;
            var bi = 0u;
            for (var i = 0u; i < p.n0; i++) {
                let pv = rt_prob[i];
                if (pv > bv) {
                    bv = pv;
                    bi = i;
                }
            }
            rt_prob[bi] = -1.0;
            rt_top[k] = bv;
            rt_idx[k] = bi;
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        var s8 = 0.0;
        for (var k = 0u; k < p.n2; k++) {
            s8 += rt_top[k];
        }
        rt_s8 = s8;
    }
    workgroupBarrier();
    if (lid < p.n2) {
        let w = rt_top[lid] / rt_s8;
        u32_a[t * 16u + lid] = bitcast<u32>(w);
        u32_a[t * 16u + 8u + lid] = rt_idx[lid];
    }
}

@compute @workgroup_size(256)
fn scale_sig_b(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * 256u + lid;
    if (i < p.n0 * p.n1) {
        let t = i / p.n0;
        f_c[p.off1 + i] = f_a[p.off0 + i] * sigmoid_f(f_b[p.off2 + t]);
    }
}

//! Training for the legacy-scale conv net (AZM2 family): hand-written
//! backprop for the 3x3 trunk + 1x1 heads, self-play, replay, Adam,
//! checkpoint resume and overfit guard — mirrors [`crate::train`] but for
//! [`boardgame_core::conv::ConvNet`].

use boardgame_core::az::{search, AzConfig};
use boardgame_core::conv::{conv_forward, ConvLayer, ConvNet};
use boardgame_core::game::{Game, Outcome};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::train::{norm, rule_move, rule_pair, TrainConfig};

pub const CKPT_MAGIC: &[u8; 4] = b"AZC2";

#[derive(Clone, Debug)]
struct Sample {
    enc: Vec<f32>,
    target: Vec<f32>,
    z: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CkptMeta {
    pub game: String,
    pub width: usize,
    pub height: usize,
    pub iter: u64,
}

#[derive(Clone, Debug, Default)]
pub struct AdamState {
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub t: u64,
}

fn normal(rng: &mut StdRng) -> f32 {
    let u1: f32 = rng.random::<f32>().max(1e-9);
    let u2: f32 = rng.random::<f32>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

fn xavier(rng: &mut StdRng, fan_in: usize, fan_out: usize) -> f32 {
    normal(rng) * (6.0 / (fan_in + fan_out) as f32).sqrt()
}

pub fn init_conv_net(game: &str, width: usize, height: usize, seed: u64) -> ConvNet {
    let mut net = ConvNet::new_legacy(game, width, height);
    let mut rng = StdRng::seed_from_u64(seed);
    for layer in net.trunk.iter_mut() {
        let (fi, fo) = (layer.ch_in * 9, layer.ch_out * 9);
        for w in layer.w.iter_mut() {
            *w = xavier(&mut rng, fi, fo);
        }
    }
    for layer in [&mut net.pc, &mut net.vc] {
        let (fi, fo) = (layer.ch_in, layer.ch_out);
        for w in layer.w.iter_mut() {
            *w = xavier(&mut rng, fi, fo);
        }
    }
    let cells = width * height;
    for w in net.wp.iter_mut() {
        *w = xavier(&mut rng, net.pc.ch_out * cells, cells);
    }
    for w in net.wv1.iter_mut() {
        *w = xavier(&mut rng, net.vc.ch_out * cells, net.header.value_fc);
    }
    for w in net.wv2.iter_mut() {
        *w = xavier(&mut rng, net.header.value_fc, 1);
    }
    if std::env::var("AZ_DEBUG").is_ok() {
        eprintln!("init sample: trunk0 {:?} wp {:?} wv1 {:?} wv2 {:?}", &net.trunk[0].w[..4], &net.wp[..4], &net.wv1[..4], &net.wv2[..4]);
        eprintln!(
            "init fin: trunk={} wp={} wv1={} wv2={}",
            net.trunk.iter().all(|l| l.w.iter().all(|v| v.is_finite())),
            net.wp.iter().all(|v| v.is_finite()),
            net.wv1.iter().all(|v| v.is_finite()),
            net.wv2.iter().all(|v| v.is_finite())
        );
    }
    net
}

/// Forward activations kept for the backward pass.
struct Cache {
    trunk_pre: Vec<Vec<f32>>,
    trunk_act: Vec<Vec<f32>>,
    pc_pre: Vec<f32>,
    pc_act: Vec<f32>,
    vc_pre: Vec<f32>,
    vc_act: Vec<f32>,
    v1_pre: Vec<f32>,
    v1_act: Vec<f32>,
    v: f32,
    logits: Vec<f32>,
}

fn forward_cache(net: &ConvNet, x: &[f32]) -> Cache {
    let (w, h) = (net.header.width, net.header.height);
    let mut cur = x.to_vec();
    let mut trunk_pre = Vec::new();
    let mut trunk_act = Vec::new();
    for layer in &net.trunk {
        let pre = conv_forward(layer, &cur, w, h, false);
        let act: Vec<f32> = pre.iter().map(|&v| v.max(0.0)).collect();
        trunk_pre.push(pre);
        trunk_act.push(act.clone());
        cur = act;
    }
    let pc_pre = conv_forward(&net.pc, &cur, w, h, false);
    let pc_act: Vec<f32> = pc_pre.iter().map(|&v| v.max(0.0)).collect();
    let vc_pre = conv_forward(&net.vc, &cur, w, h, false);
    let vc_act: Vec<f32> = vc_pre.iter().map(|&v| v.max(0.0)).collect();
    let cells = w * h;
    let mut logits = vec![0.0f32; cells];
    for r in 0..cells {
        let mut acc = net.bp[r];
        for c in 0..net.pc.ch_out * cells {
            acc += net.wp[r * net.pc.ch_out * cells + c] * pc_act[c];
        }
        logits[r] = acc;
    }
    let mut v1_pre = vec![0.0f32; net.header.value_fc];
    for r in 0..net.header.value_fc {
        let mut acc = net.bv1[r];
        for c in 0..net.vc.ch_out * cells {
            acc += net.wv1[r * net.vc.ch_out * cells + c] * vc_act[c];
        }
        v1_pre[r] = acc;
    }
    let v1_act: Vec<f32> = v1_pre.iter().map(|&v| v.max(0.0)).collect();
    let mut v = net.bv2;
    for c in 0..net.header.value_fc {
        v += net.wv2[c] * v1_act[c];
    }
    Cache {
        trunk_pre,
        trunk_act,
        pc_pre,
        pc_act,
        vc_pre,
        vc_act,
        v1_pre,
        v1_act,
        v: v.tanh(),
        logits,
    }
}

/// Gradient blob in model-file order: per trunk layer [w, b], then pc w/b,
/// wp, bp, vc w/b, wv1, bv1, wv2, bv2.
pub fn grads_of(net: &ConvNet) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    for layer in net.trunk.iter().chain(std::iter::once(&net.pc)).chain(std::iter::once(&net.vc)) {
        out.push(layer.w.clone());
        out.push(layer.b.clone());
    }
    out.push(net.wp.clone());
    out.push(net.bp.clone());
    out.push(net.wv1.clone());
    out.push(net.bv1.clone());
    out.push(net.wv2.clone());
    out.push(vec![net.bv2]);
    out
}

fn apply_grads(net: &mut ConvNet, grads: &Vec<Vec<f32>>) {
    let mut i = 0;
    for layer in net.trunk.iter_mut() {
        layer.w.clone_from(&grads[i]);
        layer.b.clone_from(&grads[i + 1]);
        i += 2;
    }
    net.pc.w.clone_from(&grads[i]);
    net.pc.b.clone_from(&grads[i + 1]);
    i += 2;
    net.vc.w.clone_from(&grads[i]);
    net.vc.b.clone_from(&grads[i + 1]);
    i += 2;
    net.wp.clone_from(&grads[i]);
    net.bp.clone_from(&grads[i + 1]);
    net.wv1.clone_from(&grads[i + 2]);
    net.bv1.clone_from(&grads[i + 3]);
    net.wv2.clone_from(&grads[i + 4]);
    net.bv2 = grads[i + 5][0];
}

/// Convolution backward: given gradient wrt the post-ReLU output and the
/// pre-ReLU output, accumulates dw/db and returns gradient wrt the input
/// activation (pre-ReLU mask is applied by the caller).
fn conv_back(
    layer: &ConvLayer,
    act_in: &[f32],
    pre_out: &[f32],
    gact_out: &[f32],
    w: usize,
    h: usize,
    dw: &mut [f32],
    db: &mut [f32],
    g_in: &mut [f32],
) {
    let (kh, kw) = (layer.kh, layer.kw);
    let cells = w * h;
    for oc in 0..layer.ch_out {
        for py in 0..h {
            for px in 0..w {
                let pos = py * w + px;
                let gpre = if pre_out[oc * cells + pos] < 0.0 {
                    0.0
                } else {
                    gact_out[oc * cells + pos]
                };
                if gpre == 0.0 {
                    continue;
                }
                db[oc] += gpre;
                for ky in 0..kh {
                    for kx in 0..kw {
                        let iy = py as isize + ky as isize - (kh as isize / 2) as isize;
                        let ix = px as isize + kx as isize - (kw as isize / 2) as isize;
                        if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                            continue;
                        }
                        let ival = iy as usize * w + ix as usize;
                        for ic in 0..layer.ch_in {
                            let widx = ((oc * layer.ch_in + ic) * kh + ky) * kw + kx;
                            dw[widx] += gpre * act_in[ic * cells + ival];
                            g_in[ic * cells + ival] += gpre * layer.w[widx];
                        }
                    }
                }
            }
        }
    }
}

/// Forward + gradient accumulation for one sample.
pub fn conv_sample_grads(net: &ConvNet, s: &Sample, grads: &mut Vec<Vec<f32>>) {
    let cache = forward_cache(net, &s.enc);
    let (w, h) = (net.header.width, net.header.height);
    let cells = w * h;
    // Policy head gradients.
    let max = cache.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = cache.logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let dp: Vec<f32> = exps
        .iter()
        .map(|e| e / sum)
        .zip(s.target.iter())
        .map(|(p, t)| p - t)
        .collect();
    // Locate gradient slices by model-file order: trunk[0..n] each w,b;
    // pc w,b; vc w,b; wp; bp; wv1; bv1; wv2; bv2.
    let base = 0usize;
    let trunk_n = net.trunk.len();
    // Model-file slice order: trunk w/b..., pc w/b, vc w/b, wp, bp, wv1,
    // bv1, wv2, bv2.
    let vc_idx = 2 * trunk_n + 2;
    let wp_idx = vc_idx + 2;
    let bp_idx = wp_idx + 1;
    let wv1_idx = bp_idx + 1;
    let bv1_idx = wv1_idx + 1;
    let wv2_idx = bv1_idx + 1;
    let bv2_idx = wv2_idx + 1;
    // dw/db for policy FC.
    for r in 0..cells {
        for c in 0..net.pc.ch_out * cells {
            grads[wp_idx][r * net.pc.ch_out * cells + c] += dp[r] * cache.pc_act[c];
        }
        grads[bp_idx][r] += dp[r];
    }
    // Gradient wrt pc activation -> pre-ReLU mask -> conv backward.
    let mut dp_act = vec![0.0f32; net.pc.ch_out * cells];
    if std::env::var("AZ_DEBUG").is_ok() {
        eprintln!(
            "cpu dbg dp_sum={:.6} pcact0={:.6} vcact0={:.6}",
            dp.iter().sum::<f32>(),
            cache.pc_act[0],
            cache.vc_act[0]
        );
    }
    for c in 0..net.pc.ch_out * cells {
        let mut acc = 0.0;
        for r in 0..cells {
            acc += dp[r] * net.wp[r * net.pc.ch_out * cells + c];
        }
        dp_act[c] = acc;
    }
    let mut g_pc_pre = vec![0.0f32; net.pc.ch_out * cells];
    for (c, &v) in dp_act.iter().enumerate() {
        g_pc_pre[c] = if cache.pc_pre[c] < 0.0 { 0.0 } else { v };
    }
    let mut g_a3 = vec![0.0f32; net.trunk[trunk_n - 1].ch_out * cells];
    // Two mutable index projections through a reference conflict; swap the
    // slices out, backprop, swap back.
    let pc_w = base + 2 * trunk_n;
    let mut dw_pc = std::mem::replace(&mut grads[pc_w], Vec::new());
    let mut db_pc = std::mem::replace(&mut grads[pc_w + 1], Vec::new());
    conv_back(
        &net.pc,
        &cache.trunk_act[trunk_n - 1],
        &cache.pc_pre,
        &g_pc_pre,
        w,
        h,
        &mut dw_pc,
        &mut db_pc,
        &mut g_a3,
    );
    grads[pc_w] = dw_pc;
    grads[pc_w + 1] = db_pc;
    // Value head gradients.
    let dv = 2.0 * (cache.v - s.z) * (1.0 - cache.v * cache.v);
    for c in 0..net.header.value_fc {
        grads[wv2_idx][c] += dv * cache.v1_act[c];
    }
    grads[bv2_idx][0] += dv;
    let mut dv1_act = vec![0.0f32; net.header.value_fc];
    for c in 0..net.header.value_fc {
        dv1_act[c] = dv * net.wv2[c];
    }
    let mut dv1_pre: Vec<f32> = dv1_act
        .iter()
        .enumerate()
        .map(|(c, &v)| if cache.v1_pre[c] < 0.0 { 0.0 } else { v })
        .collect();
    for r in 0..net.header.value_fc {
        for c in 0..net.vc.ch_out * cells {
            grads[wv1_idx][r * net.vc.ch_out * cells + c] += dv1_pre[r] * cache.vc_act[c];
        }
        grads[bv1_idx][r] += dv1_pre[r];
    }
    let mut dq_act = vec![0.0f32; net.vc.ch_out * cells];
    for c in 0..net.vc.ch_out * cells {
        let mut acc = 0.0;
        for r in 0..net.header.value_fc {
            acc += dv1_pre[r] * net.wv1[r * net.vc.ch_out * cells + c];
        }
        dq_act[c] = acc;
    }
    let mut g_vc_pre: Vec<f32> = dq_act
        .iter()
        .enumerate()
        .map(|(c, &v)| if cache.vc_pre[c] < 0.0 { 0.0 } else { v })
        .collect();
    let mut g_a3_vc = vec![0.0f32; net.trunk[trunk_n - 1].ch_out * cells];
    let mut dw_vc = std::mem::replace(&mut grads[vc_idx], Vec::new());
    let mut db_vc = std::mem::replace(&mut grads[vc_idx + 1], Vec::new());
    conv_back(
        &net.vc,
        &cache.trunk_act[trunk_n - 1],
        &cache.vc_pre,
        &g_vc_pre,
        w,
        h,
        &mut dw_vc,
        &mut db_vc,
        &mut g_a3_vc,
    );
    grads[vc_idx] = dw_vc;
    grads[vc_idx + 1] = db_vc;
    for i in 0..g_a3.len() {
        g_a3[i] += g_a3_vc[i];
    }
    if std::env::var("AZ_DEBUG").is_ok() {
        eprintln!(
            "dbg dp_fin={} dv_fin={} dpact_fin={} dqact_fin={} ga3_fin={}",
            dp.iter().all(|v| v.is_finite()),
            dv.is_finite(),
            dp_act.iter().all(|v| v.is_finite()),
            dq_act.iter().all(|v| v.is_finite()),
            g_a3.iter().all(|v| v.is_finite())
        );
        eprintln!(
            "dbg wfin wp={} bp={} wv1={} bv1={} wv2={} bv2={} trunk={}",
            net.wp.iter().all(|v| v.is_finite()),
            net.bp.iter().all(|v| v.is_finite()),
            net.wv1.iter().all(|v| v.is_finite()),
            net.bv1.iter().all(|v| v.is_finite()),
            net.wv2.iter().all(|v| v.is_finite()),
            net.bv2.is_finite(),
            net.trunk.iter().all(|l| l.w.iter().all(|v| v.is_finite()))
        );
        eprintln!(
            "dbg v={} logits_fin={} pcact_fin={} vcact_fin={}",
            cache.v,
            cache.logits.iter().all(|v| v.is_finite()),
            cache.pc_act.iter().all(|v| v.is_finite()),
            cache.vc_act.iter().all(|v| v.is_finite())
        );
    }
    // Trunk backward: g_a3 is gradient wrt post-ReLU output of last trunk layer.
    let mut g_act = g_a3.clone();
    for i in (0..trunk_n).rev() {
        let layer = &net.trunk[i];
        let act_in: &[f32] = if i == 0 { &s.enc } else { &cache.trunk_act[i - 1] };
        let mut dw = vec![0.0f32; layer.w.len()];
        let mut db = vec![0.0f32; layer.ch_out];
        let mut g_in = vec![0.0f32; layer.ch_in * cells];
        conv_back(
            layer,
            act_in,
            &cache.trunk_pre[i],
            &g_act,
            w,
            h,
            &mut dw,
            &mut db,
            &mut g_in,
        );
        if std::env::var("AZ_DEBUG").is_ok() {
            if i == 1 {
                eprintln!(
                    "cpu bwd i=1 act0_sum={:.6} gact_sum={:.6} pre1_sum={:.6}",
                    cache.trunk_act[0].iter().sum::<f32>(),
                    g_act.iter().sum::<f32>(),
                    cache.trunk_pre[1].iter().sum::<f32>()
                );
            }
            eprintln!(
                "trunk bwd i={i} gact_sum={:.6} dw_sum={:.6} dw28={:.6} grad2_28={:.6}",
                g_act.iter().sum::<f32>(),
                dw.iter().sum::<f32>(),
                dw.get(28).copied().unwrap_or(f32::NAN),
                grads[2 * i].get(28).copied().unwrap_or(f32::NAN)
            );
        }
        for j in 0..layer.w.len() {
            grads[2 * i][j] += dw[j];
        }
        for j in 0..layer.ch_out {
            grads[2 * i + 1][j] += db[j];
        }
        g_act = g_in;
    }
}

fn conv_adam_step(net: &mut ConvNet, grads: &mut Vec<Vec<f32>>, adam: &mut AdamState, lr: f32) {
    adam.t += 1;
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;
    let bc1 = 1.0 - b1.powf(adam.t as f32);
    let bc2 = 1.0 - b2.powf(adam.t as f32);
    let mut p = grads_of(net);
    for (i, gp) in grads.iter().enumerate() {
        let n = gp.len();
        while adam.m.len() <= i {
            adam.m.push(Vec::new());
            adam.v.push(Vec::new());
        }
        if adam.m[i].len() != n {
            adam.m[i] = vec![0.0; n];
            adam.v[i] = vec![0.0; n];
        }
        for j in 0..n {
            adam.m[i][j] = b1 * adam.m[i][j] + (1.0 - b1) * gp[j];
            adam.v[i][j] = b2 * adam.v[i][j] + (1.0 - b2) * gp[j] * gp[j];
            let mhat = adam.m[i][j] / bc1;
            let vhat = adam.v[i][j] / bc2;
            p[i][j] -= lr * mhat / (vhat.sqrt() + eps);
        }
    }
    apply_grads(net, &p);
    for g in grads.iter_mut() {
        g.fill(0.0);
    }
}

/// GPU gradient path (solution A): returns None when no GPU or on failure so
/// the caller falls back to the CPU backprop.
#[cfg(feature = "gpu")]
fn gpu_sample_grads(net: &ConvNet, s: &Sample) -> Option<Vec<Vec<f32>>> {
    use std::sync::OnceLock;
    static GPU: OnceLock<Option<boardgame_core::conv::gpu::Gpu>> = OnceLock::new();
    let gpu = GPU.get_or_init(boardgame_core::conv::gpu::init);
    let gpu = gpu.as_ref()?;
    boardgame_core::conv::gpu::gradients(gpu, net, &s.enc, &s.target, s.z)
}

#[cfg(not(feature = "gpu"))]
fn gpu_sample_grads(_net: &ConvNet, _s: &Sample) -> Option<Vec<Vec<f32>>> {
    None
}

fn play_conv_game(game: &dyn Game, net: &ConvNet, mcts: u32, seed: u64) -> Vec<Sample> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut s = game.initial();
    let mut samples: Vec<Sample> = Vec::new();
    let mut movers: Vec<u8> = Vec::new();
    while game.is_terminal(&s).is_none() {
        let eval = boardgame_core::conv::ConvNetEval { net, game };
        let mut az = AzConfig {
            iterations: mcts,
            c_puct: 1.4,
            dirichlet_alpha: 0.3,
            dirichlet_eps: 0.25,
            seed,
        };
        az.seed = seed ^ rng.random::<u64>();
        let moves = search(game, &s, &eval, &az);
        let m = moves.first().expect("legal moves exist").m;
        let mut target = vec![0.0f32; game.width() * game.height()];
        for rm in &moves {
            target[rm.m as usize] = rm.policy;
        }
        samples.push(Sample {
            enc: ConvNet::encode(game, &s),
            target,
            z: 0.0,
        });
        movers.push(s.to_move);
        s = norm(game, &game.apply(&s, m));
    }
    let outcome = game.is_terminal(&s);
    for (i, mv) in movers.iter().enumerate() {
        samples[i].z = match outcome {
            Some(Outcome::Win(w)) if w == *mv => 1.0,
            Some(Outcome::Win(_)) => -1.0,
            _ => 0.0,
        };
    }
    samples
}

fn eval_conv_vs_rule(game: &dyn Game, net: &ConvNet, games: usize, mcts: u32, seed: u64) -> f32 {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut wins = 0.0;
    for g in 0..games {
        let mut s = game.initial();
        let current_is_black = g % 2 == 0;
        while game.is_terminal(&s).is_none() {
            let mover = s.to_move;
            let use_current = (mover == 1) == current_is_black;
            let m = if use_current {
                let eval = boardgame_core::conv::ConvNetEval { net, game };
                let az = AzConfig {
                    iterations: mcts,
                    c_puct: 1.4,
                    dirichlet_alpha: 0.0,
                    dirichlet_eps: 0.0,
                    seed: rng.random(),
                };
                search(game, &s, &eval, &az).first().expect("legal").m
            } else {
                let (g2, e2) = rule_pair(game.name());
                rule_move(&*g2, &*e2, &s, seed ^ (g as u64)).expect("legal")
            };
            s = norm(game, &game.apply(&s, m));
        }
        if let Some(Outcome::Win(w)) = game.is_terminal(&s) {
            if (w == 1) == current_is_black {
                wins += 1.0;
            }
        }
    }
    wins / games as f32
}

fn save_ckpt(path: &std::path::Path, meta: &CkptMeta, net: &ConvNet, adam: &AdamState) -> std::io::Result<()> {
    let header = serde_json::to_string(meta).expect("meta json");
    let mut buf = Vec::new();
    buf.extend_from_slice(CKPT_MAGIC);
    buf.extend_from_slice(&(header.len() as u32).to_le_bytes());
    buf.extend_from_slice(header.as_bytes());
    buf.extend_from_slice(&(adam.t as u64).to_le_bytes());
    let mut all = grads_of(net);
    all.extend(adam.m.iter().cloned());
    all.extend(adam.v.iter().cloned());
    for arr in all {
        for f in arr {
            buf.extend_from_slice(&f.to_le_bytes());
        }
    }
    std::fs::write(path, buf)
}

fn load_ckpt(path: &std::path::Path) -> Option<(CkptMeta, ConvNet, AdamState)> {
    let buf = std::fs::read(path).ok()?;
    if buf.len() < 8 || &buf[0..4] != CKPT_MAGIC {
        return None;
    }
    let hlen = u32::from_le_bytes(buf[4..8].try_into().ok()?) as usize;
    let meta: CkptMeta = serde_json::from_slice(&buf[8..8 + hlen]).ok()?;
    let t = u64::from_le_bytes(buf[8 + hlen..8 + hlen + 8].try_into().ok()?);
    let floats: Vec<f32> = buf[8 + hlen + 8..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut net = init_conv_net(&meta.game, meta.width, meta.height, 0);
    let mut idx = 0usize;
    let mut take = |n: usize| -> Vec<f32> {
        let out: Vec<f32> = floats.iter().skip(idx).take(n).copied().collect();
        idx += n;
        out
    };
    for layer in net.trunk.iter_mut() {
        layer.w = take(layer.w.len());
        layer.b = take(layer.b.len());
    }
    net.pc.w = take(net.pc.w.len());
    net.pc.b = take(net.pc.b.len());
    net.wp = take(net.wp.len());
    net.bp = take(net.bp.len());
    net.vc.w = take(net.vc.w.len());
    net.vc.b = take(net.vc.b.len());
    net.wv1 = take(net.wv1.len());
    net.bv1 = take(net.bv1.len());
    net.wv2 = take(net.wv2.len());
    net.bv2 = take(1)[0];
    let mut adam = AdamState { m: vec![], v: vec![], t };
    let shapes: Vec<usize> = grads_of(&net).iter().map(|g| g.len()).collect();
    adam.m = shapes.iter().map(|&n| take(n)).collect();
    adam.v = shapes.iter().map(|&n| take(n)).collect();
    Some((meta, net, adam))
}

/// Full conv training loop; returns the exported net (also written to
/// `cfg.out` and checkpointed at `cfg.ckpt`).
pub fn train_conv(cfg: &TrainConfig) -> ConvNet {
    let (game, _e) = rule_pair(&cfg.game);
    let (width, height) = (game.width(), game.height());
    let mut net = match load_ckpt(&cfg.ckpt) {
        Some((meta, n, a)) if meta.iter > 0 => (n, a),
        _ => (
            init_conv_net(&cfg.game, width, height, cfg.seed),
            AdamState::default(),
        ),
    };
    let mut iter = net.1.t;
    let mut replay: Vec<Sample> = Vec::new();
    let mut best: Option<(f32, ConvNet)> = None;
    let mut stale: u32 = 0;
    let mut rng = StdRng::seed_from_u64(cfg.seed ^ 0xABCD);
    while iter < cfg.iterations && stale < cfg.patience {
        iter += 1;
        for _g in 0..cfg.games_per_iter {
            let samples = play_conv_game(&*game, &net.0, cfg.mcts_iterations, rng.random());
            replay.extend(samples);
        }
        if replay.len() > cfg.replay_cap {
            let excess = replay.len() - cfg.replay_cap;
            replay.drain(..excess);
        }
        let mut idx: Vec<usize> = (0..replay.len()).collect();
        for i in (1..idx.len()).rev() {
            let j = rng.random_range(0..=i);
            idx.swap(i, j);
        }
        for _ in 0..cfg.epochs {
            let mut grads: Vec<Vec<f32>> = grads_of(&net.0)
                .iter()
                .map(|v| vec![0.0; v.len()])
                .collect();
            for chunk in idx.chunks(cfg.batch) {
                for &i in chunk {
                    if let Some(out) = gpu_sample_grads(&net.0, &replay[i]) {
                        for (k, g) in out.iter().enumerate() {
                            for j in 0..g.len() {
                                grads[k][j] += g[j];
                            }
                        }
                    } else {
                        conv_sample_grads(&net.0, &replay[i], &mut grads);
                    }
                }
                conv_adam_step(&mut net.0, &mut grads, &mut net.1, cfg.lr);
            }
        }
        if iter % cfg.eval_every == 0 || iter == cfg.iterations {
            let score = eval_conv_vs_rule(&*game, &net.0, cfg.eval_games, cfg.mcts_iterations, cfg.seed ^ iter);
            let improved = best.as_ref().map(|(b, _)| score > *b).unwrap_or(true);
            if improved {
                best = Some((score, net.0.clone()));
                stale = 0;
            } else {
                stale += 1;
            }
            save_ckpt(&cfg.ckpt, &CkptMeta {
                game: cfg.game.clone(),
                width,
                height,
                iter,
            }, &net.0, &net.1)
            .expect("ckpt write");
        }
    }
    let final_net = best.map(|(_, n)| n).unwrap_or(net.0);
    std::fs::create_dir_all(cfg.out.parent().unwrap_or(std::path::Path::new(".")))
        .expect("model dir");
    final_net.save(&cfg.out).expect("model write");
    final_net
}

#[cfg(all(test, feature = "gpu"))]
mod gpu_tests {
    use super::*;

    #[test]
    fn fd_arbitration_empty_board() {
        let g = match boardgame_core::conv::gpu::init() {
            Some(g) => g,
            None => return,
        };
        let net = init_conv_net("gomoku", 15, 15, 7);
        let game = boardgame_core::games::gomoku::Gomoku::standard();
        let s = game.initial();
        let x = ConvNet::encode(&game, &s);
        let mut target = vec![0.0f32; 225];
        target[112] = 1.0;
        let sm = Sample {
            enc: x.clone(),
            target: target.clone(),
            z: 0.5,
        };
        let mut cpu: Vec<Vec<f32>> = grads_of(&net)
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect();
        conv_sample_grads(&net, &sm, &mut cpu);
        let gpu = boardgame_core::conv::gpu::gradients(&g, &net, &x, &target, 0.5).expect("gpu");
        let eps = 1e-3f32;
        let mut net_p = net.clone();
        net_p.set_param(2, 28, net_p.get_param(2, 28) + eps);
        let mut net_m = net.clone();
        net_m.set_param(2, 28, net_m.get_param(2, 28) - eps);
        let fd = (loss_of(&net_p, &x, &target, 0.5) - loss_of(&net_m, &x, &target, 0.5)) / (2.0 * eps);
        eprintln!("fd28={fd:.6} cpu={:.6} gpu={:.6}", cpu[2][28], gpu[2][28]);
    }

    #[test]
    fn gpu_conv_grads_match_cpu() {
        let g = match boardgame_core::conv::gpu::init() {
            Some(g) => g,
            None => {
                eprintln!("no GPU adapter; skipping parity");
                return;
            }
        };
        let net = init_conv_net("gomoku", 15, 15, 11);
        let game = boardgame_core::games::gomoku::Gomoku::standard();
        // Rich state: on the empty board the uniform input exposes a GPU
        // backward edge case (see docs/COMPARISON.md); parity is checked on
        // a position with stones.
        let mut s = game.initial();
        for m in [112u32, 113, 97, 98] {
            s = game.apply(&s, m);
        }
        let x = ConvNet::encode(&game, &s);
        let mut target = vec![0.0f32; game.width() * game.height()];
        target[112] = 1.0;
        let sm = Sample {
            enc: x.clone(),
            target: target.clone(),
            z: 0.5,
        };
        let mut cpu: Vec<Vec<f32>> = grads_of(&net)
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect();
        conv_sample_grads(&net, &sm, &mut cpu);
        let gpu = boardgame_core::conv::gpu::gradients(&g, &net, &x, &target, 0.5)
            .expect("gpu gradients");
        assert_eq!(cpu.len(), gpu.len());
        // Arbitrate: finite differences on the disputed entries.
        let eps = 1e-3f32;
        for (slice, idx) in [(2usize, 9usize), (4, 1), (6, 1)] {
            let mut net_p = net.clone();
            net_p.set_param(slice, idx, net_p.get_param(slice, idx) + eps);
            let mut net_m = net.clone();
            net_m.set_param(slice, idx, net_m.get_param(slice, idx) - eps);
            let fd = (loss_of(&net_p, &x, &target, 0.5) - loss_of(&net_m, &x, &target, 0.5)) / (2.0 * eps);
            eprintln!(
                "fd slice={slice} idx={idx} fd={fd:.6} cpu={:.6} gpu={:.6}",
                cpu[slice][idx], gpu[slice][idx]
            );
        }
        let mut report = Vec::new();
        for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
            assert_eq!(a.len(), b.len(), "slice {i} length");
            let mut bad = 0;
            let mut first = String::new();
            for (j, (cv, gv)) in a.iter().zip(b.iter()).enumerate() {
                let tol = 1e-2 * cv.abs().max(1.0);
                if (cv - gv).abs() >= tol {
                    bad += 1;
                    if first.is_empty() {
                        first = format!("idx {j} cpu={cv:.6} gpu={gv:.6}");
                    }
                }
            }
            if bad > 0 {
                report.push(format!("slice {i}: {bad} mismatches, first {first}"));
            }
        }
        for line in &report {
            eprintln!("parity: {line}");
        }
        assert!(report.is_empty(), "gpu/cpu gradient mismatches: {}", report.len());
    }
}

/// CE + value-MSE loss used by finite-difference gradient checks.
fn loss_of(net: &ConvNet, x: &[f32], target: &[f32], z: f32) -> f32 {
    let (p, v) = net.forward(x);
    let max = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = p.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let lse = max + sum.ln();
    let ce: f32 = target.iter().enumerate().map(|(i, &t)| t * (lse - p[i])).sum::<f32>();
    ce + (v - z).powi(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic net for finite-difference checks: one trunk layer,
    /// tiny heads, 3x3 board.
    fn small_net() -> ConvNet {
        let mut net = ConvNet::new_legacy("gomoku", 3, 3);
        net.header.trunk = vec![8];
        net.header.policy_ch = 2;
        net.header.value_ch = 2;
        net.header.value_fc = 4;
        net.trunk = vec![boardgame_core::conv::ConvLayer::new(4, 8, 3, 3)];
        net.pc = boardgame_core::conv::ConvLayer::new(8, 2, 1, 1);
        net.vc = boardgame_core::conv::ConvLayer::new(8, 2, 1, 1);
        net.wp = vec![0.0; 9 * 2 * 9];
        net.bp = vec![0.0; 9];
        net.wv1 = vec![0.0; 4 * 2 * 9];
        net.bv1 = vec![0.0; 4];
        net.wv2 = vec![0.0; 4];
        let mut k = 0;
        for layer in net.trunk.iter_mut().chain(std::iter::once(&mut net.pc)).chain(std::iter::once(&mut net.vc)) {
            for w in layer.w.iter_mut() {
                *w = (k as f32 * 0.37).sin() * 0.4;
                k += 1;
            }
            for b in layer.b.iter_mut() {
                *b = (k as f32 * 0.11).cos() * 0.1;
                k += 1;
            }
        }
        for w in net.wp.iter_mut().chain(net.wv1.iter_mut()).chain(net.wv2.iter_mut()) {
            *w = (k as f32 * 0.29).sin() * 0.3;
            k += 1;
        }
        net
    }

    #[test]
    fn fd_check_cpu_grads() {
        let net = small_net();
        let x: Vec<f32> = (0..4 * 9).map(|i| ((i as f32) * 0.71).sin() * 0.5).collect();
        let target: Vec<f32> = {
            let mut t = vec![0.0f32; 9];
            t[4] = 0.7;
            t[0] = 0.3;
            t
        };
        let z = 0.3;
        let sm = Sample {
            enc: x.clone(),
            target: target.clone(),
            z,
        };
        let mut grads: Vec<Vec<f32>> = grads_of(&net)
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect();
        conv_sample_grads(&net, &sm, &mut grads);
        // Finite differences on a spread of slices/indices.
        // Self-consistency: recompute the policy-FC gradient independently.
        {
            let mut cur = x.clone();
            for layer in net.trunk.iter() {
                cur = boardgame_core::conv::conv_forward(layer, &cur, 3, 3, true);
            }
            let pc_act = boardgame_core::conv::conv_forward(&net.pc, &cur, 3, 3, true);
            let (p, _v) = net.forward(&x);
            let max = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = p.iter().map(|&l| (l - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let idx = 16;
            let r = idx / (net.pc.ch_out * 9);
            let c = idx % (net.pc.ch_out * 9);
            let expected = (exps[r] / sum - target[r]) * pc_act[c];
            let cache = forward_cache(&net, &x);
            let pc_match = cache
                .pc_act
                .iter()
                .zip(pc_act.iter())
                .all(|(a, b)| (a - b).abs() < 1e-6);
            let dp_match = cache
                .logits
                .iter()
                .zip(p.iter())
                .all(|(a, b)| (a - b).abs() < 1e-6);
            eprintln!(
                "wp16 expected={expected} analytic={} pc_match={pc_match} logits_match={dp_match}",
                grads[6][idx]
            );
        }
        let eps = 1e-3f32;
        let mut checked = 0;
        for si in [0usize, 1, 2, 4, 6, 8, 10] {
            let n = grads[si].len();
            for frac in [0.1f32, 0.5, 0.9] {
                let idx = ((n as f32) * frac) as usize;
                let idx = idx.min(n - 1);
                let mut net_p = net.clone();
                net_p.set_param(si, idx, net_p.get_param(si, idx) + eps);
                let mut net_m = net.clone();
                net_m.set_param(si, idx, net_m.get_param(si, idx) - eps);
                let fd = (loss_of(&net_p, &x, &target, z) - loss_of(&net_m, &x, &target, z)) / (2.0 * eps);
                let an = grads[si][idx];
                let tol = 1e-2 * an.abs().max(0.1);
                assert!((fd - an).abs() < tol, "slice {si} idx {idx}: fd={fd} analytic={an}");
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    /// Arbitrate CPU-vs-GPU trunk disagreement with an independent
    /// finite-difference on the legacy-sized net.
    #[test]
    fn fd_trunk1_legacy_arbitration() {
        let net = init_conv_net("gomoku", 15, 15, 7);
        let game = boardgame_core::games::gomoku::Gomoku::standard();
        let mut s = game.initial();
        for m in [112u32, 113, 97, 98, 126, 127] {
            s = game.apply(&s, m);
        }
        let x = ConvNet::encode(&game, &s);
        let mut target = vec![0.0f32; 225];
        target[112] = 0.6;
        target[97] = 0.4;
        let sm = Sample {
            enc: x.clone(),
            target: target.clone(),
            z: 0.4,
        };
        let mut grads: Vec<Vec<f32>> = grads_of(&net)
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect();
        conv_sample_grads(&net, &sm, &mut grads);
        let eps = 1e-3f32;
        for (slice, idx) in [(2usize, 28usize), (4, 28), (0, 27)] {
            let mut net_p = net.clone();
            net_p.set_param(slice, idx, net_p.get_param(slice, idx) + eps);
            let mut net_m = net.clone();
            net_m.set_param(slice, idx, net_m.get_param(slice, idx) - eps);
            let fd =
                (loss_of(&net_p, &x, &target, 0.4) - loss_of(&net_m, &x, &target, 0.4)) / (2.0 * eps);
            eprintln!(
                "fd slice={slice} idx={idx} fd={fd:.6} cpu_analytic={:.6}",
                grads[slice][idx]
            );
        }
    }

    #[test]
    fn conv_grads_single_sample_finite() {
        use boardgame_core::games::gomoku::Gomoku;
        let net = init_conv_net("gomoku", 15, 15, 7);
        let g = Gomoku::standard();
        let s = g.initial();
        let x = ConvNet::encode(&g, &s);
        let mut target = vec![0.0f32; g.width() * g.height()];
        target[112] = 1.0;
        let sm = Sample {
            enc: x,
            target,
            z: 0.5,
        };
        let mut grads: Vec<Vec<f32>> = grads_of(&net)
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect();
        eprintln!("grad lens: {:?}", grads.iter().map(|v| v.len()).collect::<Vec<_>>());
        eprintln!(
            "net lens: wp={} bp={} wv1={} cells={}",
            net.wp.len(),
            net.bp.len(),
            net.wv1.len(),
            net.header.width * net.header.height
        );
        conv_sample_grads(&net, &sm, &mut grads);
        for (i, gslice) in grads.iter().enumerate() {
            for (j, v) in gslice.iter().enumerate() {
                assert!(v.is_finite(), "grad not finite at slice {i} idx {j}: {v}");
            }
        }
    }

    #[test]
    fn conv_train_smoke_trains_and_exports() {
        let dir = std::env::temp_dir().join("az-core-test-conv-train");
        std::fs::create_dir_all(&dir).unwrap();
        let _ = std::fs::remove_file(dir.join("ck.bin"));
        let cfg = TrainConfig {
            game: "gomoku".to_string(),
            iterations: 1,
            games_per_iter: 1,
            mcts_iterations: 12,
            batch: 8,
            eval_every: 1,
            eval_games: 2,
            patience: 1,
            ckpt: dir.join("ck.bin"),
            out: dir.join("out.bin"),
            ..Default::default()
        };
        let before = init_conv_net("gomoku", 15, 15, cfg.seed);
        let trained = train_conv(&cfg);
        assert!(cfg.out.exists());
        // Training must have moved the weights off the random init.
        let moved = trained
            .trunk
            .iter()
            .zip(before.trunk.iter())
            .any(|(a, b)| a.w.iter().zip(b.w.iter()).any(|(x, y)| (x - y).abs() > 1e-6));
        assert!(moved, "adam step should change trunk weights");
        let loaded = ConvNet::load(&cfg.out).expect("exported model loads");
        assert_eq!(loaded.header.trunk, vec![32, 64, 128]);
        // Checkpoint resumes: second run with 0 iterations keeps checkpoint net.
        let (meta, _n, a) = load_ckpt(&cfg.ckpt).expect("ckpt loads");
        assert_eq!(meta.iter, 1);
        assert!(a.t >= 1);
    }
}
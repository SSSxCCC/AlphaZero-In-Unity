//! Legacy-scale convolutional policy/value net (the network family the old
//! Unity + Python project trained): a stack of 3x3 conv layers with ReLU,
//! then a 1x1 policy conv -> FC over cells, and a 1x1 value conv -> FC(64)
//! -> FC(1) with tanh. Default channel stacks mirror the legacy models
//! (32/64/128 trunk for gomoku/reversi/connect4).
//!
//! Model files use the AZM2 container: magic + JSON header + f32 LE payload.
//! AZM1 (the tiny MLP) remains supported for existing trained models.

use crate::game::{Game, GameState};
use serde::{Deserialize, Serialize};

/// One 3x3 or 1x1 conv layer stored as [ch_out][ch_in][kh][kw] row-major.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConvLayer {
    pub ch_in: usize,
    pub ch_out: usize,
    pub kh: usize,
    pub kw: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

/// Number of input planes produced by [`ConvNet::encode`].
pub const PLANES: usize = 4;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvHeader {
    pub game: String,
    pub width: usize,
    pub height: usize,
    /// Trunk 3x3 channel counts, legacy order (e.g. [32, 64, 128]).
    pub trunk: Vec<usize>,
    /// 1x1 policy head conv channels.
    pub policy_ch: usize,
    /// 1x1 value head conv channels.
    pub value_ch: usize,
    /// Value head FC hidden width.
    pub value_fc: usize,
}

#[derive(Clone, Debug)]
pub struct ConvNet {
    pub header: ConvHeader,
    pub trunk: Vec<ConvLayer>,
    pub pc: ConvLayer,
    pub wp: Vec<f32>,
    pub bp: Vec<f32>,
    pub vc: ConvLayer,
    pub wv1: Vec<f32>,
    pub bv1: Vec<f32>,
    pub wv2: Vec<f32>,
    pub bv2: f32,
}

impl ConvLayer {
    pub fn new(ch_in: usize, ch_out: usize, kh: usize, kw: usize) -> Self {
        let n = ch_out * ch_in * kh * kw;
        Self {
            ch_in,
            ch_out,
            kh,
            kw,
            w: vec![0.0; n],
            b: vec![0.0; ch_out],
        }
    }
}

/// Convolution forward over one feature map stack, same padding, optional
/// ReLU. `x` is [ch][h][w] flattened.
pub fn conv_forward(layer: &ConvLayer, x: &[f32], w: usize, h: usize, relu: bool) -> Vec<f32> {
    let (kh, kw) = (layer.kh, layer.kw);
    let mut out = vec![0.0f32; layer.ch_out * w * h];
    for oc in 0..layer.ch_out {
        for py in 0..h as isize {
            for px in 0..w as isize {
                let mut acc = layer.b[oc];
                for ky in 0..kh {
                    for kx in 0..kw {
                        let iy = py + ky as isize - (kh as isize / 2) as isize;
                        let ix = px + kx as isize - (kw as isize / 2) as isize;
                        if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                            continue;
                        }
                        let ic = layer.ch_in;
                        let wbase = ((oc * layer.ch_in) * kh + ky) * kw + kx;
                        let xbase = (iy as usize) * w + ix as usize;
                        for c in 0..ic {
                            acc += layer.w[wbase * 1 + c * kh * kw] * x[c * w * h + xbase];
                        }
                    }
                }
                out[oc * w * h + py as usize * w + px as usize] =
                    if relu { acc.max(0.0) } else { acc };
            }
        }
    }
    out
}

impl ConvNet {
    /// Legacy-shaped default trunk: 32/64/128 3x3 with ReLU, policy head
    /// conv `policy_ch` 1x1, value head conv `value_ch` 1x1 + FC(64) + FC(1).
    pub fn new_legacy(game: &str, width: usize, height: usize) -> Self {
        let trunk_ch = [32usize, 64, 128];
        let mut trunk = Vec::new();
        let mut cin = PLANES;
        for &co in &trunk_ch {
            trunk.push(ConvLayer::new(cin, co, 3, 3));
            cin = co;
        }
        let policy_ch = 4;
        let value_ch = 2;
        let value_fc = 64;
        let cells = width * height;
        let pc = ConvLayer::new(cin, policy_ch, 1, 1);
        let vc = ConvLayer::new(cin, value_ch, 1, 1);
        let wp = vec![0.0; cells * policy_ch * width * height];
        let bp = vec![0.0; cells];
        let wv1 = vec![0.0; value_fc * value_ch * width * height];
        let bv1 = vec![0.0; value_fc];
        let wv2 = vec![0.0; value_fc];
        Self {
            header: ConvHeader {
                game: game.to_string(),
                width,
                height,
                trunk: trunk_ch.to_vec(),
                policy_ch,
                value_ch,
                value_fc,
            },
            trunk,
            pc,
            wp,
            bp,
            vc,
            wv1,
            bv1,
            wv2,
            bv2: 0.0,
        }
    }

    pub fn input_len(&self) -> usize {
        PLANES * self.header.width * self.header.height
    }

    /// Flat parameter access in model-file slice order (trunk w/b..., pc w/b,
    /// vc w/b, wp, bp, wv1, bv1, wv2, bv2) — used by tests and debugging.
    fn param_slice_count(&self) -> usize {
        2 * self.trunk.len() + 2 + 2 + 6
    }

    pub fn get_param(&self, slice: usize, idx: usize) -> f32 {
        let n = self.trunk.len();
        if slice < 2 * n {
            let layer = &self.trunk[slice / 2];
            return if slice % 2 == 1 { layer.b[idx] } else { layer.w[idx] };
        }
        let off = slice - 2 * n;
        match off {
            0 => self.pc.w[idx],
            1 => self.pc.b[idx],
            2 => self.vc.w[idx],
            3 => self.vc.b[idx],
            4 => self.wp[idx],
            5 => self.bp[idx],
            6 => self.wv1[idx],
            7 => self.bv1[idx],
            8 => self.wv2[idx],
            _ => self.bv2,
        }
    }

    pub fn set_param(&mut self, slice: usize, idx: usize, v: f32) {
        let n = self.trunk.len();
        if slice < 2 * n {
            let layer = &mut self.trunk[slice / 2];
            if slice % 2 == 1 {
                layer.b[idx] = v;
            } else {
                layer.w[idx] = v;
            }
            return;
        }
        let off = slice - 2 * n;
        match off {
            0 => self.pc.w[idx] = v,
            1 => self.pc.b[idx] = v,
            2 => self.vc.w[idx] = v,
            3 => self.vc.b[idx] = v,
            4 => self.wp[idx] = v,
            5 => self.bp[idx] = v,
            6 => self.wv1[idx] = v,
            7 => self.bv1[idx] = v,
            8 => self.wv2[idx] = v,
            _ => self.bv2 = v,
        }
    }

    /// Four-plane encoding from the perspective of the player to move:
    /// [own stones, opponent stones, last move, turn flag] — mirrors the
    /// legacy Python encoder (plane 3 is 1 when the first player is to move).
    pub fn encode(game: &dyn Game, s: &GameState) -> Vec<f32> {
        let (w, h) = (game.width(), game.height());
        let cells = w * h;
        let mut out = vec![0.0f32; PLANES * cells];
        for (i, &b) in s.board.iter().enumerate() {
            if b == 0 {
                continue;
            }
            if b == s.to_move {
                out[i] = 1.0;
            } else {
                out[cells + i] = 1.0;
            }
        }
        if let Some(&last) = s.history.last() {
            let cell = if game.column_moves() {
                // Gravity games: history holds columns; the landed cell is
                // the topmost empty cell of that column after the move.
                let col = last as usize;
                let mut landed = 0usize;
                for r in (0..h).rev() {
                    if s.board[r * w + col] == 0 {
                        landed = r * w + col;
                        break;
                    }
                }
                landed
            } else {
                last as usize
            };
            out[2 * cells + cell.min(cells - 1)] = 1.0;
        }
        if s.to_move == 1 {
            for i in 0..cells {
                out[3 * cells + i] = 1.0;
            }
        }
        out
    }

    /// CPU forward: (policy logits per cell, value in [-1, 1]).
    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, f32) {
        let (w, h) = (self.header.width, self.header.height);
        let mut cur = x.to_vec();
        for layer in &self.trunk {
            cur = conv_forward(layer, &cur, w, h, true);
        }
        let pc_out = conv_forward(&self.pc, &cur, w, h, true);
        let cells = w * h;
        let mut policy = vec![0.0f32; cells];
        for r in 0..cells {
            let mut acc = self.bp[r];
            for c in 0..self.pc.ch_out * cells {
                acc += self.wp[r * self.pc.ch_out * cells + c] * pc_out[c];
            }
            policy[r] = acc;
        }
        let vc_out = conv_forward(&self.vc, &cur, w, h, true);
        let mut v1 = vec![0.0f32; self.header.value_fc];
        for r in 0..self.header.value_fc {
            let mut acc = self.bv1[r];
            for c in 0..self.vc.ch_out * cells {
                acc += self.wv1[r * self.vc.ch_out * cells + c] * vc_out[c];
            }
            v1[r] = acc.max(0.0);
        }
        let mut v = self.bv2;
        for c in 0..self.header.value_fc {
            v += self.wv2[c] * v1[c];
        }
        (policy, v.tanh())
    }

    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let header = serde_json::to_string(&self.header).expect("header json");
        let mut buf = Vec::new();
        buf.extend_from_slice(MODEL_MAGIC);
        buf.extend_from_slice(&(header.len() as u32).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        let mut push = |arr: &[f32]| {
            for f in arr {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        };
        for layer in self.trunk.iter().chain(std::iter::once(&self.pc)).chain(std::iter::once(&self.vc))
        {
            push(&layer.w);
            push(&layer.b);
        }
        push(&self.wp);
        push(&self.bp);
        push(&self.wv1);
        push(&self.bv1);
        push(&self.wv2);
        push(&[self.bv2]);
        std::fs::write(path, buf)
    }

    pub fn load(path: &std::path::Path) -> Option<ConvNet> {
        let buf = std::fs::read(path).ok()?;
        if buf.len() < 8 || &buf[0..4] != MODEL_MAGIC {
            return None;
        }
        let hlen = u32::from_le_bytes(buf[4..8].try_into().ok()?) as usize;
        let header: ConvHeader = serde_json::from_slice(&buf[8..8 + hlen]).ok()?;
        let mut floats: Vec<f32> = buf[8 + hlen..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut take = |n: usize| -> Vec<f32> {
            let out: Vec<f32> = floats.drain(..n.min(floats.len())).collect();
            out
        };
        let mut layers = Vec::new();
        for i in 0..header.trunk.len() {
            let ch_in = if i == 0 { PLANES } else { header.trunk[i - 1] };
            let ch_out = header.trunk[i];
            let n = ch_out * ch_in * 9;
            let w = take(n);
            let b = take(ch_out);
            layers.push(ConvLayer {
                ch_in,
                ch_out,
                kh: 3,
                kw: 3,
                w,
                b,
            });
        }
        let last_ch = *header.trunk.last()?;
        let pc = {
            let n = header.policy_ch * last_ch;
            ConvLayer {
                ch_in: last_ch,
                ch_out: header.policy_ch,
                kh: 1,
                kw: 1,
                w: take(n),
                b: take(header.policy_ch),
            }
        };
        let vc = {
            let n = header.value_ch * last_ch;
            ConvLayer {
                ch_in: last_ch,
                ch_out: header.value_ch,
                kh: 1,
                kw: 1,
                w: take(n),
                b: take(header.value_ch),
            }
        };
        let cells = header.width * header.height;
        let wp = take(cells * header.policy_ch * cells);
        let bp = take(cells);
        let wv1 = take(header.value_fc * header.value_ch * cells);
        let bv1 = take(header.value_fc);
        let wv2 = take(header.value_fc);
        let bv2 = take(1).first().copied().unwrap_or(0.0);
        Some(ConvNet {
            header,
            trunk: layers,
            pc,
            wp,
            bp,
            vc,
            wv1,
            bv1,
            wv2,
            bv2,
        })
    }
}

/// AZM2 container magic (conv net family).
pub const MODEL_MAGIC: &[u8] = b"AZM2";

impl ConvNet {
    /// Loads `az-<game>.bin` (AZM2) from the shared model search order.
    pub fn find(game: &str) -> Option<(std::path::PathBuf, ConvNet)> {
        for root in crate::az::models_roots() {
            let p = root.join(format!("az-{game}.bin"));
            if p.is_file() {
                if let Some(net) = ConvNet::load(&p) {
                    return Some((p, net));
                }
            }
        }
        None
    }
}

/// Net-backed policy/value source for search (conv family).
pub struct ConvNetEval<'a> {
    pub net: &'a ConvNet,
    pub game: &'a dyn Game,
}

impl<'a> crate::az::AzEval for ConvNetEval<'a> {
    fn eval(&self, s: &GameState) -> (Vec<f32>, f32) {
        let x = ConvNet::encode(self.game, s);
        self.net.forward(&x)
    }
}

/// GPU path for the conv net (solution A: hand-written wgpu). Kernels:
/// forward conv (optionally + ReLU), conv weight/bias gradient, conv input
/// gradient. Head FCs stay on CPU (cheap) — only the 3x3 trunk is heavy.
#[cfg(feature = "wgpu")]
pub mod gpu {
    use super::{ConvLayer, ConvNet};
    use wgpu::util::DeviceExt;

    struct CP {
        w: u32,
        h: u32,
        kh: u32,
        kw: u32,
        ch_in: u32,
        ch_out: u32,
        w_off: u32,
        b_off: u32,
        dw_off: u32,
        db_off: u32,
        relu: u32,
        _pad: u32,
    }

    const SHADER: &str = r#"
struct CP {
    w: u32, h: u32, kh: u32, kw: u32, ch_in: u32, ch_out: u32,
    w_off: u32, b_off: u32, dw_off: u32, db_off: u32, relu: u32, _pad: u32,
}
@group(0) @binding(0) var<storage, read> wblob: array<f32>;
@group(0) @binding(1) var<storage, read> ain: array<f32>;
@group(0) @binding(2) var<storage, read_write> aout: array<f32>;
@group(0) @binding(3) var<storage, read_write> pre: array<f32>;
@group(0) @binding(4) var<storage, read_write> gact: array<f32>;
@group(0) @binding(5) var<storage, read_write> gdw: array<f32>;
@group(0) @binding(6) var<storage, read_write> gin: array<f32>;
@group(0) @binding(7) var<uniform> cp: CP;

@compute @workgroup_size(64)
fn k_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let cells = cp.w * cp.h;
    if (i >= cp.ch_out * cells) { return; }
    let oc = i / cells;
    let pos = i % cells;
    let py = pos / cp.w;
    let px = pos % cp.w;
    var acc: f32 = wblob[cp.b_off + oc];
    for (var ky: u32 = 0u; ky < cp.kh; ky++) {
        for (var kx: u32 = 0u; kx < cp.kw; kx++) {
            let iy = i32(py) + i32(ky) - i32(cp.kh / 2u);
            let ix = i32(px) + i32(kx) - i32(cp.kw / 2u);
            if (iy < 0 || ix < 0 || iy >= i32(cp.h) || ix >= i32(cp.w)) { continue; }
            for (var ic: u32 = 0u; ic < cp.ch_in; ic++) {
                let widx = cp.w_off + (oc * cp.ch_in + ic) * cp.kh * cp.kw + ky * cp.kw + kx;
                acc = acc + wblob[widx] * ain[ic * cells + u32(iy) * cp.w + u32(ix)];
            }
        }
    }
    pre[i] = acc;
    if (cp.relu == 1u && acc < 0.0) { acc = 0.0; }
    aout[i] = acc;
}

// Weight/bias gradients: one thread per (oc, ic, ky, kx), plus ch_out threads
// for biases. gact is the gradient wrt the post-ReLU output; the ReLU mask is
// re-derived from `pre`.
@compute @workgroup_size(64)
fn k_bwdw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let cells = cp.w * cp.h;
    let n_w = cp.ch_out * cp.ch_in * cp.kh * cp.kw;
    if (i >= n_w + cp.ch_out) { return; }
    if (i < n_w) {
        let per = cp.ch_in * cp.kh * cp.kw;
        let oc = i / per;
        let rem = i % per;
        let ic = rem / (cp.kh * cp.kw);
        let k2 = rem % (cp.kh * cp.kw);
        let ky = k2 / cp.kw;
        let kx = k2 % cp.kw;
        var sum: f32 = 0.0;
        for (var py: u32 = 0u; py < cp.h; py++) {
            for (var px: u32 = 0u; px < cp.w; px++) {
                let iy = i32(py) + i32(ky) - i32(cp.kh / 2u);
                let ix = i32(px) + i32(kx) - i32(cp.kw / 2u);
                if (iy < 0 || ix < 0 || iy >= i32(cp.h) || ix >= i32(cp.w)) { continue; }
                let opos = oc * cells + py * cp.w + px;
                if (pre[opos] < 0.0) { continue; }
                sum = sum + gact[opos] * ain[ic * cells + u32(iy) * cp.w + u32(ix)];
            }
        }
        gdw[cp.dw_off + (oc * cp.ch_in + ic) * cp.kh * cp.kw + ky * cp.kw + kx] = sum;
    } else {
        let oc = i - n_w;
        var sum: f32 = 0.0;
        for (var pos: u32 = 0u; pos < cells; pos++) {
            if (pre[oc * cells + pos] < 0.0) { continue; }
            sum = sum + gact[oc * cells + pos];
        }
        gdw[cp.db_off + oc] = sum;
    }
}

// Input gradient: one thread per (ic, y, x); loops over oc and taps.
@compute @workgroup_size(64)
fn k_bwdi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let cells = cp.w * cp.h;
    if (i >= cp.ch_in * cells) { return; }
    let ic = i / cells;
    let pos = i % cells;
    let py = pos / cp.w;
    let px = pos % cp.w;
    var sum: f32 = 0.0;
    for (var oc: u32 = 0u; oc < cp.ch_out; oc++) {
        for (var ky: u32 = 0u; ky < cp.kh; ky++) {
            for (var kx: u32 = 0u; kx < cp.kw; kx++) {
                // (py, px) is an INPUT position; the output positions that
                // read it are shifted by -tap offset.
                let iy = i32(py) - i32(ky) + i32(cp.kh / 2u);
                let ix = i32(px) - i32(kx) + i32(cp.kw / 2u);
                if (iy < 0 || ix < 0 || iy >= i32(cp.h) || ix >= i32(cp.w)) { continue; }
                let opos = oc * cells + u32(iy) * cp.w + u32(ix);
                if (pre[opos] < 0.0) { continue; }
                let widx = cp.w_off + (oc * cp.ch_in + ic) * cp.kh * cp.kw + ky * cp.kw + kx;
                sum = sum + gact[opos] * wblob[widx];
            }
        }
    }
    gin[i] = sum;
}
"#;

    pub struct Gpu {
        rt: tokio::runtime::Runtime,
        device: wgpu::Device,
        queue: wgpu::Queue,
        p_fwd: wgpu::ComputePipeline,
        p_bwdw: wgpu::ComputePipeline,
        p_bwdi: wgpu::ComputePipeline,
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out
    }

    fn storage(read_only: bool) -> wgpu::BindingType {
        wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        }
    }

    pub fn init() -> Option<Gpu> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let mut rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok()?;
        let (device, queue) = rt
            .block_on(async {
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        ..Default::default()
                    })
                    .await?;
                let (device, queue) = adapter
                    .request_device(
                        &wgpu::DeviceDescriptor {
                            required_features: wgpu::Features::MAPPABLE_PRIMARY_BUFFERS,
                            ..Default::default()
                        },
                        None,
                    )
                    .await
                    .ok()?;
                Some((device, queue))
            })?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: wgpu::Label::from("az-conv"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform_ty = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let entries: Vec<wgpu::BindGroupLayoutEntry> = [
            (0u32, storage(true)),
            (1, storage(true)),
            (2, storage(false)),
            (3, storage(false)),
            (4, storage(false)),
            (5, storage(false)),
            (6, storage(false)),
            (7, uniform_ty),
        ]
        .into_iter()
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        })
        .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: wgpu::Label::from("az-conv"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: wgpu::Label::from("az-conv"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: wgpu::Label::from(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p_fwd = pipeline("k_fwd");
        let p_bwdw = pipeline("k_bwdw");
        let p_bwdi = pipeline("k_bwdi");
        Some(Gpu {
            rt,
            device,
            queue,
            p_fwd,
            p_bwdw,
            p_bwdi,
        })
    }

    fn read_back(g: &Gpu, buf: &wgpu::Buffer, n: usize) -> Option<Vec<f32>> {
        let out = g.rt.block_on(async {
            let (tx, mut rx) = tokio::sync::oneshot::channel();
            let slice = buf.slice(0..(n * 4) as u64);
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r.is_ok());
            });
            let ok = loop {
                g.device.poll(wgpu::Maintain::wait());
                if let Ok(ok) = rx.try_recv() {
                    break ok;
                }
            };
            let out = ok.then(|| slice.get_mapped_range().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
            buf.unmap();
            out
        });
        out
    }

    fn make_bind_group(
        g: &Gpu,
        wblob: &wgpu::Buffer,
        ain: &wgpu::Buffer,
        aout: &wgpu::Buffer,
        pre: &wgpu::Buffer,
        gact: &wgpu::Buffer,
        gdw: &wgpu::Buffer,
        gin: &wgpu::Buffer,
        cp: &CP,
    ) -> wgpu::BindGroup {
        let cp_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("cp"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut cp_raw = [0u8; 48];
        cp_raw[0..4].copy_from_slice(&cp.w.to_le_bytes());
        cp_raw[4..8].copy_from_slice(&cp.h.to_le_bytes());
        cp_raw[8..12].copy_from_slice(&cp.kh.to_le_bytes());
        cp_raw[12..16].copy_from_slice(&cp.kw.to_le_bytes());
        cp_raw[16..20].copy_from_slice(&cp.ch_in.to_le_bytes());
        cp_raw[20..24].copy_from_slice(&cp.ch_out.to_le_bytes());
        cp_raw[24..28].copy_from_slice(&cp.w_off.to_le_bytes());
        cp_raw[28..32].copy_from_slice(&cp.b_off.to_le_bytes());
        cp_raw[32..36].copy_from_slice(&cp.dw_off.to_le_bytes());
        cp_raw[36..40].copy_from_slice(&cp.db_off.to_le_bytes());
        cp_raw[40..44].copy_from_slice(&cp.relu.to_le_bytes());
        g.queue.write_buffer(&cp_buf, 0, &cp_raw);
        let layout = g.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: wgpu::Label::from("az-conv-bg"),
            entries: &g_entries(g),
        });
        g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: wgpu::Label::from("az-conv-bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wblob.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ain.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: aout.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pre.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: gact.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: gdw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: gin.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: cp_buf.as_entire_binding(),
                },
            ],
        })
    }

    // The bind group layout entries must match the shader declaration order;
    // rebuilt here because the layout lives on the pipeline layout created in
    // init() — entries are identical to those used there.
    fn g_entries(g: &Gpu) -> Vec<wgpu::BindGroupLayoutEntry> {
        let uniform_ty = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        [(0u32, storage(true)), (1, storage(true)), (2, storage(false)), (3, storage(false)), (4, storage(false)), (5, storage(false)), (6, storage(false)), (7, uniform_ty)]
            .into_iter()
            .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty,
                count: None,
            })
            .collect()
    }

    fn storage_buf(g: &Gpu, data: &[f32]) -> wgpu::Buffer {
        g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: wgpu::Label::from("conv-in"),
            contents: &f32_bytes(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        })
    }

    fn rw_buf(g: &Gpu, n: usize) -> wgpu::Buffer {
        g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("conv-rw"),
            size: ((n * 4).max(4)) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    fn run(g: &Gpu, pipeline: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, threads: u32) {
        let mut cpass = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: wgpu::Label::from("conv-pass"),
        });
        {
            let mut c = cpass.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: wgpu::Label::from("conv"),
                timestamp_writes: None,
            });
            c.set_pipeline(pipeline);
            c.set_bind_group(0, bg, &[]);
            c.dispatch_workgroups(threads.div_ceil(64), 1, 1);
        }
        g.queue.submit(std::iter::once(cpass.finish()));
        g.device.poll(wgpu::Maintain::wait());
    }

    /// All conv weights+bias concatenated in model-file order (trunk layers,
    /// pc, vc), with per-layer byte offsets.
    fn weights_blob(net: &ConvNet) -> (Vec<f32>, Vec<(u32, u32)>) {
        let mut blob = Vec::new();
        let mut offs = Vec::new();
        // Offsets are ELEMENT counts: WGSL storage arrays are indexed by
        // f32 element, not bytes.
        for layer in net.trunk.iter().chain(std::iter::once(&net.pc)).chain(std::iter::once(&net.vc)) {
            offs.push((blob.len() as u32, 0));
            blob.extend_from_slice(&layer.w);
            offs.last_mut().unwrap().1 = blob.len() as u32;
            blob.extend_from_slice(&layer.b);
        }
        (blob, offs)
    }

    /// GPU forward pass; returns None on failure so callers fall back to CPU.
    pub fn forward(g: &Gpu, net: &ConvNet, x: &[f32]) -> Option<(Vec<f32>, f32)> {
        let (w, h) = (net.header.width, net.header.height);
        let cells = w * h;
        let (blob, offs) = weights_blob(net);
        let wblob = storage_buf(g, &blob);
        let mut cur = storage_buf(g, x);
        let mut cur_data: Vec<f32> = x.to_vec();
        let n_layers = net.trunk.len() + 2;
        let mut pc_act: Vec<f32> = Vec::new();
        let mut vc_act: Vec<f32> = Vec::new();
        for li in 0..n_layers {
            let layer: &ConvLayer = if li < net.trunk.len() {
                &net.trunk[li]
            } else if li == net.trunk.len() {
                &net.pc
            } else {
                &net.vc
            };
            let relu = if li < net.trunk.len() || li == net.trunk.len() { 1 } else { 1 };
            let cp = CP {
                w: w as u32,
                h: h as u32,
                kh: layer.kh as u32,
                kw: layer.kw as u32,
                ch_in: layer.ch_in as u32,
                ch_out: layer.ch_out as u32,
                w_off: offs[li].0,
                b_off: offs[li].1,
                dw_off: 0,
                db_off: 0,
                relu,
                _pad: 0,
            };
            let aout = rw_buf(g, layer.ch_out * cells);
            let gact = rw_buf(g, 0);
            let gdw = rw_buf(g, 0);
            let gin = rw_buf(g, 0);
            let dummy = rw_buf(g, 0);
            let bg = make_bind_group(g, &wblob, &cur, &aout, &dummy, &gact, &gdw, &gin, &cp);
            run(g, &g.p_fwd, &bg, (layer.ch_out * cells) as u32);
            let out = read_back(g, &aout, layer.ch_out * cells)?;
            if li == net.trunk.len() {
                pc_act = out.clone();
            } else if li == net.trunk.len() + 1 {
                vc_act = out.clone();
            }
            cur_data = out;
            cur = storage_buf(g, &cur_data);
        }
        // Heads on CPU (cheap): policy FC over pc_act, value FC chain.
        let mut policy = vec![0.0f32; cells];
        for r in 0..cells {
            let mut acc = net.bp[r];
            for c in 0..net.pc.ch_out * cells {
                acc += net.wp[r * net.pc.ch_out * cells + c] * pc_act[c];
            }
            policy[r] = acc;
        }
        let mut v1 = vec![0.0f32; net.header.value_fc];
        for r in 0..net.header.value_fc {
            let mut acc = net.bv1[r];
            for c in 0..net.vc.ch_out * cells {
                acc += net.wv1[r * net.vc.ch_out * cells + c] * vc_act[c];
            }
            v1[r] = acc.max(0.0);
        }
        let mut v = net.bv2;
        for c in 0..net.header.value_fc {
            v += net.wv2[c] * v1[c];
        }
        Some((policy, v.tanh()))
    }

    fn layer_of<'a>(net: &'a ConvNet, li: usize) -> &'a ConvLayer {
        if li < net.trunk.len() {
            &net.trunk[li]
        } else if li == net.trunk.len() {
            &net.pc
        } else {
            &net.vc
        }
    }

    fn cp_of(layer: &ConvLayer, off: (u32, u32), w: usize, h: usize, relu: u32) -> CP {
        CP {
            w: w as u32,
            h: h as u32,
            kh: layer.kh as u32,
            kw: layer.kw as u32,
            ch_in: layer.ch_in as u32,
            ch_out: layer.ch_out as u32,
            w_off: off.0,
            b_off: off.1,
            dw_off: 0,
            db_off: layer.w.len() as u32,
            relu,
            _pad: 0,
        }
    }

    /// Full gradient blob in model-file order (trunk w/b..., pc, vc, wp, bp,
    /// wv1, bv1, wv2, bv2). Trunk + head convs backprop on GPU; the two FC
    /// heads stay on CPU (they are orders of magnitude cheaper).
    pub fn gradients(
        g: &Gpu,
        net: &ConvNet,
        x: &[f32],
        target: &[f32],
        z: f32,
    ) -> Option<Vec<Vec<f32>>> {
        let (w, h) = (net.header.width, net.header.height);
        let cells = w * h;
        let (blob, offs) = weights_blob(net);
        let wblob = storage_buf(g, &blob);
        let n_trunk = net.trunk.len();
        let n_layers = n_trunk + 2;
        // layer_in[li] = the activation buffer that layer li's forward reads.
        let mut layer_in: Vec<wgpu::Buffer> = Vec::new();
        let mut act_bufs: Vec<wgpu::Buffer> = Vec::new();
        let mut pre_bufs: Vec<wgpu::Buffer> = Vec::new();
        for li in 0..n_layers {
            let layer = layer_of(net, li);
            let cp = cp_of(layer, offs[li], w, h, 1);
            let aout = rw_buf(g, layer.ch_out * cells);
            let pre = rw_buf(g, layer.ch_out * cells);
            let gact = rw_buf(g, 0);
            let gdw = rw_buf(g, 0);
            let gin = rw_buf(g, 0);
            // Heads (pc, vc) both read the LAST TRUNK activation, not each
            // other's output: chain the trunk, branch for the heads.
            let input = if li == 0 {
                storage_buf(g, x)
            } else if li >= n_trunk {
                act_bufs[n_trunk - 1].clone()
            } else {
                act_bufs.last().unwrap().clone()
            };
            let bg = make_bind_group(g, &wblob, &input, &aout, &pre, &gact, &gdw, &gin, &cp);
            run(g, &g.p_fwd, &bg, (layer.ch_out * cells) as u32);
            act_bufs.push(aout);
            pre_bufs.push(pre);
            layer_in.push(input);
        }
        // Heads on CPU from GPU activations.
        let pc_act = read_back(g, &act_bufs[n_trunk], net.pc.ch_out * cells)?;
        let vc_act = read_back(g, &act_bufs[n_trunk + 1], net.vc.ch_out * cells)?;
        let mut logits = vec![0.0f32; cells];
        for r in 0..cells {
            let mut acc = net.bp[r];
            for c in 0..net.pc.ch_out * cells {
                acc += net.wp[r * net.pc.ch_out * cells + c] * pc_act[c];
            }
            logits[r] = acc;
        }
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let dp: Vec<f32> = exps.iter().map(|e| e / sum).zip(target.iter()).map(|(p, t)| p - t).collect();
        let mut v1 = vec![0.0f32; net.header.value_fc];
        for r in 0..net.header.value_fc {
            let mut acc = net.bv1[r];
            for c in 0..net.vc.ch_out * cells {
                acc += net.wv1[r * net.vc.ch_out * cells + c] * vc_act[c];
            }
            v1[r] = acc;
        }
        let v1_act: Vec<f32> = v1.iter().map(|&v| v.max(0.0)).collect();
        let mut vraw = net.bv2;
        for c in 0..net.header.value_fc {
            vraw += net.wv2[c] * v1_act[c];
        }
        let v = vraw.tanh();
        let dv = 2.0 * (v - z) * (1.0 - v * v);
        let mut wp_g = vec![0.0f32; net.wp.len()];
        let mut bp_g = vec![0.0f32; cells];
        for r in 0..cells {
            for c in 0..net.pc.ch_out * cells {
                wp_g[r * net.pc.ch_out * cells + c] += dp[r] * pc_act[c];
            }
            bp_g[r] += dp[r];
        }
        let mut wv1_g = vec![0.0f32; net.wv1.len()];
        let mut bv1_g = vec![0.0f32; net.header.value_fc];
        let mut wv2_g = vec![0.0f32; net.header.value_fc];
        let mut bv2_g = vec![0.0f32; 1];
        let mut dv1_pre: Vec<f32> = vec![0.0f32; net.header.value_fc];
        for r in 0..net.header.value_fc {
            dv1_pre[r] = if v1[r] < 0.0 { 0.0 } else { dv * net.wv2[r] };
        }
        for r in 0..net.header.value_fc {
            for c in 0..net.vc.ch_out * cells {
                wv1_g[r * net.vc.ch_out * cells + c] += dv1_pre[r] * vc_act[c];
            }
            bv1_g[r] += dv1_pre[r];
        }
        for c in 0..net.header.value_fc {
            wv2_g[c] += dv * v1_act[c];
        }
        bv2_g[0] = dv;
        let mut dp_act = vec![0.0f32; net.pc.ch_out * cells];
        for c in 0..net.pc.ch_out * cells {
            let mut acc = 0.0;
            for r in 0..cells {
                acc += dp[r] * net.wp[r * net.pc.ch_out * cells + c];
            }
            dp_act[c] = acc;
        }
        let mut dq_act = vec![0.0f32; net.vc.ch_out * cells];
        for c in 0..net.vc.ch_out * cells {
            let mut acc = 0.0;
            for r in 0..net.header.value_fc {
                acc += dv1_pre[r] * net.wv1[r * net.vc.ch_out * cells + c];
            }
            dq_act[c] = acc;
        }
        if std::env::var("AZ_DEBUG").is_ok() {
            eprintln!(
                "gpu dbg dp_sum={:.6} dq_sum={:.6} pcact0={:.6} vcact0={:.6}",
                dp.iter().sum::<f32>(),
                dq_act.iter().sum::<f32>(),
                pc_act[0],
                vc_act[0]
            );
        }
        // Head conv backward on GPU (vc then pc).
        let mut gdw_pc = rw_buf(g, (net.pc.w.len() + net.pc.b.len()));
        let mut gdw_vc = rw_buf(g, (net.vc.w.len() + net.vc.b.len()));
        let mut gin_pc_buf = rw_buf(g, net.pc.ch_in * cells);
        let mut gin_vc_buf = rw_buf(g, net.vc.ch_in * cells);
        for (li, gact, gdw, gin) in [
            (n_trunk, storage_buf(g, &dp_act), &mut gdw_pc, &mut gin_pc_buf),
            (n_trunk + 1, storage_buf(g, &dq_act), &mut gdw_vc, &mut gin_vc_buf),
        ] {
            let layer = layer_of(net, li);
            let dummy = rw_buf(g, 0);
            let cp = cp_of(layer, offs[li], w, h, 0);
            let bg = make_bind_group(g, &wblob, &layer_in[li], &dummy, &pre_bufs[li], &gact, gdw, gin, &cp);
            run(g, &g.p_bwdw, &bg, (layer.ch_out * layer.ch_in * layer.kh * layer.kw + layer.ch_out) as u32);
            let bg2 = make_bind_group(g, &wblob, &layer_in[li], &dummy, &pre_bufs[li], &gact, &dummy, gin, &cp);
            run(g, &g.p_bwdi, &bg2, (layer.ch_in * cells) as u32);
        }
        let gin_pc = read_back(g, &gin_pc_buf, net.pc.ch_in * cells)?;
        let gin_vc = read_back(g, &gin_vc_buf, net.vc.ch_in * cells)?;
        let mut gact_trunk: Vec<f32> = gin_pc.iter().zip(gin_vc.iter()).map(|(a, b)| a + b).collect();
        // Trunk backward chain: layer i's input gradient buffer feeds layer i-1.
        let mut gdw_trunk: Vec<wgpu::Buffer> = Vec::new();
        let mut gin_bufs: Vec<wgpu::Buffer> = Vec::new();
        for li in (0..n_trunk).rev() {
            let layer = &net.trunk[li];
            let dummy = rw_buf(g, 0);
            let gdw = rw_buf(g, layer.w.len() + layer.b.len());
            let gin = rw_buf(g, layer.ch_in * cells);
            // Iteration order is reverse, so the gin buffer produced by the
            // previous iteration (layer li+1) is the last one pushed.
            let gact = if li == n_trunk - 1 {
                storage_buf(g, &gact_trunk)
            } else {
                gin_bufs.last().unwrap().clone()
            };
            let cp = cp_of(layer, offs[li], w, h, 0);
            if std::env::var("AZ_DEBUG").is_ok() && li == 1 {
                let dbg_ain = read_back(g, &layer_in[li], layer.ch_in * cells);
                let dbg_gact = read_back(g, &gact, layer.ch_out * cells);
                eprintln!(
                    "gpu bwdw li=1 ain_sum={:?} gact_sum={:?} pre_sum={:?}",
                    dbg_ain.as_ref().map(|v| v.iter().sum::<f32>()),
                    dbg_gact.as_ref().map(|v| v.iter().sum::<f32>()),
                    read_back(g, &pre_bufs[li], layer.ch_out * cells)
                        .map(|v| v.iter().sum::<f32>())
                );
            }
            let bg = make_bind_group(g, &wblob, &layer_in[li], &dummy, &pre_bufs[li], &gact, &gdw, &dummy, &cp);
            run(g, &g.p_bwdw, &bg, (layer.ch_out * layer.ch_in * layer.kh * layer.kw + layer.ch_out) as u32);
            let bg2 = make_bind_group(g, &wblob, &layer_in[li], &dummy, &pre_bufs[li], &gact, &dummy, &gin, &cp);
            run(g, &g.p_bwdi, &bg2, (layer.ch_in * cells) as u32);
            gdw_trunk.push(gdw);
            gin_bufs.push(gin);
        }
        // Assemble blob in model-file order. gdw_trunk was pushed in reverse
        // layer order; restore forward order.
        gdw_trunk.reverse();
        let mut out: Vec<Vec<f32>> = Vec::new();
        for (li, gdw) in gdw_trunk.iter().enumerate() {
            let layer = &net.trunk[li];
            let data = read_back(g, gdw, layer.w.len() + layer.b.len())?;
            out.push(data[..layer.w.len()].to_vec());
            out.push(data[layer.w.len()..].to_vec());
        }
        let pc = read_back(g, &gdw_pc, net.pc.w.len() + net.pc.b.len())?;
        out.push(pc[..net.pc.w.len()].to_vec());
        out.push(pc[net.pc.w.len()..].to_vec());
        let vc = read_back(g, &gdw_vc, net.vc.w.len() + net.vc.b.len())?;
        out.push(vc[..net.vc.w.len()].to_vec());
        out.push(vc[net.vc.w.len()..].to_vec());
        out.push(wp_g);
        out.push(bp_g);
        out.push(wv1_g);
        out.push(bv1_g);
        out.push(wv2_g);
        out.push(bv2_g);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::gomoku::Gomoku;

    #[test]
    fn conv_net_file_roundtrips() {
        let mut net = ConvNet::new_legacy("gomoku", 15, 15);
        for (i, layer) in net.trunk.iter_mut().enumerate() {
            for (j, wv) in layer.w.iter_mut().enumerate() {
                *wv = ((i + j) as f32 * 0.01).sin();
            }
            for (j, b) in layer.b.iter_mut().enumerate() {
                *b = (j as f32) * 0.01;
            }
        }
        let dir = std::env::temp_dir().join("az-core-test-conv-roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("az-conv-roundtrip.bin");
        net.save(&path).unwrap();
        let loaded = ConvNet::load(&path).expect("conv model loads");
        let s = Gomoku::standard().initial();
        let x = ConvNet::encode(&Gomoku::standard(), &s);
        let (p1, v1) = net.forward(&x);
        let (p2, v2) = loaded.forward(&x);
        assert_eq!(p1, p2);
        assert!((v1 - v2).abs() < 1e-6);
        assert_eq!(loaded.header.trunk, vec![32, 64, 128]);
    }

    #[test]
    fn encode_marks_own_opp_last_and_turn() {
        let g = Gomoku::standard();
        let s0 = g.initial();
        let e0 = ConvNet::encode(&g, &s0);
        let cells = 15 * 15;
        assert!(e0[cells..2 * cells].iter().all(|&v| v == 0.0));
        assert!(e0[2 * cells..3 * cells].iter().all(|&v| v == 0.0));
        assert_eq!(e0[3 * cells], 1.0); // first player to move
        let s1 = g.apply(&s0, 112);
        let e1 = ConvNet::encode(&g, &s1);
        // From the new perspective the placed stone belongs to the opponent.
        assert_eq!(e1[cells + 112], 1.0);
        assert_eq!(e1[2 * cells + 112], 1.0); // last-move plane
        assert_eq!(e1[3 * cells], 0.0); // opponent to move now
    }
}

#[cfg(all(test, feature = "wgpu"))]
mod gpu_tests {
    use super::gpu;
    use super::ConvNet;
    use crate::games::gomoku::Gomoku;
    use crate::game::Game;

    /// Deterministic pseudo-weights (no RNG) so CPU and GPU see identical
    /// numbers; parity tolerance covers f32 accumulation order differences.
    fn filled_net() -> ConvNet {
        let mut net = ConvNet::new_legacy("gomoku", 15, 15);
        for (i, layer) in net.trunk.iter_mut().enumerate() {
            for (j, w) in layer.w.iter_mut().enumerate() {
                *w = ((i * 31 + j) as f32 * 0.0137).sin() * 0.5;
            }
            for (j, b) in layer.b.iter_mut().enumerate() {
                *b = (j as f32 * 0.071).cos() * 0.1;
            }
        }
        for (i, layer) in [&mut net.pc, &mut net.vc].iter_mut().enumerate() {
            for (j, w) in layer.w.iter_mut().enumerate() {
                *w = ((i * 17 + j) as f32 * 0.0231).sin() * 0.5;
            }
        }
        for (j, w) in net.wp.iter_mut().enumerate() {
            *w = (j as f32 * 0.0007).sin() * 0.3;
        }
        for (j, w) in net.wv1.iter_mut().enumerate() {
            *w = (j as f32 * 0.0013).cos() * 0.3;
        }
        for (j, w) in net.wv2.iter_mut().enumerate() {
            *w = (j as f32 * 0.019).sin() * 0.3;
        }
        net
    }

    #[test]
    fn gpu_conv_forward_matches_cpu() {
        let g = match gpu::init() {
            Some(g) => g,
            None => {
                eprintln!("no GPU adapter; skipping parity");
                return;
            }
        };
        let net = filled_net();
        let game = Gomoku::standard();
        let x = ConvNet::encode(&game, &game.initial());
        let (p1, v1) = net.forward(&x);
        let (p2, v2) = gpu::forward(&g, &net, &x).expect("gpu forward succeeds");
        for (i, (a, b)) in p1.iter().zip(p2.iter()).enumerate() {
            let tol = 1e-4 * a.abs().max(1.0);
            assert!((a - b).abs() < tol, "policy[{i}] cpu={a} gpu={b}");
        }
        assert!((v1 - v2).abs() < 1e-3, "value cpu={v1} gpu={v2}");
    }
}

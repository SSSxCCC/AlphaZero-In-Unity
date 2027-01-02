//! Tiny AlphaZero-style policy/value network: inference side.
//!
//! The network is deliberately small (one hidden layer, two linear heads) so
//! that even a phone can evaluate thousands of positions per second. The
//! model file is backend-agnostic plain f32 so the runtime never needs a
//! deep-learning framework: training (crate `az-core`, burn) exports the same
//! layout that [`AzNet::load`] reads back.
//!
//! Model file layout (AZM1): magic `AZM1`, u32 header length, JSON header,
//! then f32 little-endian arrays in order w1, b1, wp, bp, wv, bv.

use std::fs;
use std::path::{Path, PathBuf};

use crate::game::{Game, GameState};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub const MODEL_MAGIC: &[u8; 4] = b"AZM1";

/// Directory holding trained models, injected once at startup (mobile builds
/// copy bundled assets there; desktop can use `$BOARDGAME_MODELS` instead).
static MODELS_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Point the model search at [dir]; later calls are ignored.
pub fn set_models_dir(dir: PathBuf) {
    let _ = MODELS_DIR.set(dir);
}

/// Model directory search order shared by both net families: injected dir,
/// `$BOARDGAME_MODELS`, `./models`, `<exe dir>/models`.
pub fn models_roots() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(dir) = MODELS_DIR.get() {
        roots.push(dir.clone());
    }
    if let Ok(dir) = std::env::var("BOARDGAME_MODELS") {
        roots.push(PathBuf::from(dir));
    }
    roots.push(PathBuf::from("models"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.join("models"));
        }
    }
    roots
}

/// What the file describes; kept in the header so a stale model is rejected
/// instead of silently mis-shaping tensors.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelHeader {
    pub game: String,
    pub width: usize,
    pub height: usize,
    pub hidden: usize,
}

/// Policy/value net: input = 2 planes (stones of the player to move, stones
/// of the opponent) over `width*height`; one ReLU hidden layer; linear policy
/// head over cells and linear value head with tanh.
#[derive(Clone, Debug)]
pub struct AzNet {
    pub header: ModelHeader,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub wp: Vec<f32>,
    pub bp: Vec<f32>,
    pub wv: Vec<f32>,
    pub bv: f32,
}

impl AzNet {
    pub fn input_len(&self) -> usize {
        2 * self.header.width * self.header.height
    }

    /// Two-plane encoding from the perspective of the player to move.
    pub fn encode(game: &dyn Game, s: &GameState) -> Vec<f32> {
        let (w, h) = (game.width(), game.height());
        let mut out = vec![0.0f32; 2 * w * h];
        for (i, &b) in s.board.iter().enumerate() {
            if b == 0 {
                continue;
            }
            if b == s.to_move {
                out[i] = 1.0;
            } else {
                out[w * h + i] = 1.0;
            }
        }
        out
    }

    /// Forward pass on CPU: (policy logits per cell, value in [-1, 1]).
    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, f32) {
        let h = &self.header;
        let hidden = h.hidden;
        let cells = h.width * h.height;
        let mut hid = vec![0.0f32; hidden];
        for r in 0..hidden {
            let mut acc = self.b1[r];
            let base = r * x.len();
            for c in 0..x.len() {
                acc += self.w1[base + c] * x[c];
            }
            hid[r] = acc.max(0.0);
        }
        let mut policy = vec![0.0f32; cells];
        for r in 0..cells {
            let mut acc = self.bp[r];
            let base = r * hidden;
            for c in 0..hidden {
                acc += self.wp[base + c] * hid[c];
            }
            policy[r] = acc;
        }
        let mut v = self.bv;
        for c in 0..hidden {
            v += self.wv[c] * hid[c];
        }
        (policy, v.tanh())
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let header = serde_json::to_string(&self.header).expect("header json");
        let mut buf = Vec::new();
        buf.extend_from_slice(MODEL_MAGIC);
        buf.extend_from_slice(&(header.len() as u32).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        for arr in [
            self.w1.clone(),
            self.b1.clone(),
            self.wp.clone(),
            self.bp.clone(),
            self.wv.clone(),
            vec![self.bv],
        ] {
            for f in arr {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        fs::write(path, buf)
    }

    pub fn load(path: &Path) -> Option<AzNet> {
        let buf = fs::read(path).ok()?;
        if buf.len() < 4 + 4 || &buf[0..4] != MODEL_MAGIC {
            return None;
        }
        let hlen = u32::from_le_bytes(buf[4..8].try_into().ok()?) as usize;
        let header: ModelHeader = serde_json::from_slice(&buf[8..8 + hlen]).ok()?;
        let mut floats: Vec<f32> = buf[8 + hlen..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let take = |floats: &mut Vec<f32>, n: usize| -> Vec<f32> {
            let out: Vec<f32> = floats.drain(..n).collect();
            out
        };
        let hidden = header.hidden;
        let input = 2 * header.width * header.height;
        let cells = header.width * header.height;
        let w1 = take(&mut floats, hidden * input);
        let b1 = take(&mut floats, hidden);
        let wp = take(&mut floats, cells * hidden);
        let bp = take(&mut floats, cells);
        let wv = take(&mut floats, hidden);
        let bv = take(&mut floats, 1).first().copied().unwrap_or(0.0);
        Some(AzNet {
            header,
            w1,
            b1,
            wp,
            bp,
            wv,
            bv,
        })
    }

    /// Where the runtime looks for a trained model: the directory injected
    /// by [`set_models_dir`] (Android: documents dir fed from bundled
    /// assets), then `$BOARDGAME_MODELS`, then `./models`, then
    /// `<exe dir>/models`. First `az-<game>.bin` wins.
    pub fn find(game: &str) -> Option<(PathBuf, AzNet)> {
        for root in models_roots() {
            let p = root.join(format!("az-{game}.bin"));
            if p.is_file() {
                if let Some(net) = AzNet::load(&p) {
                    return Some((p, net));
                }
            }
        }
        None
    }
}

/// Runtime device selection: prefer a GPU when the `wgpu` feature is on and an
/// adapter exists, otherwise fall back to CPU. Only the forward pass is off
/// loaded to the GPU; training lives in `az-core`.
#[cfg(feature = "wgpu")]
pub mod gpu {
    use super::AzNet;
    use wgpu::util::DeviceExt;

    /// Three compute kernels: hidden = relu(W1 x + b1), policy = Wp hid + bp,
    /// value = tanh(wv·hid + bv). All weights live in ONE storage buffer
    /// (adapters cap storage bindings per stage at 8); segment offsets are
    /// derived from the `dims` uniform: [w1|b1|wp|bp|wv|bv].
    const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> hid: array<f32>;
@group(0) @binding(3) var<storage, read_write> pol: array<f32>;
@group(0) @binding(4) var<storage, read_write> val: array<f32>;
@group(0) @binding(5) var<uniform> dims: vec4<u32>;
@group(0) @binding(6) var<storage, read_write> dpol: array<f32>;
@group(0) @binding(7) var<storage, read> tgt: array<f32>;
@group(0) @binding(8) var<storage, read_write> grad: array<f32>;

@compute @workgroup_size(64)
fn k_hid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    let h = dims.x;
    let n_in = dims.y;
    if (k >= h) { return; }
    let ob1 = h * n_in;
    var acc: f32 = w[ob1 + k];
    for (var c: u32 = 0u; c < n_in; c++) {
        acc = acc + w[k * n_in + c] * x[c];
    }
    // store pre-activation; consumers apply relu
    hid[k] = acc;
}

@compute @workgroup_size(64)
fn k_pol(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let h = dims.x;
    let n_in = dims.y;
    let n_out = dims.z;
    if (c >= n_out) { return; }
    let obp = h * n_in + h + n_out * h;
    var acc: f32 = w[obp + c];
    let owp = h * n_in + h;
    for (var k: u32 = 0u; k < h; k++) {
        acc = acc + w[owp + c * h + k] * max(hid[k], 0.0);
    }
    pol[c] = acc;
}

@compute @workgroup_size(1)
fn k_val(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > 0u) { return; }
    let h = dims.x;
    let n_in = dims.y;
    let n_out = dims.z;
    let owv = h * n_in + h + n_out * h + n_out;
    var acc: f32 = w[owv + h];
    for (var k: u32 = 0u; k < h; k++) {
        acc = acc + w[owv + k] * max(hid[k], 0.0);
    }
    val[0] = tanh(acc);
}

// Backward pass for one sample. Loss = cross-entropy(policy, tgt_pol) +
// (val - tgt_val)^2. grad blob layout: [da | dw1 | db1 | dwp | dbp | dwv | dbv].
@compute @workgroup_size(64)
fn k_dp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let n_out = dims.z;
    if (c >= n_out) { return; }
    var sum: f32 = 0.0;
    for (var i: u32 = 0u; i < n_out; i++) {
        sum = sum + exp(pol[i]);
    }
    dpol[c] = exp(pol[c]) / sum - tgt[c];
    if (c == 0u) {
        let t = val[0];
        let da = 2.0 * (t - tgt[n_out]) * (1.0 - t * t);
        grad[0] = da;
        let h = dims.x;
        let n_in = dims.y;
        let n_dbv = h * n_in + h + n_out * h + n_out + h;
        grad[1 + n_dbv] = da; // dbv slot
    }
}

@compute @workgroup_size(64)
fn k_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    let h = dims.x;
    let n_in = dims.y;
    let n_out = dims.z;
    if (k >= h) { return; }
    let da = grad[0];
    let ob1 = h * n_in;
    let owp = ob1 + h;
    let owv = owp + n_out * h + n_out;
    var dpre: f32 = da * w[owv + k];
    for (var c: u32 = 0u; c < n_out; c++) {
        dpre = dpre + dpol[c] * w[owp + c * h + k];
    }
    if (hid[k] < 0.0) { dpre = 0.0; }
    for (var c: u32 = 0u; c < n_in; c++) {
        grad[1 + k * n_in + c] = dpre * x[c];
    }
    grad[1 + ob1 + k] = dpre;
    grad[1 + ob1 + h + n_out * h + n_out + k] = da * max(hid[k], 0.0);
}

@compute @workgroup_size(64)
fn k_gw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let h = dims.x;
    let n_in = dims.y;
    let n_out = dims.z;
    if (c >= n_out) { return; }
    let ob1 = h * n_in;
    grad[1 + ob1 + h + n_out * h + c] = dpol[c];
    for (var k: u32 = 0u; k < h; k++) {
        grad[1 + ob1 + h + c * h + k] = dpol[c] * max(hid[k], 0.0);
    }
}
"#;

    /// Process-wide GPU context: device, queue and the three pipelines.
    pub struct Gpu {
        rt: tokio::runtime::Runtime,
        device: wgpu::Device,
        queue: wgpu::Queue,
        p_hid: wgpu::ComputePipeline,
        p_pol: wgpu::ComputePipeline,
        p_val: wgpu::ComputePipeline,
        p_dp: wgpu::ComputePipeline,
        p_grad: wgpu::ComputePipeline,
        p_gw: wgpu::ComputePipeline,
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

    /// Creates the GPU context; returns None when no adapter/device can be
    /// created so callers fall back to the CPU path.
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
                // MAPPABLE_PRIMARY_BUFFERS lets result buffers carry both
                // STORAGE and MAP_READ (the validation rule otherwise
                // rejects MAP_READ alongside any other usage on downlevel
                // devices; on modern adapters the feature is available).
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
            label: wgpu::Label::from("az-mlp"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        // Bindings: 0 weights blob (read), 1 input (read), 2 hidden (rw),
        // 3 policy (rw), 4 value (rw), 5 dims uniform. Five storage bindings
        // stay under the per-stage storage limit (8).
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
            (5, uniform_ty),
            (6, storage(false)),
            (7, storage(true)),
            (8, storage(false)),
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
            label: wgpu::Label::from("az-mlp"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: wgpu::Label::from("az-mlp"),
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
        let p_hid = pipeline("k_hid");
        let p_pol = pipeline("k_pol");
        let p_val = pipeline("k_val");
        let p_dp = pipeline("k_dp");
        let p_grad = pipeline("k_grad");
        let p_gw = pipeline("k_gw");
        Some(Gpu {
            rt,
            device,
            queue,
            p_hid,
            p_pol,
            p_val,
            p_dp,
            p_grad,
            p_gw,
        })
    }

    /// Runs one forward pass on the GPU. Returns None on any failure (e.g.
    /// device lost) so callers fall back to the CPU path.
    pub fn forward(g: &Gpu, net: &AzNet, x: &[f32]) -> Option<(Vec<f32>, f32)> {
        let hidden = net.header.hidden as u32;
        let input = net.input_len() as u32;
        let cells = (net.wp.len() / net.header.hidden.max(1)) as u32;
        // GPU writes these buffers, CPU maps them for reading: MAP_READ must
        // pair with its opposite copy direction (COPY_DST).
        let rw =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
        let ro = wgpu::BufferUsages::STORAGE;
        let buf = |data: &[f32], usage: wgpu::BufferUsages| -> Option<wgpu::Buffer> {
            Some(g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: wgpu::Label::from("az"),
                contents: &f32_bytes(data),
                usage,
            }))
        };
        // One weights blob keeps storage bindings under the per-stage cap.
        let mut weights: Vec<f32> = Vec::with_capacity(
            net.w1.len() + net.b1.len() + net.wp.len() + net.bp.len() + net.wv.len() + 1,
        );
        weights.extend_from_slice(&net.w1);
        weights.extend_from_slice(&net.b1);
        weights.extend_from_slice(&net.wp);
        weights.extend_from_slice(&net.bp);
        weights.extend_from_slice(&net.wv);
        weights.push(net.bv);
        let w_buf = buf(&weights, ro)?;
        let x_buf = buf(x, ro)?;
        let hid = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("az"),
            size: (hidden as u64) * 4,
            usage: rw,
            mapped_at_creation: false,
        });
        let pol = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("az"),
            size: (cells as u64) * 4,
            usage: rw,
            mapped_at_creation: false,
        });
        let val = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("az"),
            size: 4,
            usage: rw,
            mapped_at_creation: false,
        });
        let dims_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("az"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        g.queue.write_buffer(&dims_buf, 0, &by_le([hidden, input, cells, 0]));
        // Backward-pass scratch buffers; forward ignores their contents.
        let dpol_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("az"),
            size: (cells as u64) * 4,
            usage: rw,
            mapped_at_creation: false,
        });
        let tgt_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("az"),
            size: ((cells as u64) + 1) * 4,
            usage: ro,
            mapped_at_creation: false,
        });
        let grad_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("az"),
            size: grad_len(hidden, input, cells) * 4,
            usage: rw,
            mapped_at_creation: false,
        });
        macro_rules! entry {
            ($b:expr, $buf:expr) => {
                wgpu::BindGroupEntry {
                    binding: $b,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: $buf,
                        offset: 0,
                        size: None,
                    }),
                }
            };
        }
        let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: wgpu::Label::from("az"),
            layout: &g.p_hid.get_bind_group_layout(0),
            entries: &[
                entry!(0, &w_buf),
                entry!(1, &x_buf),
                entry!(2, &hid),
                entry!(3, &pol),
                entry!(4, &val),
                entry!(5, &dims_buf),
                entry!(6, &dpol_buf),
                entry!(7, &tgt_buf),
                entry!(8, &grad_buf),
            ],
        });
        let mut enc = g.device.create_command_encoder(&Default::default());
        {
            let mut c = enc.begin_compute_pass(&Default::default());
            c.set_pipeline(&g.p_hid);
            c.set_bind_group(0, &bg, &[]);
            c.dispatch_workgroups(hidden.div_ceil(64), 1, 1);
            c.set_pipeline(&g.p_pol);
            c.set_bind_group(0, &bg, &[]);
            c.dispatch_workgroups(cells.div_ceil(64), 1, 1);
            c.set_pipeline(&g.p_val);
            c.set_bind_group(0, &bg, &[]);
            c.dispatch_workgroups(1, 1, 1);
        }
        g.queue.submit(Some(enc.finish()));
        // wgpu 24 maps via callback; poll the device until the callback
        // fires, then read the mapped range synchronously.
        let read_f32 = |b: &wgpu::Buffer, n: usize| -> Option<Vec<f32>> {
            let range = 0..(n * 4) as u64;
            let (tx, rx) = std::sync::mpsc::channel();
            b.slice(range.clone()).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            loop {
                g.device.poll(wgpu::Maintain::wait());
                match rx.try_recv() {
                    Ok(Ok(())) => break,
                    Ok(Err(_)) | Err(_) => return None,
                }
            }
            let out: Vec<f32> = b
                .slice(range)
                .get_mapped_range()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            b.unmap();
            Some(out)
        };
        let pol_out = read_f32(&pol, cells as usize)?;
        let val_out = read_f32(&val, 1)?;
        Some((pol_out, val_out[0]))
    }

    /// Length of the gradient blob: [da | dw1 | db1 | dwp | dbp | dwv | dbv].
    pub fn grad_len(hidden: u32, input: u32, cells: u32) -> u64 {
        1 + (hidden as u64) * (input as u64) + hidden as u64
            + (cells as u64) * (hidden as u64) + cells as u64 + hidden as u64 + 1
    }

    /// One-sample backward pass on the GPU: forward pass plus gradient
    /// kernels for cross-entropy (policy) and squared error (value) losses.
    /// Returns the gradient blob matching [`grad_len`].
    pub fn gradients(
        g: &Gpu,
        net: &AzNet,
        x: &[f32],
        tgt_pol: &[f32],
        tgt_val: f32,
    ) -> Option<Vec<f32>> {
        let hidden = net.header.hidden as u32;
        let input = net.input_len() as u32;
        let cells = (net.wp.len() / net.header.hidden.max(1)) as u32;
        let rw =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
        let ro = wgpu::BufferUsages::STORAGE;
        let mut weights: Vec<f32> = Vec::with_capacity(
            net.w1.len() + net.b1.len() + net.wp.len() + net.bp.len() + net.wv.len() + 1,
        );
        weights.extend_from_slice(&net.w1);
        weights.extend_from_slice(&net.b1);
        weights.extend_from_slice(&net.wp);
        weights.extend_from_slice(&net.bp);
        weights.extend_from_slice(&net.wv);
        weights.push(net.bv);
        let w_buf = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: wgpu::Label::from("az"),
                contents: &f32_bytes(&weights),
                usage: ro,
            });
        let x_buf = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: wgpu::Label::from("az"),
                contents: &f32_bytes(x),
                usage: ro,
            });
        let mut tgt: Vec<f32> = tgt_pol.to_vec();
        tgt.push(tgt_val);
        let tgt_buf = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: wgpu::Label::from("az"),
                contents: &f32_bytes(&tgt),
                usage: ro,
            });
        let zero = vec![0.0f32; cells as usize];
        let dpol_buf = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: wgpu::Label::from("az"),
                contents: &f32_bytes(&zero),
                usage: rw,
            });
        let zeros = vec![0.0f32; hidden as usize];
        let hid = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: wgpu::Label::from("az"),
                contents: &f32_bytes(&zeros),
                usage: rw,
            });
        let zcells = vec![0.0f32; cells as usize];
        let pol = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: wgpu::Label::from("az"),
                contents: &f32_bytes(&zcells),
                usage: rw,
            });
        let val = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: wgpu::Label::from("az"),
                contents: &f32_bytes(&[0.0f32; 1]),
                usage: rw,
            });
        let grad = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: wgpu::Label::from("az"),
                contents: &f32_bytes(&vec![0.0f32; grad_len(hidden, input, cells) as usize]),
                usage: rw,
            });
        let dims_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: wgpu::Label::from("az"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        g.queue.write_buffer(&dims_buf, 0, &by_le([hidden, input, cells, 0]));
        macro_rules! entry {
            ($b:expr, $buf:expr) => {
                wgpu::BindGroupEntry {
                    binding: $b,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: $buf,
                        offset: 0,
                        size: None,
                    }),
                }
            };
        }
        let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: wgpu::Label::from("az"),
            layout: &g.p_hid.get_bind_group_layout(0),
            entries: &[
                entry!(0, &w_buf),
                entry!(1, &x_buf),
                entry!(2, &hid),
                entry!(3, &pol),
                entry!(4, &val),
                entry!(5, &dims_buf),
                entry!(6, &dpol_buf),
                entry!(7, &tgt_buf),
                entry!(8, &grad),
            ],
        });
        let mut enc = g.device.create_command_encoder(&Default::default());
        {
            let mut c = enc.begin_compute_pass(&Default::default());
            for (pipe, count) in [
                (&g.p_hid, hidden),
                (&g.p_pol, cells),
                (&g.p_val, 1),
                (&g.p_dp, cells),
                (&g.p_grad, hidden),
                (&g.p_gw, cells),
            ] {
                c.set_pipeline(pipe);
                c.set_bind_group(0, &bg, &[]);
                c.dispatch_workgroups(count.div_ceil(64).max(1), 1, 1);
            }
        }
        g.queue.submit(Some(enc.finish()));
        let range = 0..grad_len(hidden, input, cells) * 4;
        let (tx, rx) = std::sync::mpsc::channel();
        grad.slice(range.clone()).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        loop {
            g.device.poll(wgpu::Maintain::wait());
            match rx.try_recv() {
                Ok(Ok(())) => break,
                Ok(Err(_)) | Err(_) => return None,
            }
        }
        let out: Vec<f32> = grad
            .slice(range)
            .get_mapped_range()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        grad.unmap();
        Some(out)
    }

    fn by_le(v: [u32; 4]) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        for u in v {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out
    }
}

/// GPU context cache: initialised once per process, None when no GPU.
#[cfg(feature = "wgpu")]
static GPU: std::sync::OnceLock<Option<gpu::Gpu>> = std::sync::OnceLock::new();

/// GPU-first inference entry point used by the runtime AI: tries the GPU
/// context once per process and falls back to the CPU path per call when the
/// GPU is unavailable or fails.
pub fn forward_preferring_gpu(net: &AzNet, x: &[f32]) -> (Vec<f32>, f32) {
    #[cfg(feature = "wgpu")]
    {
        let g = GPU.get_or_init(gpu::init);
        if let Some(g) = g {
            if let Some(out) = gpu::forward(g, net, x) {
                return out;
            }
        }
    }
    net.forward(x)
}

/// Policy/value source abstraction so search can be driven by either net
/// family (MLP or legacy-scale conv net).
pub trait AzEval {
    fn eval(&self, s: &GameState) -> (Vec<f32>, f32);
}

/// Net-backed policy/value source for search (MLP family).
pub struct NetEval<'a> {
    pub net: &'a AzNet,
    pub game: &'a dyn Game,
}

impl<'a> AzEval for NetEval<'a> {
    fn eval(&self, s: &GameState) -> (Vec<f32>, f32) {
        let x = AzNet::encode(self.game, s);
        forward_preferring_gpu(self.net, &x)
    }
}

/// PUCT search driven by the net (AlphaZero-style, no rollouts).
pub struct AzConfig {
    pub iterations: u32,
    pub c_puct: f32,
    /// Dirichlet noise at the root during self-play (0 = pure search).
    pub dirichlet_alpha: f32,
    pub dirichlet_eps: f32,
    pub seed: u64,
}

impl Default for AzConfig {
    fn default() -> Self {
        AzConfig {
            iterations: 160,
            c_puct: 1.4,
            dirichlet_alpha: 0.3,
            dirichlet_eps: 0.25,
            seed: 0x2531_0101,
        }
    }
}

pub struct RootMove {
    pub m: u32,
    pub visits: u32,
    /// Mean value from the root player's perspective.
    pub value: f32,
    /// Visit-count share, i.e. the policy target used for training.
    pub policy: f32,
}

#[derive(Clone, Default)]
struct Node {
    visits: u32,
    /// Value sum from the perspective of the player to move AT this node.
    value_sum: f32,
    children: Vec<(u32, f32, Node)>,
}

fn puct_select<'a>(node: &'a Node, c_puct: f32, total: u32) -> Option<&'a (u32, f32, Node)> {
    let mut best: Option<(f32, & (u32, f32, Node))> = None;
    for child in &node.children {
        let q = if child.2.visits > 0 {
            child.2.value_sum / child.2.visits as f32
        } else {
            0.0
        };
        let u = c_puct * child.1 * (total as f32).sqrt() / (1.0 + child.2.visits as f32);
        match best {
            None => best = Some((q + u, child)),
            Some((b, _)) if q + u > b => best = Some((q + u, child)),
            Some(_) => {}
        }
    }
    best.map(|(_, c)| c)
}

/// Run `cfg.iterations` PUCT iterations with net priors/values.
pub fn search(
    game: &dyn Game,
    state: &GameState,
    eval: &dyn AzEval,
    cfg: &AzConfig,
) -> Vec<RootMove> {
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut root = Node::default();
    for _ in 0..cfg.iterations {
        descend(game, state, &mut root, eval, &mut rng, cfg);
    }
    let total: u32 = root.children.iter().map(|c| c.2.visits).sum();
    let mut out: Vec<RootMove> = root
        .children
        .iter()
        .map(|&(m, _, ref c)| RootMove {
            m,
            visits: c.visits,
            value: -c.value_sum / (c.visits.max(1) as f32),
            policy: c.visits as f32 / total.max(1) as f32,
        })
        .collect();
    out.sort_by(|a, b| b.visits.cmp(&a.visits));
    out
}

fn descend(
    game: &dyn Game,
    state: &GameState,
    node: &mut Node,
    eval: &dyn AzEval,
    rng: &mut StdRng,
    cfg: &AzConfig,
) -> f32 {
    if let Some(outcome) = game.is_terminal(state) {
        node.visits += 1;
        return match outcome {
            crate::game::Outcome::Win(p) if p == state.to_move => 1.0,
            crate::game::Outcome::Win(_) => -1.0,
            _ => 0.0,
        };
    }
    if node.children.is_empty() {
        // The visit that triggers expansion counts for this node.
        node.visits += 1;
        let (policy, value) = eval.eval(state);
        let legal = game.legal_moves(state);
        // Gather priors over legal moves; Dirichlet noise for exploration.
        let mut priors: Vec<(u32, f32)> = Vec::with_capacity(legal.len());
        for &m in &legal {
            let p = policy.get(m as usize).copied().unwrap_or(0.0).max(1e-8);
            priors.push((m, p));
        }
        if cfg.dirichlet_alpha > 0.0 {
            let n = priors.len();
            let noise: Vec<f32> = (0..n)
                .map(|_| dirichlet_sample(rng, cfg.dirichlet_alpha))
                .collect();
            let norm: f32 = noise.iter().sum();
            for (i, (_, p)) in priors.iter_mut().enumerate() {
                *p = (1.0 - cfg.dirichlet_eps) * *p + cfg.dirichlet_eps * noise[i] / norm.max(1e-9);
            }
        }
        for (m, p) in priors {
            node.children.push((m, p, Node::default()));
        }
        return value;
    }
    let mut child = puct_select(node, cfg.c_puct, node.visits + 1)
        .expect("node has children")
        .clone();
    node.visits += 1;
    let next = game.apply(state, child.0);
    let v = descend(game, &next, &mut child.2, eval, rng, cfg);
    // child.2 stores values for the mover at the child node; parent sees -v.
    let idx = node
        .children
        .iter()
        .position(|&(m, _, _)| m == child.0)
        .expect("child exists");
    node.children[idx].2.visits = child.2.visits;
    node.children[idx].2.value_sum = child.2.value_sum;
    node.value_sum -= v;
    -v
}

/// Gamma sampler (Marsaglia-Tsang, with the <1 boosting trick) used to build
/// Dirichlet noise.
fn normal(rng: &mut StdRng) -> f32 {
    // Box-Muller; rand 0.9 ships no StandardNormal distribution.
    let u1: f32 = rng.random::<f32>().max(1e-9);
    let u2: f32 = rng.random::<f32>();
    (-(2.0 * u1).ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

fn gamma_sample(rng: &mut StdRng, alpha: f32) -> f32 {
    if alpha < 1.0 {
        let u: f32 = rng.random::<f32>() + 1e-9;
        return gamma_sample(rng, alpha + 1.0) * u.powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x: f32 = normal(rng);
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u: f32 = rng.random::<f32>();
        if u < 1.0 - 0.0331 * x * x * x * x {
            return d * v;
        }
    }
}

fn dirichlet_sample(rng: &mut StdRng, alpha: f32) -> f32 {
    gamma_sample(rng, alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::gomoku::Gomoku;

    #[test]
    fn net_model_file_roundtrips() {
        let g = Gomoku::standard();
        let mut net = AzNet {
            header: ModelHeader {
                game: "gomoku".to_string(),
                width: 15,
                height: 15,
                hidden: 8,
            },
            w1: vec![0.5; 8 * 450],
            b1: vec![0.1; 8],
            wp: vec![0.2; 225 * 8],
            bp: vec![0.0; 225],
            wv: vec![0.3; 8],
            bv: 0.05,
        };
        let dir = std::env::temp_dir().join("az-core-test-roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("az-roundtrip.bin");
        net.save(&path).unwrap();
        let loaded = AzNet::load(&path).expect("model loads");
        let s = g.initial();
        let (p1, v1) = net.forward(&AzNet::encode(&g, &s));
        let (p2, v2) = loaded.forward(&AzNet::encode(&g, &s));
        assert_eq!(p1, p2);
        assert_eq!(v1, v2);
        assert_eq!(loaded.header.hidden, 8);
    }

    #[test]
    fn search_returns_legal_moves_and_stable_order() {
        let g = Gomoku::standard();
        let s = g.initial();
        let net = AzNet {
            header: ModelHeader {
                game: "gomoku".to_string(),
                width: 15,
                height: 15,
                hidden: 8,
            },
            w1: vec![0.0; 8 * 450],
            b1: vec![0.0; 8],
            wp: vec![0.0; 225 * 8],
            bp: vec![0.0; 225],
            wv: vec![0.0; 8],
            bv: 0.0,
        };
        let eval = NetEval { net: &net, game: &g };
        let cfg = AzConfig {
            iterations: 32,
            dirichlet_alpha: 0.0,
            dirichlet_eps: 0.0,
            seed: 7,
            ..Default::default()
        };
        let moves = search(&g, &s, &eval, &cfg);
        assert!(!moves.is_empty());
        let legal = g.legal_moves(&s);
        for m in &moves {
            assert!(legal.contains(&m.m), "move {} must be legal", m.m);
        }
        let total: u32 = moves.iter().map(|m| m.visits).sum();
        // One iteration expands the root without selecting a child; every
        // other iteration visits exactly one root child.
        assert_eq!(total, cfg.iterations - 1);
        let psum: f32 = moves.iter().map(|m| m.policy).sum();
        assert!((psum - 1.0).abs() < 1e-3, "policy shares sum to 1");
    }

    /// CPU forward is the reference; the GPU path must agree within f32
    /// tolerance. Skipped silently when no GPU adapter exists (CI).
    #[cfg(feature = "wgpu")]
    #[test]
    fn gpu_forward_matches_cpu() {
        let mut net = AzNet {
            header: ModelHeader {
                game: "gomoku".to_string(),
                width: 15,
                height: 15,
                hidden: 8,
            },
            w1: vec![0.0; 8 * 450],
            b1: vec![0.0; 8],
            wp: vec![0.0; 225 * 8],
            bp: vec![0.0; 225],
            wv: vec![0.0; 8],
            bv: 0.0,
        };
        for i in 0..net.w1.len() {
            net.w1[i] = ((i % 13) as f32 - 6.0) * 0.013;
        }
        for i in 0..net.wp.len() {
            net.wp[i] = ((i % 7) as f32 - 3.0) * 0.021;
        }
        for i in 0..net.b1.len() {
            net.b1[i] = 0.05;
        }
        net.bv = 0.11;
        let x: Vec<f32> = (0..450).map(|i| ((i % 5) as f32) * 0.2).collect();
        let (cp, cv) = net.forward(&x);
        let Some(g) = gpu::init() else {
            eprintln!("no gpu adapter; parity check skipped");
            return;
        };
        let (gp, gv) = gpu::forward(&g, &net, &x).expect("gpu forward ok");
        assert_eq!(cp.len(), gp.len());
        for (a, b) in cp.iter().zip(&gp) {
            assert!((a - b).abs() < 1e-4, "cpu {a} vs gpu {b}");
        }
        assert!((cv - gv).abs() < 1e-4, "cpu {cv} vs gpu {gv}");
    }

    /// CPU reference backward pass mirroring az-core's sample_grads; the GPU
    /// kernel blob must match within tolerance.
    #[cfg(feature = "wgpu")]
    #[test]
    fn gpu_gradients_match_cpu() {
        let h = 8usize;
        let n_in = 450usize;
        let cells = 225usize;
        let mut net = AzNet {
            header: ModelHeader {
                game: "gomoku".to_string(),
                width: 15,
                height: 15,
                hidden: 8,
            },
            w1: vec![0.0; h * n_in],
            b1: vec![0.0; h],
            wp: vec![0.0; cells * h],
            bp: vec![0.0; cells],
            wv: vec![0.0; h],
            bv: 0.0,
        };
        for i in 0..net.w1.len() {
            net.w1[i] = ((i % 13) as f32 - 6.0) * 0.013;
        }
        for i in 0..net.wp.len() {
            net.wp[i] = ((i % 7) as f32 - 3.0) * 0.021;
        }
        for i in 0..net.b1.len() {
            net.b1[i] = 0.05;
        }
        net.bv = 0.11;
        let x: Vec<f32> = (0..n_in).map(|i| ((i % 5) as f32) * 0.2).collect();
        let tgt_pol: Vec<f32> = (0..cells).map(|i| (i as f32) / (cells as f32)).collect();
        let tgt_val = 0.3f32;

        // CPU reference.
        let mut pre = vec![0.0f32; h];
        for k in 0..h {
            let mut acc = net.b1[k];
            for c in 0..n_in {
                acc += net.w1[k * n_in + c] * x[c];
            }
            pre[k] = acc;
        }
        let hid: Vec<f32> = pre.iter().map(|&v| v.max(0.0)).collect();
        let mut logits = vec![0.0f32; cells];
        for c in 0..cells {
            let mut acc = net.bp[c];
            for k in 0..h {
                acc += net.wp[c * h + k] * hid[k];
            }
            logits[c] = acc;
        }
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let dp: Vec<f32> = exps.iter().map(|e| e / sum).zip(&tgt_pol).map(|(p, t)| p - t).collect();
        let mut acc = net.bv;
        for k in 0..h {
            acc += net.wv[k] * hid[k];
        }
        let val = acc.tanh();
        let da = 2.0 * (val - tgt_val) * (1.0 - val * val);
        let mut ref_blob = vec![da];
        let mut dpre_rows = vec![0.0f32; h];
        for k in 0..h {
            let mut dpre = da * net.wv[k];
            for c in 0..cells {
                dpre += dp[c] * net.wp[c * h + k];
            }
            if pre[k] < 0.0 {
                dpre = 0.0;
            }
            dpre_rows[k] = dpre;
        }
        for k in 0..h {
            for c in 0..n_in {
                ref_blob.push(dpre_rows[k] * x[c]);
            }
        }
        ref_blob.extend(dpre_rows.iter().copied());
        for c in 0..cells {
            for k in 0..h {
                ref_blob.push(dp[c] * hid[k]);
            }
        }
        ref_blob.extend(dp.iter().copied());
        for k in 0..h {
            ref_blob.push(da * hid[k]);
        }
        ref_blob.push(da);

        let Some(g) = gpu::init() else {
            eprintln!("no gpu adapter; gradient parity skipped");
            return;
        };
        let gpu_blob = gpu::gradients(&g, &net, &x, &tgt_pol, tgt_val).expect("gpu grads");
        assert_eq!(gpu_blob.len(), ref_blob.len());
        eprintln!(
            "dbg pre={pre:?} pre1={pre1} dpre1={dpre1} gpu0={g0} gpu452={g452} db1_0={db10} dwp0={dwp0} dbp0={dbp0} dwv0={dwv0} dbv={dbvg}",
            pre = &pre[..4],
            pre1 = pre[1],
            dpre1 = dpre_rows[1],
            g0 = gpu_blob[0],
            g452 = gpu_blob[452],
            db10 = gpu_blob[1 + h * n_in],
            dwp0 = gpu_blob[1 + h * n_in + h],
            dbp0 = gpu_blob[1 + h * n_in + h + cells * h],
            dwv0 = gpu_blob[1 + h * n_in + h + cells * h + cells],
            dbvg = gpu_blob[ref_blob.len() - 1],
        );
        for (i, (a, b)) in gpu_blob.iter().zip(&ref_blob).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "idx {i} cpu {b} vs gpu {a} len {len} hidden {h} cells {cells}",
                len = ref_blob.len(),
                h = h,
                cells = cells
            );
        }
    }
}
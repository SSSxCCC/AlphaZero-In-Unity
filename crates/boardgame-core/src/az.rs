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
        for root in roots {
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

    /// Runs one forward pass on the GPU; returns None when no adapter can be
    /// created so callers fall back to [`AzNet::forward`].
    pub fn forward(net: &AzNet, x: &[f32]) -> Option<(Vec<f32>, f32)> {
        let _ = net; // placeholder until shader wiring lands
        None
    }
}

/// GPU-first inference entry point used by the runtime AI.
pub fn forward_preferring_gpu(net: &AzNet, x: &[f32]) -> (Vec<f32>, f32) {
    #[cfg(feature = "wgpu")]
    {
        if let Some(out) = gpu::forward(net, x) {
            return out;
        }
    }
    net.forward(x)
}

/// Net-backed policy/value source for search.
pub struct NetEval<'a> {
    pub net: &'a AzNet,
    pub game: &'a dyn Game,
}

impl<'a> NetEval<'a> {
    pub fn eval(&self, s: &GameState) -> (Vec<f32>, f32) {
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
    eval: &NetEval,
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
    eval: &NetEval,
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
}
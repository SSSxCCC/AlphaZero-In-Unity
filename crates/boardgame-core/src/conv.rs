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

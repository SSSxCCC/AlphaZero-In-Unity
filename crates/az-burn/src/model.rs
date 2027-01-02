//! The burn version of the legacy AlphaZero conv net.
//!
//! Shape (mirrors [`boardgame_core::conv::ConvNet`] exactly):
//! - input: 4 planes (own stones, opponent stones, last move, turn flag),
//!   `[1, 4, height, width]`
//! - trunk: three 3x3 conv layers (Same padding) with ReLU, channels
//!   4 -> 32 -> 64 -> 128
//! - policy head: 1x1 conv 128 -> 4 + ReLU, flatten, FC -> cells logits
//! - value head: 1x1 conv 128 -> 2 + ReLU, flatten, FC -> 64 + ReLU,
//!   FC -> 1, tanh
//!
//! AZM2 layout notes:
//! - Conv weights are stored `[ch_out][ch_in][kh][kw]` row-major, which is
//!   exactly burn's `Conv2d` weight shape, so no transpose is needed.
//! - The legacy `conv_forward` uses same padding with the kernel center at
//!   `k / 2` (`iy = py + ky - kh / 2`); for odd kernels (3x3) that equals
//!   burn's `PaddingConfig2d::Same`. 1x1 convs are unaffected.
//! - FC weights (`wp`, `wv1`) are stored `[d_out][d_in]`, while burn's
//!   default Row-layout `Linear` keeps `[d_in, d_output]` in memory, so a
//!   transpose is applied on export/import.
//! - The final value FC (64 -> 1) transpose of `[64, 1]` is `[1, 64]`, whose
//!   row-major flatten matches the AZM2 `wv2` order directly.

use boardgame_core::conv::{ConvHeader, ConvLayer, ConvNet, PLANES};
use burn::module::{Ignored, Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig2d};
use burn::prelude::*;
use burn::tensor::activation::relu;
use burn::tensor::Tensor;

/// Legacy-shape AlphaZero conv net as burn modules.
///
/// Bounded on [`Backend`] (the standard burn pattern): the `Module` derive
/// generates the `AutodiffModule<B>` impl for `B: AutodiffBackend`, whose
/// `InnerModule = AzConvNet<B::InnerBackend>` is valid because
/// `AutodiffBackend::InnerBackend: Backend`. The same net type therefore
/// serves training (autograd + Adam) and inference.
#[derive(Module, Debug)]
pub struct AzConvNet<B: Backend> {
    /// Trunk 3x3 conv, 4 -> 32, Same padding.
    pub trunk1: Conv2d<B>,
    /// Trunk 3x3 conv, 32 -> 64, Same padding.
    pub trunk2: Conv2d<B>,
    /// Trunk 3x3 conv, 64 -> 128, Same padding.
    pub trunk3: Conv2d<B>,
    /// Policy head 1x1 conv, 128 -> 4.
    pub policy_conv: Conv2d<B>,
    /// Value head 1x1 conv, 128 -> 2.
    pub value_conv: Conv2d<B>,
    /// Policy FC over cells (Row layout: `[4 * cells, cells]`).
    pub policy_fc: Linear<B>,
    /// Value FC 1 (Row layout: `[2 * cells, 64]`).
    pub value_fc1: Linear<B>,
    /// Value FC 2 (Row layout: `[64, 1]`).
    pub value_fc2: Linear<B>,
}

impl<B: Backend> AzConvNet<B> {
    /// Build the legacy-shaped net with default (Kaiming) initialization.
    pub fn new_legacy(device: &B::Device, width: usize, height: usize) -> Self {
        let cells = width * height;
        let conv3 = |cin: usize, cout: usize| {
            Conv2dConfig::new([cin, cout], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init::<B>(device)
        };
        let conv1 = |cin: usize, cout: usize| {
            Conv2dConfig::new([cin, cout], [1, 1]).init::<B>(device)
        };
        Self {
            trunk1: conv3(PLANES, 32),
            trunk2: conv3(32, 64),
            trunk3: conv3(64, 128),
            policy_conv: conv1(128, 4),
            value_conv: conv1(128, 2),
            policy_fc: LinearConfig::new(4 * cells, cells).init::<B>(device),
            value_fc1: LinearConfig::new(2 * cells, 64).init::<B>(device),
            value_fc2: LinearConfig::new(64, 1).init::<B>(device),
        }
    }

    /// Forward returning (policy logits `[1, cells]`, value pre-tanh `[1, 1]`).
    /// Autograd-visible: use this for training losses.
    pub fn forward_parts(&self, input: Tensor<B, 4>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let x = relu(self.trunk1.forward(input));
        let x = relu(self.trunk2.forward(x));
        let x = relu(self.trunk3.forward(x));
        let pc_out = relu(self.policy_conv.forward(x.clone()));
        let vc_out = relu(self.value_conv.forward(x));
        let policy = self.policy_fc.forward(pc_out.flatten::<2>(1, 3));
        let hidden = relu(self.value_fc1.forward(vc_out.flatten::<2>(1, 3)));
        let value = self.value_fc2.forward(hidden);
        (policy, value)
    }

    /// Inference through the burn executor: (policy logits per cell, value in
    /// [-1, 1]), matching [`ConvNet::forward`] on the same weights.
    pub fn forward(&self, x: &[f32], width: usize, height: usize) -> (Vec<f32>, f32) {
        let device = self.devices().into_iter().next().expect("net has no device");
        let input = Tensor::<B, 4>::from_data(
            TensorData::new(x.to_vec(), [1, PLANES, height, width]),
            &device,
        );
        let (policy, value) = self.forward_parts(input);
        let policy_vec: Vec<f32> = policy.into_data().to_vec::<f32>().expect("policy data");
        let value_vec: Vec<f32> = value.into_data().to_vec::<f32>().expect("value data");
        (policy_vec, value_vec[0].tanh())
    }

    /// Export to a legacy [`ConvNet`] (fill a ConvNet struct for AZM2 save).
    pub fn to_conv_net(&self, game: &str, width: usize, height: usize) -> ConvNet {
        let conv_layer = |c: &Conv2d<B>| -> ConvLayer {
            let dims = c.weight.val().dims();
            let w = c.weight.val().into_data().to_vec::<f32>().expect("conv weight");
            let b = match &c.bias {
                Some(p) => p.val().into_data().to_vec::<f32>().expect("conv bias"),
                None => vec![0.0; dims[0]],
            };
            ConvLayer {
                ch_in: dims[1],
                ch_out: dims[0],
                kh: dims[2],
                kw: dims[3],
                w,
                b,
            }
        };
        // Row-layout Linear weight is [d_in, d_out]; AZM2 stores [d_out][d_in].
        let linear = |l: &Linear<B>| -> (Vec<f32>, Vec<f32>) {
            let d_out = l.weight.val().dims()[1];
            let w = l.weight.val().transpose().into_data().to_vec::<f32>().expect("lin weight");
            let b = match &l.bias {
                Some(p) => p.val().into_data().to_vec::<f32>().expect("lin bias"),
                None => vec![0.0; d_out],
            };
            (w, b)
        };
        let trunk = vec![
            conv_layer(&self.trunk1),
            conv_layer(&self.trunk2),
            conv_layer(&self.trunk3),
        ];
        let pc = conv_layer(&self.policy_conv);
        let vc = conv_layer(&self.value_conv);
        let (wp, bp) = linear(&self.policy_fc);
        let (wv1, bv1) = linear(&self.value_fc1);
        let (wv2, bv2) = linear(&self.value_fc2);
        let trunk_ch: Vec<usize> = trunk.iter().map(|l| l.ch_out).collect();
        let value_fc = self.value_fc1.weight.val().dims()[1];
        ConvNet {
            header: ConvHeader {
                game: game.to_string(),
                width,
                height,
                trunk: trunk_ch,
                policy_ch: pc.ch_out,
                value_ch: vc.ch_out,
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
            bv2: bv2.first().copied().unwrap_or(0.0),
        }
    }

    /// Import from a legacy [`ConvNet`] (e.g. after [`ConvNet::load`]).
    pub fn from_conv_net(conv: &ConvNet, device: &B::Device) -> Self {
        let conv2d = |layer: &ConvLayer, padding: PaddingConfig2d| -> Conv2d<B> {
            let w = Tensor::<B, 4>::from_data(
                TensorData::new(layer.w.clone(), [layer.ch_out, layer.ch_in, layer.kh, layer.kw]),
                device,
            );
            let b = Tensor::<B, 1>::from_data(TensorData::new(layer.b.clone(), [layer.ch_out]), device);
            Conv2d {
                weight: Param::from_tensor(w),
                bias: Some(Param::from_tensor(b)),
                stride: [1, 1],
                kernel_size: [layer.kh, layer.kw],
                dilation: [1, 1],
                groups: 1,
                padding: Ignored(padding),
            }
        };
        // AZM2 FC weight [d_out][d_in] -> Row-layout weight [d_in, d_out].
        let linear = |w: &[f32], d_in: usize, d_out: usize, b: &[f32]| -> Linear<B> {
            let wt = Tensor::<B, 2>::from_data(TensorData::new(w.to_vec(), [d_out, d_in]), device)
                .transpose();
            let bt = Tensor::<B, 1>::from_data(TensorData::new(b.to_vec(), [d_out]), device);
            Linear {
                weight: Param::from_tensor(wt),
                bias: Some(Param::from_tensor(bt)),
            }
        };
        let cells = conv.header.width * conv.header.height;
        Self {
            trunk1: conv2d(&conv.trunk[0], PaddingConfig2d::Same),
            trunk2: conv2d(&conv.trunk[1], PaddingConfig2d::Same),
            trunk3: conv2d(&conv.trunk[2], PaddingConfig2d::Same),
            policy_conv: conv2d(&conv.pc, PaddingConfig2d::Valid),
            value_conv: conv2d(&conv.vc, PaddingConfig2d::Valid),
            policy_fc: linear(&conv.wp, conv.header.policy_ch * cells, cells, &conv.bp),
            value_fc1: linear(&conv.wv1, conv.header.value_ch * cells, conv.header.value_fc, &conv.bv1),
            value_fc2: linear(&conv.wv2, conv.header.value_fc, 1, &[conv.bv2]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{select, BackendKind, CpuBackend, DevicePref, GpuBackend};
    use burn::tensor::backend::Backend;

    fn deterministic_input(cells: usize) -> Vec<f32> {
        (0..4 * cells)
            .map(|i| ((i as f32) * 0.6180339887).fract() * 2.0 - 1.0)
            .collect()
    }

    /// Fill every weight/bias with a deterministic pattern (mirrors the
    /// conv.rs test style: `((i + j) as f32 * 0.01).sin()`), scaled by
    /// `scale`.
    fn fill_convnet(net: &mut ConvNet, scale: f32) {
        let mut i = 0usize;
        let mut next = || {
            i += 1;
            ((i as f32) * 0.01).sin() * scale
        };
        for layer in net.trunk.iter_mut() {
            for w in layer.w.iter_mut() {
                *w = next();
            }
            for b in layer.b.iter_mut() {
                *b = next();
            }
        }
        for w in net.pc.w.iter_mut() {
            *w = next();
        }
        for b in net.pc.b.iter_mut() {
            *b = next();
        }
        for w in net.wp.iter_mut() {
            *w = next();
        }
        for b in net.bp.iter_mut() {
            *b = next();
        }
        for w in net.vc.w.iter_mut() {
            *w = next();
        }
        for b in net.vc.b.iter_mut() {
            *b = next();
        }
        for w in net.wv1.iter_mut() {
            *w = next();
        }
        for b in net.bv1.iter_mut() {
            *b = next();
        }
        for w in net.wv2.iter_mut() {
            *w = next();
        }
        net.bv2 = next();
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Parity: burn forward vs ConvNet::forward on the same weights (CPU).
    #[test]
    fn parity_with_convnet_forward_cpu() {
        // Realistic weight scale (comparable to Kaiming init): absolute 1e-3.
        let mut conv = ConvNet::new_legacy("gomoku", 15, 15);
        fill_convnet(&mut conv, 0.05);
        let device = <CpuBackend as Backend>::Device::default();
        let net = AzConvNet::<CpuBackend>::from_conv_net(&conv, &device);
        let x = deterministic_input(225);
        let (p_ref, v_ref) = conv.forward(&x);
        let (p_burn, v_burn) = net.forward(&x, 15, 15);
        assert_eq!(p_burn.len(), p_ref.len());
        let dp = max_abs_diff(&p_burn, &p_ref);
        let dv = (v_burn - v_ref).abs();
        let max_logit = p_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "parity scale=0.05: max |logit| {max_logit:.3}, policy diff {dp:.3e}, value diff {dv:.3e}"
        );
        assert!(dp < 1e-3, "policy mismatch: max diff {dp}");
        assert!(dv < 1e-3, "value mismatch: burn {v_burn} vs ref {v_ref}");

        // Large weights (|w| <= 0.5) push logits into the thousands, where
        // only relative parity (f32 accumulation order) can be expected.
        let mut conv2 = ConvNet::new_legacy("gomoku", 15, 15);
        fill_convnet(&mut conv2, 0.5);
        let net2 = AzConvNet::<CpuBackend>::from_conv_net(&conv2, &device);
        let (q_ref, w_ref) = conv2.forward(&x);
        let (q_burn, w_burn) = net2.forward(&x, 15, 15);
        let dq = max_abs_diff(&q_burn, &q_ref);
        let max_q = q_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "parity scale=0.5: max |logit| {max_q:.1}, policy diff {dq:.3e}, value diff {:.3e}",
            (w_burn - w_ref).abs()
        );
        assert!(
            dq < 1e-4 * max_q.max(1.0),
            "large-weight policy mismatch: {dq} vs max |logit| {max_q}"
        );
        assert!(
            (w_burn - w_ref).abs() < 1e-3,
            "large-weight value mismatch: {w_burn} vs {w_ref}"
        );
    }

    /// Round trip: burn net -> AZM2 -> ConvNet::load -> forward parity.
    #[test]
    fn round_trip_burn_to_azm2_to_load() {
        let dir = std::env::temp_dir().join("az-burn-roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("az-roundtrip.bin");
        let device = <CpuBackend as Backend>::Device::default();
        let net = AzConvNet::<CpuBackend>::new_legacy(&device, 15, 15);
        let conv = net.to_conv_net("gomoku", 15, 15);
        assert_eq!(conv.header.trunk, vec![32, 64, 128]);
        assert_eq!(conv.header.policy_ch, 4);
        assert_eq!(conv.header.value_ch, 2);
        assert_eq!(conv.header.value_fc, 64);
        assert_eq!(conv.wp.len(), 225 * 4 * 225);
        conv.save(&path).unwrap();

        let loaded = ConvNet::load(&path).expect("AZM2 load failed");
        assert_eq!(loaded.header.width, 15);
        assert_eq!(loaded.header.height, 15);
        assert_eq!(loaded.header.trunk, vec![32, 64, 128]);

        // Re-import into burn and compare all three forwards.
        let net2 = AzConvNet::<CpuBackend>::from_conv_net(&loaded, &device);
        let x = deterministic_input(225);
        let (p1, v1) = net.forward(&x, 15, 15);
        let (p2, v2) = loaded.forward(&x);
        let (p3, v3) = net2.forward(&x, 15, 15);
        assert!(max_abs_diff(&p1, &p2) < 1e-3, "exported vs loaded policy");
        assert!(max_abs_diff(&p1, &p3) < 1e-3, "reimported policy");
        assert!((v1 - v2).abs() < 1e-3, "exported vs loaded value");
        assert!((v1 - v3).abs() < 1e-3, "reimported value");
    }

    /// Parity on the GPU backend when one is available (skipped otherwise).
    #[test]
    fn parity_gpu_if_available() {
        if crate::backend::gpu_adapter_count() == 0 {
            eprintln!("no gpu adapter; skipping gpu parity test");
            return;
        }
        let (kind, desc) = select(DevicePref::Gpu);
        if kind != BackendKind::Gpu {
            eprintln!("gpu init failed ({desc}); skipping gpu parity test");
            return;
        }
        println!("gpu parity running on: {desc}");
        let device = <GpuBackend as Backend>::Device::default();
        let x = deterministic_input(64);

        // Realistic weight scale: absolute 1e-3.
        let mut conv = ConvNet::new_legacy("gomoku", 8, 8);
        fill_convnet(&mut conv, 0.05);
        let net = AzConvNet::<GpuBackend>::from_conv_net(&conv, &device);
        let (p_ref, v_ref) = conv.forward(&x);
        let (p_burn, v_burn) = net.forward(&x, 8, 8);
        let dp = max_abs_diff(&p_burn, &p_ref);
        let dv = (v_burn - v_ref).abs();
        println!("gpu parity scale=0.05: policy diff {dp:.3e}, value diff {dv:.3e}");
        assert!(dp < 1e-3, "gpu policy mismatch: max diff {dp}");
        assert!(dv < 1e-3, "gpu value mismatch: burn {v_burn} vs ref {v_ref}");

        // Large weights: relative parity only (f32 accumulation order).
        let mut conv2 = ConvNet::new_legacy("gomoku", 8, 8);
        fill_convnet(&mut conv2, 0.5);
        let net2 = AzConvNet::<GpuBackend>::from_conv_net(&conv2, &device);
        let (q_ref, w_ref) = conv2.forward(&x);
        let (q_burn, w_burn) = net2.forward(&x, 8, 8);
        let dq = max_abs_diff(&q_burn, &q_ref);
        let max_q = q_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "gpu parity scale=0.5: max |logit| {max_q:.1}, policy diff {dq:.3e}, value diff {:.3e}",
            (w_burn - w_ref).abs()
        );
        assert!(
            dq < 1e-3 * max_q.max(1.0),
            "gpu large-weight policy mismatch: {dq} vs max |logit| {max_q}"
        );
        assert!(
            (w_burn - w_ref).abs() < 1e-3,
            "gpu large-weight value mismatch: {w_burn} vs {w_ref}"
        );
    }
}
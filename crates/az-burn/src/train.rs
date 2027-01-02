//! Training loop: one burn autograd step per replay sample with Adam.
//!
//! Loss per sample (batch size 1):
//! - policy: cross entropy `-sum(target * log_softmax(logits, dim=1))`
//! - value: squared error `(value - z)^2`
//!
//! burn 0.22 runtime-Device design: autodiff is a device decorator, so the
//! net is created on an `autodiff` device where its parameters track
//! gradients. Each step: `Tensor::backward` returns `Gradients`,
//! [`GradientsParams::from_grads`] extracts per-parameter gradients, and the
//! [`ModuleOptimizer`] built by `AdamConfig::new().init()` applies Adam.

use crate::model::AzConvNet;
use crate::replay::ReplaySample;
use boardgame_core::conv::PLANES;
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;

/// Training configuration.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    /// Number of training steps (one replay sample per step, cycling).
    pub steps: usize,
    /// Adam learning rate.
    pub lr: f64,
    /// RNG seed for the device.
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 20,
            lr: 0.003,
            seed: 7,
        }
    }
}

/// Train over replay samples; returns the updated net and the per-step losses.
///
/// `device` must have autodiff enabled (`device.autodiff()`), so that the
/// net's parameters track gradients during the forward pass.
pub fn train(
    mut net: AzConvNet,
    device: &Device,
    samples: &[ReplaySample],
    width: usize,
    height: usize,
    cfg: &TrainConfig,
) -> (AzConvNet, Vec<f32>) {
    assert!(!samples.is_empty(), "no replay samples provided");
    device.seed(cfg.seed);
    let mut adam = AdamConfig::new().init();
    let mut losses = Vec::with_capacity(cfg.steps);
    let cells = width * height;

    for step in 0..cfg.steps {
        let sample = &samples[step % samples.len()];
        let input = Tensor::<4>::from_data(
            TensorData::new(sample.input.clone(), [1, PLANES, height, width]),
            device,
        );
        let (logits, value) = net.forward_parts(input);
        let log_probs = log_softmax(logits, 1);
        let target = Tensor::<2>::from_data(
            TensorData::new(sample.policy_target.clone(), [1, cells]),
            device,
        );
        let policy_loss = (target * log_probs).sum().neg();
        let z = Tensor::<2>::from_data(TensorData::new(vec![sample.value], [1, 1]), device);
        let diff = value - z;
        let value_loss = (diff.clone() * diff).sum();
        let loss = policy_loss + value_loss;

        let loss_val = loss.clone().detach().into_data().try_to_vec::<f32>().expect("loss value")[0];
        let grads = loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &net);
        net = adam.step(cfg.lr, net, grads_params);
        losses.push(loss_val);
    }
    (net, losses)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smoke training on CPU with a shared target: the loss must decrease
    /// and the net must still forward afterwards.
    #[test]
    fn training_smoke_cpu() {
        let device = Device::flex().autodiff();
        device.seed(1);
        let net = AzConvNet::new_legacy(&device, 5, 5);
        let samples = crate::replay::shared_target(5, 5, 6, 7, 0.5, 42);
        let cfg = TrainConfig {
            steps: 40,
            lr: 0.1,
            seed: 1,
        };
        let (net, losses) = train(net, &device, &samples, 5, 5, &cfg);
        assert_eq!(losses.len(), 40);
        assert!(
            losses.iter().all(|l| l.is_finite()),
            "non-finite loss: {losses:?}"
        );
        let early = losses[0..3].iter().sum::<f32>() / 3.0;
        let late = losses[37..40].iter().sum::<f32>() / 3.0;
        assert!(
            late < early,
            "loss did not decrease: early {early:.4} -> late {late:.4}"
        );
        // Net still forwards after training.
        let x = vec![0.0; 4 * 25];
        let (p, v) = net.forward(&x, 5, 5);
        assert_eq!(p.len(), 25);
        assert!(v.abs() <= 1.0, "value out of range: {v}");
    }
}
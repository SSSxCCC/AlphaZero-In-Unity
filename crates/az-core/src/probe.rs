//! Burn API probe: verify backend/executor and autograd paths for burn 0.17.
#![cfg(feature = "train")]
use burn::module::Module;
use burn::nn::Linear;
use burn::nn::LinearConfig;
use burn::prelude::*;
use burn::tensor::activation::relu;

pub type Cpu = burn::backend::Autodiff<burn::backend::NdArray>;
#[cfg(feature = "train-gpu")]
pub type Gpu = burn::backend::Wgpu;

#[derive(Module, Debug)]
pub struct Tiny<B: Backend> {
    lin: Linear<B>,
}

impl<B: Backend> Tiny<B> {
    pub fn new(hidden: usize) -> Self {
        Tiny {
            lin: LinearConfig::new(4, hidden).init(&B::Device::default()),
        }
    }
    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        relu(self.lin.forward(x))
    }
}

/// Checks that gradients flow (autodiff backend) and the optimizer applies.
pub fn grad_probe<B: burn::tensor::backend::AutodiffBackend>(net: &Tiny<B>) -> Tiny<B> {
    use burn::optim::{AdamConfig, GradientsParams, Optimizer};
    let mut optim = AdamConfig::new().init();
    let out = net.forward(Tensor::<B, 2>::zeros([2, 4], &B::Device::default()));
    let loss = out.mean();
    let grads = loss.backward();
    let grads = GradientsParams::from_grads(grads, net);
    optim.step(0.01, net.clone(), grads)
}
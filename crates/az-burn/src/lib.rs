//! az-burn: training the legacy-scale convolutional AlphaZero net with burn.
//!
//! The network mirrors [`boardgame_core::conv::ConvNet`] exactly (4-plane
//! input, 3x3 trunk convs 32/64/128 with ReLU, 1x1 policy/value head convs,
//! FC heads) and converts to/from the same AZM2 container format, so the
//! runtime loads trained nets unchanged.
//!
//! burn 0.22 runtime-Device design: models are plain structs deriving
//! `Module` with no backend generic parameter; the backend is a runtime
//! `burn::tensor::Device`. Backends: prefer WGPU (Vulkan on Windows), fall
//! back to the Flex CPU backend (pure-Rust; NdArray is deprecated). Training
//! devices are wrapped with `device.autodiff()`; inference runs on the same
//! device without autodiff.

pub mod backend;
pub mod model;
pub mod replay;
pub mod train;

pub use model::AzConvNet;
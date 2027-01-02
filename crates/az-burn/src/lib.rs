//! az-burn: training the legacy-scale convolutional AlphaZero net with burn.
//!
//! The network mirrors [`boardgame_core::conv::ConvNet`] exactly (4-plane
//! input, 3x3 trunk convs 32/64/128 with ReLU, 1x1 policy/value head convs,
//! FC heads) and converts to/from the same AZM2 container format, so the
//! runtime loads trained nets unchanged.
//!
//! Backends: prefer WGPU (via cubecl, Vulkan on Windows), fall back to the
//! CPU NdArray backend. Both are wrapped in `burn::backend::Autodiff` for
//! training; inference runs through the same executor.

pub mod backend;
pub mod model;
pub mod replay;
pub mod train;

pub use model::AzConvNet;
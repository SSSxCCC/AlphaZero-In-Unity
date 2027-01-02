//! az-core: pure-Rust AlphaZero training workflow.
//!
//! Everything is hand-rolled f32 (no deep-learning framework): the net is
//! tiny on purpose, so manual Adam is cheap and the crate builds anywhere the
//! runtime builds. [`boardgame_core::az`] owns the inference-side net and the
//! model file format; this crate trains and exports models for it.
//!
//! Pipeline: self-play (PUCT + Dirichlet noise) -> replay buffer -> minibatch
//! training -> holdout evaluation against the current best -> keep the best
//! checkpoint, stop early when evaluation stalls (overfit guard), and export
//! the best net to `models/az-<game>.bin` for the runtime.

pub mod train;
pub mod conv_train;
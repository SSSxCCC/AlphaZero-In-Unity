//! boardgame-core: single source of truth for all board game rules and AI.
//!
//! The same code is used by:
//! - training (self-play data generation, later NN training)
//! - the runtime AI behind the Flutter UI (via flutter_rust_bridge)
//! - replay logs / network anti-cheat (state hashes)
//!
//! Every game implements [`crate::game::Game`].

pub mod alphabeta;
pub mod game;
pub mod games;
pub mod mcts;
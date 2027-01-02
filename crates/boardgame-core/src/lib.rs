//! boardgame-core: single source of truth for all board game rules and AI.
//!
//! The same code is used by:
//! - training (self-play data generation, later NN training)
//! - the runtime AI behind the Flutter UI (via flutter_rust_bridge)
//! - replay logs / network anti-cheat (state hashes)
//!
//! Every game implements [`crate::game::Game`].

mod frb_generated; /* AUTO INJECTED BY flutter_rust_bridge. */

pub mod ai;
pub mod alphabeta;
pub mod az;
pub mod api;
pub mod conv;
pub mod game;
pub mod games;
pub mod mcts;
pub mod net;
//! LAN multiplayer, owned by the Rust core so the same logic serves the
//! Flutter client today and a headless server tomorrow.
//!
//! * [`protocol`] — wire messages (newline-delimited JSON).
//! * [`room`] — discovery (UDP multicast), TCP star topology, host election,
//!   reconnect and event queue.
//! * [`game`] — network game session: applies remote moves to the Rust core
//!   and ships local moves on the wire.

pub mod game;
pub mod protocol;
pub mod room;
//! Core game abstractions shared by rules, AI, training and the UI bridge.

pub type Player = u8;

/// Piece code for an empty cell.
pub const EMPTY: u8 = 0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameState {
    /// One byte per cell, row-major. `EMPTY` or player ids.
    pub board: Vec<u8>,
    /// Player to move next.
    pub to_move: Player,
    /// Move history (cell indices). Used for replay logs and networking.
    pub history: Vec<u32>,
}

impl GameState {
    pub fn new(board: Vec<u8>, to_move: Player) -> Self {
        Self {
            board,
            to_move,
            history: Vec::new(),
        }
    }
}

/// Result of a finished game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Win(Player),
    Draw,
}

/// The contract every board game must fulfill.
pub trait Game: Send + Sync {
    fn name(&self) -> &'static str;
    /// Board width in cells.
    fn width(&self) -> usize;
    /// Board height in cells.
    fn height(&self) -> usize;
    /// True when moves are column indices (gravity games like Connect4);
    /// false means cell indices row-major `r * width + c`.
    fn column_moves(&self) -> bool {
        false
    }
    fn initial(&self) -> GameState;
    /// `None` while the game is ongoing.
    fn is_terminal(&self, s: &GameState) -> Option<Outcome>;
    fn legal_moves(&self, s: &GameState) -> Vec<u32>;
    /// Applies move `m` for `s.to_move` and returns the resulting state.
    fn apply(&self, s: &GameState, m: u32) -> GameState;
    /// Deterministic content hash of a state. Powers replay logs, network
    /// anti-cheat checks and cross-language consistency tests.
    fn hash(&self, s: &GameState) -> u64;
    /// Cells of the winning line, for the UI "why did I win" highlight.
    /// `None` while ongoing or for games whose win is not a line (reversi).
    fn win_line(&self, _s: &GameState) -> Option<Vec<usize>> {
        None
    }
}

/// FNV-1a 64-bit hash over raw bytes.
pub fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Replays a move log from the initial state, returning the state hash after
/// every move (index 0 is the initial state).
///
/// This is the shared contract used by:
/// - training-side logs replayed by Dart/Rust tests (consistency guarantee)
/// - LAN reconnect / desync detection (compare hashes step by step)
pub fn replay_hashes(game: &dyn Game, log: &[u32]) -> Vec<u64> {
    let mut s = game.initial();
    let mut hashes = vec![game.hash(&s)];
    for &m in log {
        assert!(
            game.legal_moves(&s).contains(&m),
            "illegal move {m} in replay log"
        );
        s = game.apply(&s, m);
        hashes.push(game.hash(&s));
    }
    hashes
}
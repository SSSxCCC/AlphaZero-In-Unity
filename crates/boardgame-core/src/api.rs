//! FFI API surface for the Flutter UI (flutter_rust_bridge v2).
//!
//! The UI never touches rules: it only creates sessions, sends human moves
//! and receives snapshots. All logic lives in `boardgame-core`.

use flutter_rust_bridge::frb;

use crate::ai::{self, Difficulty};
use crate::game::{Game, GameState, Outcome};
use crate::games::gomoku::Gomoku;

/// Serializable view of a game state for the UI.
#[frb]
pub struct Snapshot {
    pub board: Vec<u8>,
    pub size: u32,
    pub to_move: u8,
    pub history: Vec<u32>,
    /// `None` while ongoing; `"win:<player>"` or `"draw"` when finished.
    pub outcome: Option<String>,
    pub hash: u64,
}

/// One playable Gomoku session shared by human and AI.
#[frb(opaque)]
pub struct GomokuSession {
    game: Gomoku,
    state: GameState,
    seed: u64,
}

impl GomokuSession {
    pub fn new() -> Self {
        let game = Gomoku::standard();
        let state = game.initial();
        Self {
            game,
            state,
            seed: 0x5eed,
        }
    }

    pub fn reset(&mut self) -> Snapshot {
        self.state = self.game.initial();
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.snapshot()
    }

    pub fn snapshot(&self) -> Snapshot {
        let outcome = match self.game.is_terminal(&self.state) {
            Some(Outcome::Win(w)) => Some(format!("win:{w}")),
            Some(Outcome::Draw) => Some("draw".to_string()),
            None => None,
        };
        Snapshot {
            board: self.state.board.clone(),
            size: self.game.size as u32,
            to_move: self.state.to_move,
            history: self.state.history.clone(),
            outcome,
            hash: self.game.hash(&self.state),
        }
    }

    /// Applies a human move. Returns the new snapshot, or `None` if illegal
    /// or the game is already over.
    pub fn play_human(&mut self, m: u32) -> Option<Snapshot> {
        if self.game.is_terminal(&self.state).is_some() {
            return None;
        }
        if !self.game.legal_moves(&self.state).contains(&m) {
            return None;
        }
        self.state = self.game.apply(&self.state, m);
        Some(self.snapshot())
    }

    /// Computes and applies the AI move for the current side to move.
    /// Returns `None` if the game is over.
    pub fn play_ai(&mut self, difficulty: Difficulty) -> Option<Snapshot> {
        if self.game.is_terminal(&self.state).is_some() {
            return None;
        }
        self.seed = self
            .seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let m = ai::gomoku_ai_move(&self.game, &self.state, difficulty, self.seed)?;
        self.state = self.game.apply(&self.state, m);
        Some(self.snapshot())
    }

    /// Restores the position from a snapshot (resync after reconnect or
    /// desync detection). History is kept for the replay log.
    pub fn restore(&mut self, board: Vec<u8>, to_move: u8) -> Snapshot {
        self.state = GameState {
            board,
            to_move,
            history: self.state.history.clone(),
        };
        self.snapshot()
    }
}

/// Registered games (for the future game-select screen).
#[frb]
pub fn game_list() -> Vec<String> {
    vec!["gomoku".to_string()]
}

/// Default difficulty for new sessions.
#[frb]
pub fn default_difficulty() -> Difficulty {
    Difficulty::Normal
}
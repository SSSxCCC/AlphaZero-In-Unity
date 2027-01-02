//! FFI API surface for the Flutter UI (flutter_rust_bridge v2).
//!
//! The UI never touches rules: it only creates sessions, sends human moves
//! and receives snapshots. All logic lives in `boardgame-core`.

use flutter_rust_bridge::frb;

use crate::ai::{self, Difficulty};
use crate::game::{Game, GameState, Outcome};
use crate::games::gomoku::Gomoku;
use crate::net::game::NetGameCore;

pub use crate::net::room::{HostInfo, NetEvent, RoomClient};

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
    ///
    /// Async on purpose: the search runs on a frb worker thread so the UI
    /// isolate is never blocked, even for deep (Expert) searches.
    pub async fn play_ai(&mut self, difficulty: Difficulty) -> Option<Snapshot> {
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

/// A Gomoku session played over the LAN room. The frb surface delegates to
/// [`NetGameCore`]; frb only collects functions defined in this module.
#[frb(opaque)]
pub struct NetGame {
    core: NetGameCore,
}

impl NetGame {
    pub fn new(my_peer_id: u32, my_name: String, game: String) -> Self {
        Self {
            core: NetGameCore::new(my_peer_id, my_name, game),
        }
    }

    /// Starts discovery and housekeeping tasks.
    pub fn enter(&self) {
        self.core.enter();
    }

    /// Host only: listen for peers and announce the room.
    pub fn create_room(&self) {
        self.core.create_room();
    }

    /// Connect to the host with the given peer id.
    pub fn join(&self, peer_id: u32) {
        self.core.join(peer_id);
    }

    /// Unicast discovery probe for networks that drop multicast or broadcast
    /// (e.g. the Android emulator's slirp NAT): send our announce straight
    /// to the given address so both sides can hear each other.
    pub fn probe(&self, ip: String) {
        self.core.probe(ip);
    }

    /// Direct TCP join by address (fixed host port); no discovery needed.
    pub fn join_by_address(&self, ip: String) {
        self.core.join_by_address(ip);
    }

    /// Discovery diagnostics string for on-device debugging.
    pub fn debug(&self) -> String {
        self.core.debug()
    }

    /// Tail of the on-device net log for debugging.
    pub fn log_tail(&self) -> String {
        self.core.log_tail()
    }

    /// Host only: start the game for everyone.
    pub fn start_game(&self) {
        self.core.start_game();
    }

    pub fn is_host(&self) -> bool {
        self.core.is_host()
    }

    pub fn game_started(&self) -> bool {
        self.core.game_started()
    }

    /// Our seat: 1 for the host, 2 for a connected client.
    pub fn seat(&self) -> u8 {
        self.core.seat()
    }

    pub fn connected_peers(&self) -> Vec<u32> {
        self.core.connected_peers()
    }

    /// True while the opponent is reachable: host -> any peer connected;
    /// client -> the TCP link to the host is up. The UI shows an
    /// "opponent offline / reconnecting" banner when this is false.
    pub fn opponent_online(&self) -> bool {
        self.core.opponent_online()
    }

    /// Client side: true once joined to a host (Welcome received).
    pub fn connected_to_host(&self) -> bool {
        self.core.connected_to_host()
    }

    /// True while client join attempts keep failing (dead/stale host).
    pub fn join_failed(&self) -> bool {
        self.core.join_failed()
    }

    pub fn discovered_hosts(&self) -> Vec<HostInfo> {
        self.core.discovered_hosts()
    }

    /// Applies room events to the rules core (remote moves, snapshots) and
    /// returns them for the UI. A rejected or hash-mismatched remote move
    /// triggers a snapshot resync and is reported as a desync event.
    pub fn drain(&self) -> Vec<NetEvent> {
        self.core.drain()
    }

    /// Applies our local move and ships it on the wire. `None` when it is not
    /// our turn or the move is illegal.
    pub fn play_local(&self, m: u32) -> Option<Snapshot> {
        self.core.play_local(m)
    }

    pub fn snapshot(&self) -> Snapshot {
        self.core.snapshot()
    }

    pub fn reset(&self) -> Snapshot {
        self.core.reset()
    }

    /// Stops networking and marks the session closed.
    pub fn leave(&self) {
        self.core.leave();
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
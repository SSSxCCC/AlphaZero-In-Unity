//! FFI API surface for the Flutter UI (flutter_rust_bridge v2).
//!
//! The UI never touches rules: it only creates sessions, sends human moves
//! and receives snapshots. All logic lives in `boardgame-core`.

use flutter_rust_bridge::frb;

use crate::ai::{self, Difficulty};
use crate::alphabeta::Evaluator;
use crate::game::{Game, GameState, Outcome};
use crate::games::gomoku::Gomoku;
use crate::net::game::NetGameCore;

pub use crate::net::room::{HostInfo, NetEvent, RoomClient};

/// Serializable view of a game state for the UI.
#[frb]
pub struct Snapshot {
    pub board: Vec<u8>,
    /// Board width in cells.
    pub size: u32,
    /// Board height in cells (differs from width for gravity games).
    pub height: u32,
    /// True when moves are column indices (gravity games).
    pub col_mode: bool,
    pub to_move: u8,
    pub history: Vec<u32>,
    /// `None` while ongoing; `"win:<player>"` or `"draw"` when finished.
    pub outcome: Option<String>,
    pub hash: u64,
    /// Last move of each seat that has played, for the UI last-move marker.
    pub last_moves: Vec<MoveMark>,
    /// Cells of the winning line (empty unless someone won), for the UI
    /// highlight that shows *why* the game ended.
    pub win_cells: Vec<u32>,
}

/// One seat's most recent move: who played and on which cell/column.
#[frb]
pub struct MoveMark {
    pub seat: u8,
    pub cell: u32,
}

/// One entry of the AI selector. The old difficulty dropdown became an AI
/// picker: rule-based search keeps its easy/normal/hard labels plus the
/// algorithm it is built on, and a trained AlphaZero net is appended when a
/// model file exists for the game.
#[frb]
pub struct AiOption {
    pub id: String,
    pub label: String,
    pub algorithm: String,
}

/// AI options for a game: rule search (always) + AlphaZero (when a model
/// file is present). Models are not in git, so builds without one simply
/// list the rule-based AIs. Selector ids: `rule:easy`, `rule:normal`,
/// `rule:hard`, `az`.
#[frb]
pub fn ai_options(game: String) -> Vec<AiOption> {
    let mut out = vec![
        AiOption {
            id: "rule:easy".to_string(),
            label: "Easy".to_string(),
            algorithm: "Alpha-Beta search".to_string(),
        },
        AiOption {
            id: "rule:normal".to_string(),
            label: "Normal".to_string(),
            algorithm: "Alpha-Beta search".to_string(),
        },
        AiOption {
            id: "rule:hard".to_string(),
            label: "Hard".to_string(),
            algorithm: "Alpha-Beta search".to_string(),
        },
    ];
    if crate::az::AzNet::find(&game).is_some() {
        out.push(AiOption {
            id: "az".to_string(),
            label: "AlphaZero".to_string(),
            algorithm: "AlphaZero (MCTS + policy/value net)".to_string(),
        });
    }
    out
}

/// Parse a selector id into a [`Difficulty`]; unknown ids fall back to
/// normal so a stale selection can never crash the session.
#[frb]
pub fn difficulty_for_id(id: String) -> Difficulty {
    match id.as_str() {
        "rule:easy" => Difficulty::Easy,
        "rule:hard" => Difficulty::Hard,
        _ => Difficulty::Normal,
    }
}

/// Builds the (rules, evaluator) pair for a registered game name.
fn build_game(name: &str) -> (Box<dyn Game>, Box<dyn Evaluator>) {
    match name {
        "connect4" => {
            let g = crate::games::connect4::Connect4::standard();
            let e = crate::games::connect4::Connect4Evaluator { game: g.clone() };
            (Box::new(g), Box::new(e))
        }
        "reversi" => {
            let g = crate::games::reversi::Reversi::standard();
            let e = crate::games::reversi::ReversiEvaluator { game: g.clone() };
            (Box::new(g), Box::new(e))
        }
        _ => {
            let g = Gomoku::standard();
            let e = crate::games::gomoku::GomokuEvaluator { game: g.clone() };
            (Box::new(g), Box::new(e))
        }
    }
}

/// Resolve passes for games that have them (reversi); clone otherwise.
/// Callers must normalize before reading `to_move`, applying or snapshotting.
fn normalize_state(game: &dyn Game, s: &GameState) -> GameState {
    if game.name() == "reversi" {
        crate::games::reversi::Reversi::standard().normalize(s)
    } else {
        s.clone()
    }
}

/// One playable session for any registered game, shared by human and AI.
#[frb(opaque)]
pub struct GameSession {
    game: Box<dyn Game>,
    eval: Box<dyn Evaluator>,
    state: GameState,
    seed: u64,
    /// Index by seat: last move cell (`u32::MAX` = none yet; cell 0 is a
    /// legal cell so 0 cannot be the sentinel). Drives UI markers.
    last_by_seat: Vec<u32>,
    /// Trained AlphaZero net for this game, when a model file exists.
    az_net: Option<crate::az::AzNet>,
    /// Legacy-scale conv net for this game (AZM2), when a model file exists.
    conv_net: Option<crate::conv::ConvNet>,
}

impl GameSession {
    pub fn new(game: String) -> Self {
        let (g, e) = build_game(&game);
        let state = g.initial();
        let az_net = crate::az::AzNet::find(&game).map(|(_, net)| net);
        let conv_net = crate::conv::ConvNet::find(&game).map(|(_, net)| net);
        Self {
            game: g,
            eval: e,
            state,
            seed: 0x5eed,
            last_by_seat: vec![u32::MAX; 3],
            az_net,
            conv_net,
        }
    }

    pub fn reset(&mut self) -> Snapshot {
        self.state = self.game.initial();
        self.last_by_seat = vec![u32::MAX; 3];
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.snapshot()
    }

    pub fn snapshot(&self) -> Snapshot {
        let s = normalize_state(self.game.as_ref(), &self.state);
        let outcome = match self.game.is_terminal(&s) {
            Some(Outcome::Win(w)) => Some(format!("win:{w}")),
            Some(Outcome::Draw) => Some("draw".to_string()),
            None => None,
        };
        Snapshot {
            board: s.board.clone(),
            size: self.game.width() as u32,
            height: self.game.height() as u32,
            col_mode: self.game.column_moves(),
            to_move: s.to_move,
            history: s.history.clone(),
            outcome,
            hash: self.game.hash(&s),
            last_moves: (1u8..=2)
                .map(|seat| MoveMark {
                    seat,
                    cell: self.last_by_seat[seat as usize],
                })
                .filter(|m| m.cell != u32::MAX)
                .collect(),
            win_cells: self
                .game
                .win_line(&s)
                .map(|line| line.into_iter().map(|i| i as u32).collect())
                .unwrap_or_default(),
        }
    }

    /// Applies a human move. Returns the new snapshot, or `None` if illegal
    /// or the game is already over.
    pub fn play_human(&mut self, m: u32) -> Option<Snapshot> {
        self.state = normalize_state(self.game.as_ref(), &self.state);
        if self.game.is_terminal(&self.state).is_some() {
            return None;
        }
        if !self.game.legal_moves(&self.state).contains(&m) {
            return None;
        }
        self.last_by_seat[self.state.to_move as usize] = m;
        self.state = self.game.apply(&self.state, m);
        Some(self.snapshot())
    }

    /// Computes and applies the AI move for the current side to move.
    /// Returns `None` if the game is over.
    ///
    /// Async on purpose: the search runs on a frb worker thread so the UI
    /// isolate is never blocked, even for deep (Expert) searches.
    pub async fn play_ai(&mut self, difficulty: Difficulty) -> Option<Snapshot> {
        let id = match difficulty {
            Difficulty::Easy => "rule:easy",
            Difficulty::Hard => "rule:hard",
            _ => "rule:normal",
        };
        self.play_ai_spec(id.to_string()).await
    }

    /// Computes and applies a move for the selected AI id (see
    /// [`ai_options`]). Rule ids keep the old difficulty behaviour; `"az"`
    /// runs PUCT over the trained net and falls back to rule/normal when no
    /// model file exists.
    pub async fn play_ai_spec(&mut self, id: String) -> Option<Snapshot> {
        self.state = normalize_state(self.game.as_ref(), &self.state);
        if self.game.is_terminal(&self.state).is_some() {
            return None;
        }
        self.seed = self
            .seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let m = if id == "az" {
            let cfg = crate::az::AzConfig {
                iterations: 160,
                dirichlet_alpha: 0.0,
                dirichlet_eps: 0.0,
                seed: self.seed,
                ..Default::default()
            };
            if let Some(net) = self.az_net.clone() {
                let eval = crate::az::NetEval {
                    net: &net,
                    game: self.game.as_ref(),
                };
                crate::az::search(self.game.as_ref(), &self.state, &eval, &cfg)
                    .first()
                    .map(|r| r.m)?
            } else if let Some(net) = self.conv_net.clone() {
                let eval = crate::conv::ConvNetEval {
                    net: &net,
                    game: self.game.as_ref(),
                };
                crate::az::search(self.game.as_ref(), &self.state, &eval, &cfg)
                    .first()
                    .map(|r| r.m)?
            } else {
                self.rule_move(Difficulty::Normal)?
            }
        } else {
            self.rule_move(difficulty_for_id(id))?
        };
        self.last_by_seat[self.state.to_move as usize] = m;
        self.state = self.game.apply(&self.state, m);
        Some(self.snapshot())
    }

    fn rule_move(&self, difficulty: Difficulty) -> Option<u32> {
        if self.game.name() == "gomoku" {
            ai::gomoku_ai_move(&Gomoku::standard(), &self.state, difficulty, self.seed)
        } else {
            ai::search_move(self.game.as_ref(), self.eval.as_ref(), &self.state, difficulty, self.seed)
        }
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
    vec![
        "gomoku".to_string(),
        "connect4".to_string(),
        "reversi".to_string(),
    ]
}

/// Default difficulty for new sessions.
#[frb]
pub fn default_difficulty() -> Difficulty {
    Difficulty::Normal
}

/// Inject the directory holding trained AlphaZero models (mobile startup
/// copies bundled assets there before creating sessions).
#[frb]
pub fn set_models_dir(path: String) {
    crate::az::set_models_dir(std::path::PathBuf::from(path));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_marks_cell_zero_as_last_move() {
        // Cell index 0 is a legal cell; the sentinel must not swallow it.
        let mut s = GameSession::new("gomoku".to_string());
        let snap = s.play_human(0).unwrap();
        assert_eq!(snap.last_moves.len(), 1);
        assert_eq!(snap.last_moves[0].seat, 1);
        assert_eq!(snap.last_moves[0].cell, 0);
    }

    #[test]
    fn session_tracks_last_moves_per_seat() {
        let mut s = GameSession::new("gomoku".to_string());
        let snap = s.play_human(112).unwrap();
        assert_eq!(snap.last_moves.len(), 1);
        assert_eq!(snap.last_moves[0].seat, 1);
        assert_eq!(snap.last_moves[0].cell, 112);
        let snap2 = s.play_human(113).unwrap();
        assert_eq!(snap2.last_moves.len(), 2);
        assert!(snap2
            .last_moves
            .iter()
            .any(|m| m.seat == 2 && m.cell == 113));
        // Reset clears the markers.
        let snap3 = s.reset();
        assert!(snap3.last_moves.is_empty());
    }

    #[test]
    fn session_reports_win_line_and_markers_for_all_games() {
        // Gomoku: black completes row 7 cols 3..7; win cells = that line.
        let mut s = GameSession::new("gomoku".to_string());
        for m in [
            7 * 15 + 3u32,
            7 * 15 + 8,
            7 * 15 + 4,
            7 * 15 + 9,
            7 * 15 + 5,
            7 * 15 + 10,
            7 * 15 + 6,
            7 * 15 + 11,
            7 * 15 + 7,
        ] {
            s.play_human(m);
        }
        let snap = s.snapshot();
        assert_eq!(snap.outcome.as_deref(), Some("win:1"));
        assert_eq!(
            snap.win_cells,
            (3u32..8).map(|c| 7 * 15 + c).collect::<Vec<u32>>()
        );
        assert_eq!(snap.last_moves.len(), 2);

        // Connect4: black fills bottom row cols 0..3; win cells = those four.
        let mut c = GameSession::new("connect4".to_string());
        for m in [0u32, 4, 1, 4, 2, 4, 3] {
            c.play_human(m);
        }
        let csnap = c.snapshot();
        assert_eq!(csnap.outcome.as_deref(), Some("win:1"));
        // Discs stack from the bottom: the core's last row (row 5) is the
        // bottom row, so the winning line is cells 35..38.
        assert_eq!(csnap.win_cells, vec![35, 36, 37, 38]);

        // Reversi: opening move tracked, no line win, no win cells.
        let mut r = GameSession::new("reversi".to_string());
        let rsnap = r.play_human(29).unwrap();
        assert_eq!(rsnap.last_moves.len(), 1);
        assert_eq!(rsnap.last_moves[0].seat, 1);
        assert_eq!(rsnap.last_moves[0].cell, 29);
        assert!(rsnap.win_cells.is_empty());
        assert!(rsnap.outcome.is_none());
    }
}
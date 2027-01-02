//! Network game session: ties the Rust rules core to the room transport so
//! the UI (or a headless server) only exchanges snapshots and moves.
//!
//! The frb-visible wrapper lives in `crate::api` (frb only collects functions
//! whose namespace is under the entry module); this type is the engine behind
//! it and is also reused by the headless server.

use std::sync::{Arc, Mutex};

use crate::api::{GameSession, Snapshot};
use crate::net::room::{
    EV_DESYNC, EV_GAME_START, EV_REMOTE_MOVE, EV_SNAPSHOT, HostInfo, NetEvent, RoomClient,
};

struct Core {
    session: GameSession,
    started: bool,
}

/// The network game engine (no frb attributes here on purpose).
pub struct NetGameCore {
    core: Arc<Mutex<Core>>,
    room: RoomClient,
}

impl NetGameCore {
    pub fn new(my_peer_id: u32, my_name: String, game: String) -> Self {
        let room = RoomClient::new(my_peer_id, my_name, game.clone());
        let me = Self {
            core: Arc::new(Mutex::new(Core {
                session: GameSession::new(game),
                started: false,
            })),
            room,
        };
        let core = me.core.clone();
        me.room.set_snapshot_provider(move || {
            let g = core.lock().unwrap();
            let s = g.session.snapshot();
            (s.board, s.to_move, s.outcome)
        });
        me
    }

    pub fn enter(&self) {
        self.room.enter();
    }

    pub fn create_room(&self) {
        self.room.create_room();
    }

    pub fn join(&self, peer_id: u32) {
        self.room.join(peer_id);
    }

    pub fn probe(&self, ip: String) {
        self.room.probe(ip);
    }

    pub fn join_by_address(&self, ip: String) {
        self.room.join_by_address(ip);
    }

    /// Discovery diagnostics string for on-device debugging.
    pub fn debug(&self) -> String {
        self.room.debug()
    }

    /// Tail of the on-device net log for debugging.
    pub fn log_tail(&self) -> String {
        self.room.log_tail()
    }

    pub fn start_game(&self) {
        self.room.start_game();
    }

    pub fn is_host(&self) -> bool {
        self.room.is_host()
    }

    pub fn game_started(&self) -> bool {
        self.room.game_started()
    }

    pub fn seat(&self) -> u8 {
        self.room.seat()
    }

    pub fn connected_peers(&self) -> Vec<u32> {
        self.room.connected_peers()
    }

    /// Opponent reachability: host -> any peer connected; client -> the TCP
    /// link to the host is up (false while it reconnects after a drop).
    pub fn opponent_online(&self) -> bool {
        if self.room.is_host() {
            !self.room.connected_peers().is_empty()
        } else {
            self.room.link_up()
        }
    }

    /// Client side: true once the TCP link to the host is established.
    pub fn connected_to_host(&self) -> bool {
        self.room.connected_to_host()
    }

    /// True while client join attempts keep failing (dead/stale host).
    pub fn join_failed(&self) -> bool {
        self.room.join_failed()
    }

    pub fn discovered_hosts(&self) -> Vec<HostInfo> {
        self.room.discovered_hosts()
    }

    /// Applies room events to the rules core (remote moves, snapshots).
    /// Returns the events for the UI; a rejected or hash-mismatched remote
    /// move triggers a snapshot resync and reports [`EV_DESYNC`].
    pub fn drain(&self) -> Vec<NetEvent> {
        let mut events = self.room.drain_events();
        for ev in &mut events {
            match ev.kind {
                EV_GAME_START => self.core.lock().unwrap().started = true,
                EV_REMOTE_MOVE => {
                    let mut g = self.core.lock().unwrap();
                    let applied = g.session.play_human(ev.m);
                    let bad = applied.is_none()
                        || (ev.hash > 0 && applied.map(|s| s.hash as i64) != Some(ev.hash));
                    drop(g);
                    if bad {
                        self.room.request_snapshot();
                        ev.kind = EV_DESYNC;
                    }
                }
                EV_SNAPSHOT => {
                    let mut g = self.core.lock().unwrap();
                    g.session.restore(ev.board.clone(), ev.to_move);
                }
                _ => {}
            }
        }
        events
    }

    /// Applies our local move and ships it on the wire. `None` when not our
    /// turn or the move is illegal.
    pub fn play_local(&self, m: u32) -> Option<Snapshot> {
        let mut g = self.core.lock().unwrap();
        if !g.started {
            return None;
        }
        let seat = self.room.seat();
        if g.session.snapshot().to_move != seat {
            return None;
        }
        let s = g.session.play_human(m)?;
        let hash = s.hash;
        let finished = s.outcome.is_some();
        drop(g);
        self.room.send_move(m, hash);
        // Ship the authoritative finished state so peers see the outcome even
        // if their move application desyncs.
        if finished {
            self.room.push_state();
        }
        Some(s)
    }

    /// Ships a move with a caller-chosen hash; used to force desync paths.
    pub fn relay_move(&self, m: u32, hash: u64) {
        self.room.send_move(m, hash);
    }

    pub fn snapshot(&self) -> Snapshot {
        self.core.lock().unwrap().session.snapshot()
    }

    pub fn reset(&self) -> Snapshot {
        let s = self.core.lock().unwrap().session.reset();
        // Peers must reset too: push the fresh state over the wire.
        self.room.push_state();
        s
    }

    pub fn leave(&self) {
        self.core.lock().unwrap().started = false;
        self.room.leave();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::{sleep, Duration};

    async fn wait_for<T>(mut f: impl FnMut() -> Option<T>) -> T {
        // 40s budget: full-suite runs put AI self-play on the CPU and the
        // 100ms poll can starve (TESTING.md flaky note).
        for _ in 0..400 {
            if let Some(v) = f() {
                return v;
            }
            sleep(Duration::from_millis(100)).await;
        }
        panic!("wait_for timed out");
    }

    /// A legal opening move code per game (gomoku cell 100, connect4 column
    /// 3, reversi cell (3,5)=29). Used to parameterize room-level regression
    /// across every shipped game (TESTING.md items 10/11).
    fn first_move(game: &str) -> u32 {
        match game {
            "connect4" => 3,
            "reversi" => 29,
            _ => 100,
        }
    }

    /// Occupied cells of the initial board per game (reversi starts with four
    /// discs; every other game starts empty).
    fn initial_nonempty(game: &str) -> Vec<usize> {
        match game {
            "reversi" => vec![36, 37, 44, 45],
            _ => vec![],
        }
    }

    /// Move sequence that ends the game for the side that starts (index parity
    /// host/peer). Reversi's 60-move endgame is covered by unit + e2e tests.
    fn winning_moves(game: &str) -> Vec<u32> {
        match game {
            // connect4: black fills bottom row c0-c3 while white stacks c4.
            "connect4" => vec![0, 4, 1, 4, 2, 4, 3],
            // gomoku: black completes a vertical five.
            _ => vec![0, 15, 1, 16, 2, 17, 3, 18, 4],
        }
    }

    async fn desync_for(game: &str, id_host: u32, id_peer: u32) {
        // A remote move whose hash disagrees with the local application must
        // be reported as EV_DESYNC and fixed by a snapshot resync.
        let host = NetGameCore::new(id_host, "DH".to_string(), game.to_string());
        let peer = NetGameCore::new(id_peer, "DP".to_string(), game.to_string());
        host.enter();
        peer.enter();
        host.create_room();
        let hosts = wait_for(|| {
            peer.discovered_hosts().into_iter().find(|h| h.peer_id == id_host)
        })
        .await;
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        host.start_game();
        wait_for(|| peer.game_started().then_some(())).await;

        // Host ships a legal move but with a wrong hash.
        host.relay_move(first_move(game), 999999);
        let ev = wait_for(|| {
            peer.drain()
                .into_iter()
                .find(|e| e.kind == EV_DESYNC)
        })
        .await;
        assert_eq!(ev.m, first_move(game), "desync must carry the offending move");

        // The resync snapshot restores both sides to the same board (the UI
        // polls drain(); do the same here).
        wait_for(|| {
            peer
                .drain()
                .into_iter()
                .find(|e| e.kind == EV_SNAPSHOT)
                .map(|_| ())
        })
        .await;
        let hs = host.snapshot();
        let ps = peer.snapshot();
        assert_eq!(hs.board, ps.board, "boards must agree after resync");
        assert_eq!(hs.to_move, ps.to_move, "turns must agree after resync");

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn hash_mismatch_triggers_desync_and_resync() {
        for (game, (a, b)) in [
            ("gomoku", (400, 410)),
            ("connect4", (420, 430)),
            ("reversi", (440, 450)),
        ] {
            desync_for(game, a, b).await;
        }
    }

    async fn reset_for(game: &str, id_host: u32, id_peer: u32) {
        // A reset mid-game must reach the other peer: empty board, same turn,
        // and play resumes on both sides.
        let host = NetGameCore::new(id_host, "RH".to_string(), game.to_string());
        let peer = NetGameCore::new(id_peer, "RP".to_string(), game.to_string());
        host.enter();
        peer.enter();
        host.create_room();
        let hosts = wait_for(|| {
            peer.discovered_hosts().into_iter().find(|h| h.peer_id == id_host)
        })
        .await;
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        host.start_game();
        wait_for(|| peer.game_started().then_some(())).await;
        eprintln!("[reset {game}] started");

        let (g, other) = (&host, &peer);
        wait_for(|| {
            other.drain();
            g.drain();
            (g.snapshot().to_move == g.seat()).then_some(())
        })
        .await;
        assert!(g.play_local(first_move(game)).is_some());
        eprintln!("[reset {game}] first move sent");
        wait_for(|| {
            peer.drain();
            peer.snapshot().board.iter().any(|&b| b != 0).then_some(())
        })
        .await;
        eprintln!("[reset {game}] move synced");

        host.reset();
        let want = initial_nonempty(game);
        wait_for(|| {
            peer.drain();
            let occ: Vec<usize> = peer
                .snapshot()
                .board
                .iter()
                .enumerate()
                .filter(|(_, b)| **b != 0)
                .map(|(i, _)| i)
                .collect();
            (occ == want).then_some(())
        })
        .await;
        eprintln!("[reset {game}] reset synced");
        let hs = host.snapshot();
        let ps = peer.snapshot();
        assert_eq!(hs.board, ps.board, "boards must agree after reset");
        assert_eq!(hs.to_move, ps.to_move, "turns must agree after reset");

        // Play resumes: both sides keep exchanging moves.
        wait_for(|| {
            peer.drain();
            host.drain();
            (host.snapshot().to_move == host.seat()).then_some(())
        })
        .await;
        assert!(host.play_local(first_move(game)).is_some());
        eprintln!("[reset {game}] resumed move sent");
        wait_for(|| {
            peer.drain();
            peer.snapshot().board.iter().any(|&b| b != 0).then_some(())
        })
        .await;

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn reset_syncs_both_peers() {
        for (game, (a, b)) in [
            ("gomoku", (600, 610)),
            ("connect4", (620, 630)),
            ("reversi", (640, 650)),
        ] {
            reset_for(game, a, b).await;
        }
    }

    async fn endgame_for(game: &str, id_host: u32, id_peer: u32) {
        // The winning side completes the pattern; the finishing state
        // (outcome) must reach both sides and match.
        let host = NetGameCore::new(id_host, "GH".to_string(), game.to_string());
        let peer = NetGameCore::new(id_peer, "GP".to_string(), game.to_string());
        host.enter();
        peer.enter();
        host.create_room();
        let hosts = wait_for(|| {
            peer.discovered_hosts().into_iter().find(|h| h.peer_id == id_host)
        })
        .await;
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        host.start_game();
        wait_for(|| peer.game_started().then_some(())).await;

        // B W B W B W B W B on alternating rows; black completes five. The
        // idle side polls drain() (like the UI does) to apply remote moves.
        for (i, m) in winning_moves(game).into_iter().enumerate() {
            let (g, other) = if i % 2 == 0 { (&host, &peer) } else { (&peer, &host) };
            wait_for(|| {
                other.drain();
                g.drain();
                (g.snapshot().to_move == g.seat()).then_some(())
            })
            .await;
            if g.play_local(m).is_none() {
                let snap = g.snapshot();
                panic!(
                    "move {m} rejected ({game}, seat={}) to_move={} board={:?} hist={:?}",
                    g.seat(),
                    snap.to_move,
                    snap.board,
                    snap.history
                );
            }
        }

        wait_for(|| {
            peer.drain();
            peer.snapshot().outcome.is_some().then_some(())
        })
        .await;
        let hs = host.snapshot();
        let ps = peer.snapshot();
        assert!(hs.outcome.is_some(), "host sees the outcome");
        assert_eq!(hs.outcome, ps.outcome, "outcomes must match");
        assert_eq!(hs.board, ps.board, "boards must match at game end");

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn finished_game_outcome_reaches_both_peers() {
        for (game, (a, b)) in [("gomoku", (500, 510)), ("connect4", (520, 530))] {
            endgame_for(game, a, b).await;
        }
    }
}
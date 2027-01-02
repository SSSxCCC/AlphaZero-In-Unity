//! Wire protocol: newline-delimited JSON messages shared by every peer.

use serde::{Deserialize, Serialize};

/// One-second heartbeat announcing a peer/room on the LAN.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Announce {
    pub name: String,
    pub peer_id: u32,
    pub game: String,
    pub tcp_port: u16,
    pub is_host: bool,
    pub host_peer_id: u32,
    /// UDP listen port of the announcer (differs from the fixed port when the
    /// fixed port is taken, e.g. two instances on one machine).
    pub port: u16,
}

/// TCP messages exchanged between peers.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Msg {
    Hello { peer_id: u32, name: String },
    /// Accepts a peer; `seat` is the stable slot (1 black / 2 white) it keeps.
    Welcome { peer_id: u32, seat: u8 },
    /// Host refuses a stranger while the room is full.
    Refuse,
    Start { game: String },
    Move { m: u32, hash: u64 },
    SnapshotRequest,
    Snapshot {
        board: Vec<u8>,
        to_move: u8,
        outcome: Option<String>,
    },
}

pub fn encode(m: &Msg) -> String {
    format!("{}\n", serde_json::to_string(m).expect("message encodes"))
}

pub fn decode(line: &str) -> Option<Msg> {
    serde_json::from_str(line).ok()
}

pub fn encode_announce(a: &Announce) -> String {
    serde_json::to_string(a).expect("announce encodes")
}

pub fn decode_announce(raw: &[u8]) -> Option<Announce> {
    serde_json::from_slice(raw).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msg_roundtrip() {
        for msg in [
            Msg::Hello { peer_id: 7, name: "p".into() },
            Msg::Welcome { peer_id: 7, seat: 1 },
            Msg::Refuse,
            Msg::Start { game: "gomoku".into() },
            Msg::Move { m: 42, hash: 9 },
            Msg::SnapshotRequest,
            Msg::Snapshot { board: vec![0, 1], to_move: 2, outcome: None },
        ] {
            let line = encode(&msg);
            assert!(!line.is_empty());
            assert_eq!(decode(line.trim()), Some(msg.clone()), "{msg:?}");
        }
    }

    #[test]
    fn announce_roundtrip() {
        let a = Announce {
            name: "h".into(),
            peer_id: 1,
            game: "gomoku".into(),
            tcp_port: 1234,
            is_host: true,
            host_peer_id: 1,
            port: 45678,
        };
        assert_eq!(decode_announce(encode_announce(&a).as_bytes()), Some(a));
    }
}
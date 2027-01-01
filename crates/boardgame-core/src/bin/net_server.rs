//! Headless LAN room server: hosts a room and relays moves without any UI.
//! Usage: `net-server [name] [game]`

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use boardgame_core::net::room::RoomClient;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let name = args.get(1).cloned().unwrap_or_else(|| "server".to_string());
    let game = args.get(2).cloned().unwrap_or_else(|| "gomoku".to_string());
    let peer_id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u32;

    let room = RoomClient::new(peer_id, name.clone(), game.clone());
    room.enter();
    room.create_room();
    println!("headless room: game={game} host={name} peer={peer_id}");

    loop {
        for ev in room.drain_events() {
            println!(
                "event kind={} peer={} name={} m={} hash={} seat={}",
                ev.kind, ev.peer_id, ev.name, ev.m, ev.hash, ev.seat
            );
        }
        if room.is_host() {
            println!(
                "host: peers={} started={}",
                room.connected_peers().len(),
                room.game_started()
            );
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}
//! Room life-cycle owned by the Rust core: UDP multicast discovery, TCP star
//! topology through the host, host election, reconnect and an event queue the
//! UI (or a headless server) drains.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::net::UdpSocket as TokioUdpSocket;
use tokio::sync::mpsc;

use super::protocol::{Announce, Msg, decode, decode_announce, encode, encode_announce};

pub const DISCOVERY_PORT: u16 = 45678;
pub const DISCOVERY_GROUP: &str = "239.255.0.1";

/// Event kinds delivered through [`RoomClient::drain_events`].
pub const EV_DISCOVERED: i32 = 1;
pub const EV_PEER_JOINED: i32 = 2;
pub const EV_PEER_LEFT: i32 = 3;
pub const EV_HOST_CHANGED: i32 = 4;
pub const EV_GAME_START: i32 = 5;
pub const EV_REMOTE_MOVE: i32 = 6;
pub const EV_DESYNC: i32 = 7;
pub const EV_HOST_PROMOTED: i32 = 8;
pub const EV_SNAPSHOT: i32 = 9;

/// A host seen on the LAN.
#[derive(Clone)]
pub struct HostInfo {
    pub peer_id: u32,
    pub name: String,
    pub addr: String,
    pub tcp_port: u16,
}

/// One asynchronous room event. Unused fields keep zero/empty values.
#[derive(Clone)]
pub struct NetEvent {
    pub kind: i32,
    pub peer_id: u32,
    pub name: String,
    pub m: u32,
    pub hash: i64,
    pub seat: i32,
    pub board: Vec<u8>,
    pub to_move: u8,
    pub outcome: Option<String>,
}

impl NetEvent {
    fn new(kind: i32) -> Self {
        NetEvent {
            kind,
            peer_id: 0,
            name: String::new(),
            m: 0,
            hash: 0,
            seat: 0,
            board: Vec::new(),
            to_move: 0,
            outcome: None,
        }
    }
}

fn runtime() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| tokio::runtime::Runtime::new().expect("tokio runtime"))
}

type SnapshotFn = Arc<dyn Fn() -> (Vec<u8>, u8, Option<String>) + Send + Sync>;

#[derive(Default)]
struct Inner {
    is_host: bool,
    game_started: bool,
    was_connected: bool,
    host_peer_id: u32,
    host_addr: Option<SocketAddr>,
    host_port: u16,
    listen_port: u16,
    discovered: HashMap<u32, (Announce, SocketAddr, Instant)>,
    connected: HashMap<u32, String>,
    /// Host mode: one writer task per peer.
    writers: HashMap<u32, mpsc::UnboundedSender<String>>,
    /// Client mode: writer for the link to the host.
    client_writer: Option<mpsc::UnboundedSender<String>>,
    udp: Option<Arc<TokioUdpSocket>>,
    broadcast_on: bool,
    snapshot_fn: Option<SnapshotFn>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Inner {
    fn my_announce(&self, my_peer_id: u32, name: &str, game: &str) -> Announce {
        let is_host = self.is_host;
        Announce {
            name: name.to_string(),
            peer_id: my_peer_id,
            game: game.to_string(),
            tcp_port: self.host_port,
            is_host,
            host_peer_id: if is_host { my_peer_id } else { self.host_peer_id },
            port: self.listen_port,
        }
    }
}

/// Network room client: discovery, connections and relay, no UI concerns.
pub struct RoomClient {
    my_peer_id: u32,
    my_name: String,
    game: String,
    inner: Arc<Mutex<Inner>>,
    ev_tx: mpsc::UnboundedSender<NetEvent>,
    ev_rx: Mutex<mpsc::UnboundedReceiver<NetEvent>>,
}

impl RoomClient {
    pub fn new(my_peer_id: u32, my_name: String, game: String) -> Self {
        let (ev_tx, ev_rx) = mpsc::unbounded_channel();
        Self {
            my_peer_id,
            my_name,
            game,
            inner: Arc::new(Mutex::new(Inner::default())),
            ev_tx,
            ev_rx: Mutex::new(ev_rx),
        }
    }

    /// Provides the current snapshot for resync replies.
    pub fn set_snapshot_provider(
        &self,
        f: impl Fn() -> (Vec<u8>, u8, Option<String>) + Send + Sync + 'static,
    ) {
        self.inner.lock().unwrap().snapshot_fn = Some(Arc::new(f));
    }

    fn emit(&self, ev: NetEvent) {
        let _ = self.ev_tx.send(ev);
    }

    fn broadcast(&self, msg: &Msg) {
        let g = self.inner.lock().unwrap();
        for w in g.writers.values() {
            let _ = w.send(encode(msg));
        }
    }

    fn write_to_host(&self, msg: &Msg) {
        let g = self.inner.lock().unwrap();
        if let Some(w) = &g.client_writer {
            let _ = w.send(encode(msg));
        }
    }

    // ---- public API -------------------------------------------------------

    /// Starts discovery and housekeeping tasks.
    pub fn enter(&self) {
        let inner1 = self.inner.clone();
        let ev1 = self.ev_tx.clone();
        let my = self.my_peer_id;
        let name1 = self.my_name.clone();
        let game1 = self.game.clone();
        let inner2 = self.inner.clone();
        let ev2 = self.ev_tx.clone();
        let name2 = self.my_name.clone();
        let game2 = self.game.clone();
        let mut g = self.inner.lock().unwrap();
        g.tasks.push(runtime().spawn(async move {
            discovery_loop(inner1, ev1, my, name1, game1).await;
        }));
        g.tasks.push(runtime().spawn(async move {
            housekeeping_loop(inner2, ev2, my, name2, game2).await;
        }));
    }

    /// Becomes the host: listens for peers and broadcasts announcements.
    pub fn create_room(&self) {
        {
            let mut g = self.inner.lock().unwrap();
            g.is_host = true;
            g.host_peer_id = self.my_peer_id;
            g.broadcast_on = true;
        }
        self.spawn_tcp_host();
    }

    /// Connects to the discovered host with the given peer id, retrying until
    /// the link is up (the host may not have published its TCP port yet).
    pub fn join(&self, peer_id: u32) {
        let inner = self.inner.clone();
        let ev = self.ev_tx.clone();
        let peer = self.my_peer_id;
        let name = self.my_name.clone();
        runtime().spawn(async move {
            for _ in 0..60 {
                let target = inner
                    .lock()
                    .unwrap()
                    .discovered
                    .get(&peer_id)
                    .map(|(a, addr, _)| (*addr, a.tcp_port))
                    .filter(|(_, p)| *p > 0);
                if let Some((addr, port)) = target {
                    let ok = connect_client_loop(
                        inner.clone(),
                        ev.clone(),
                        peer,
                        name.clone(),
                        addr,
                        port,
                    )
                    .await;
                    if ok {
                        return;
                    }
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });
    }

    /// Host only: start the game for everyone.
    pub fn start_game(&self) {
        if !self.inner.lock().unwrap().is_host {
            return;
        }
        self.inner.lock().unwrap().game_started = true;
        self.broadcast(&Msg::Start { game: self.game.clone() });
        let mut ev = NetEvent::new(EV_GAME_START);
        ev.seat = 1;
        self.emit(ev);
    }

    /// Sends our move; the host relays it to the other peers.
    pub fn send_move(&self, m: u32, hash: u64) {
        let msg = Msg::Move { m, hash };
        if self.inner.lock().unwrap().is_host {
            self.broadcast(&msg);
        } else {
            self.write_to_host(&msg);
        }
    }

    /// Asks peers for a fresh snapshot (host: broadcast, client: request).
    pub fn request_snapshot(&self) {
        if self.inner.lock().unwrap().is_host {
            self.broadcast_snapshot();
        } else {
            self.write_to_host(&Msg::SnapshotRequest);
        }
    }

    pub fn broadcast_snapshot(&self) {
        let g = self.inner.lock().unwrap();
        if let Some(f) = &g.snapshot_fn {
            let (board, to_move, outcome) = f();
            let msg = Msg::Snapshot {
                board,
                to_move,
                outcome,
            };
            for w in g.writers.values() {
                let _ = w.send(encode(&msg));
            }
        }
    }

    pub fn is_host(&self) -> bool {
        self.inner.lock().unwrap().is_host
    }

    pub fn game_started(&self) -> bool {
        self.inner.lock().unwrap().game_started
    }

    /// Our seat: 1 for the host, 2 for a connected client.
    pub fn seat(&self) -> u8 {
        if self.inner.lock().unwrap().is_host {
            1
        } else {
            2
        }
    }

    pub fn connected_peers(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .inner
            .lock()
            .unwrap()
            .connected
            .keys()
            .copied()
            .collect();
        ids.sort_unstable();
        ids
    }

    pub fn discovered_hosts(&self) -> Vec<HostInfo> {
        let g = self.inner.lock().unwrap();
        let now = Instant::now();
        let mut out: Vec<HostInfo> = g
            .discovered
            .values()
            .filter(|(a, _, t)| a.is_host && now.duration_since(*t) < Duration::from_secs(4))
            .map(|(a, addr, _)| HostInfo {
                peer_id: a.peer_id,
                name: a.name.clone(),
                addr: addr.ip().to_string(),
                tcp_port: a.tcp_port,
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Drains pending events (UI / server polls this).
    pub fn drain_events(&self) -> Vec<NetEvent> {
        let mut rx = self.ev_rx.lock().unwrap();
        let mut out = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            out.push(ev);
        }
        out
    }

    /// Stops everything.
    pub fn leave(&self) {
        let mut g = self.inner.lock().unwrap();
        for t in g.tasks.drain(..) {
            t.abort();
        }
        g.writers.clear();
        g.client_writer = None;
        g.udp = None;
        g.is_host = false;
        g.game_started = false;
        g.was_connected = false;
        g.connected.clear();
        g.broadcast_on = false;
    }

    // ---- task spawning ----------------------------------------------------

    fn spawn_tcp_host(&self) {
        spawn_tcp_host_task(self.inner.clone(), self.ev_tx.clone());
    }

    fn spawn_tcp_client(&self, addr: SocketAddr, port: u16) {
        let inner = self.inner.clone();
        let ev = self.ev_tx.clone();
        let peer = self.my_peer_id;
        let name = self.my_name.clone();
        runtime().spawn(async move {
            let _ = connect_client_loop(inner, ev, peer, name, addr, port).await;
        });
    }
}

fn spawn_tcp_host_task(inner: Arc<Mutex<Inner>>, ev: mpsc::UnboundedSender<NetEvent>) {
    runtime().spawn(async move {
        let listener = match tokio::net::TcpListener::bind("0.0.0.0:0").await {
            Ok(l) => l,
            Err(_) => return,
        };
        inner.lock().unwrap().host_port = listener.local_addr().unwrap().port();
        loop {
            let accepted = listener.accept().await;
            let Ok((socket, _addr)) = accepted else { return };
            let link_inner = inner.clone();
            let ev2 = ev.clone();
            runtime().spawn(async move {
                handle_host_conn(link_inner, ev2, socket).await;
            });
        }
    });
}

fn bind_discovery() -> (Arc<TokioUdpSocket>, u16) {
    use socket2::{Domain, Protocol, Socket, Type};
    let sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))
        .expect("udp socket");
    // Windows only delivers multicast to sockets sharing the destination port
    // when they opted into address reuse; do the same Dart clients do.
    sock.set_reuse_address(true).ok();
    let fixed: std::net::SocketAddr = "0.0.0.0:45678".parse().unwrap();
    let port = if sock.bind(&fixed.into()).is_ok() {
        DISCOVERY_PORT
    } else {
        let zero: std::net::SocketAddr = "0.0.0.0:0".parse().unwrap();
        sock.bind(&zero.into()).expect("ephemeral bind");
        sock.local_addr().unwrap().as_socket().unwrap().port()
    };
    sock.set_multicast_loop_v4(true).ok();
    sock.join_multicast_v4(&DISCOVERY_GROUP.parse().unwrap(), &std::net::Ipv4Addr::UNSPECIFIED)
        .ok();
    sock.set_nonblocking(true).ok();
    let std_sock: std::net::UdpSocket = std::net::UdpSocket::from(sock);
    let async_sock = TokioUdpSocket::from_std(std_sock).expect("udp from std");
    (Arc::new(async_sock), port)
}

async fn discovery_loop(
    inner: Arc<Mutex<Inner>>,
    ev: mpsc::UnboundedSender<NetEvent>,
    my: u32,
    name: String,
    game: String,
) {
    let (udp, port) = bind_discovery();
    {
        let mut g = inner.lock().unwrap();
        g.udp = Some(udp.clone());
        g.listen_port = port;
    }
    let group: SocketAddr = format!("{DISCOVERY_GROUP}:{DISCOVERY_PORT}")
        .parse()
        .unwrap();
    let mut buf = [0u8; 4096];
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            _ = tick.tick() => {
                // Every client announces to the group every second. Sockets
                // bound to the fixed port receive it; ephemeral sockets get a
                // unicast reply from whoever holds the fixed port.
                let ann = {
                    let g = inner.lock().unwrap();
                    g.my_announce(my, &name, &game)
                };
                let _ = udp.send_to(encode_announce(&ann).as_bytes(), group).await;
            }
            recv = udp.recv_from(&mut buf) => {
                let Ok((len, from)) = recv else { return };
                let announce = decode_announce(&buf[..len]);
                let Some(a) = announce else { continue };
                if a.peer_id == my || a.game != game {
                    continue;
                }
                let changed_host = {
                    let mut g = inner.lock().unwrap();
                    g.discovered.insert(a.peer_id, (a.clone(), from, Instant::now()));
                    if a.is_host {
                        let changed = g.host_peer_id != a.peer_id;
                        g.host_peer_id = a.peer_id;
                        g.host_addr = Some(from);
                        g.host_port = a.tcp_port;
                        changed
                    } else {
                        false
                    }
                };
                // Reply unicast so senders listening on ephemeral ports hear us too.
                if a.port != port {
                    let reply = {
                        let g = inner.lock().unwrap();
                        if !g.broadcast_on {
                            None
                        } else {
                            let ann = g.my_announce(my, &name, &game);
                            Some((encode_announce(&ann), SocketAddr::from((from.ip(), a.port))))
                        }
                    };
                    if let Some((data, reply_to)) = reply {
                        let _ = udp.send_to(data.as_bytes(), reply_to).await;
                    }
                }
                if changed_host {
                    let mut e = NetEvent::new(EV_HOST_CHANGED);
                    e.peer_id = a.peer_id;
                    e.name = a.name.clone();
                    let _ = ev.send(e);
                }
            }
        }
    }
}

async fn housekeeping_loop(
    inner: Arc<Mutex<Inner>>,
    ev: mpsc::UnboundedSender<NetEvent>,
    my: u32,
    name: String,
    _game: String,
) {
    let mut tick = tokio::time::interval(Duration::from_secs(2));
    loop {
        tick.tick().await;
        let now = Instant::now();
        let (min_alive, is_host, was_connected, has_client, host_addr, host_port, seen_host) = {
            let mut g = inner.lock().unwrap();
            g.discovered
                .retain(|_, (_, _, t)| now.duration_since(*t) < Duration::from_secs(6));
            let mut alive: Vec<u32> = vec![my];
            let mut seen = false;
            for (id, (a, _, t)) in &g.discovered {
                if now.duration_since(*t) < Duration::from_secs(4) {
                    alive.push(*id);
                    if a.is_host {
                        seen = true;
                    }
                }
            }
            alive.extend(g.connected.keys().copied());
            alive.sort_unstable();
            (
                alive.first().copied(),
                g.is_host,
                g.was_connected,
                g.client_writer.is_some(),
                g.host_addr,
                g.host_port,
                seen,
            )
        };
        // Reconnect after a drop.
        if !is_host && was_connected && !has_client {
            if let Some(addr) = host_addr {
                let target = SocketAddr::new(addr.ip(), host_port);
                let inner2 = inner.clone();
                let ev2 = ev.clone();
                let nm = name.clone();
                runtime().spawn(async move {
                    connect_client_loop(inner2, ev2, my, nm, target, target.port()).await;
                });
            }
        }
        // Election: lowest live peer id takes over hosting. We are always
        // alive, so the list is seeded with our own id.
        if !is_host && (was_connected || seen_host) && min_alive == Some(my) {
            {
                let mut g = inner.lock().unwrap();
                g.is_host = true;
                g.host_peer_id = my;
                g.broadcast_on = true;
            }
            spawn_tcp_host_task(inner.clone(), ev.clone());
            let _ = ev.send(NetEvent::new(EV_HOST_PROMOTED));
        }
    }
}

async fn handle_host_conn(
    inner: Arc<Mutex<Inner>>,
    ev: mpsc::UnboundedSender<NetEvent>,
    socket: TcpStream,
) {
    let (reader, mut writer) = socket.into_split();
    let mut lines = BufReader::new(reader).lines();
    let (peer_id, name) = loop {
        match lines.next_line().await {
            Ok(Some(line)) => {
                if let Some(Msg::Hello { peer_id, name }) = decode(&line) {
                    break (peer_id, name);
                }
            }
            Ok(None) | Err(_) => return,
        }
    };
    let _ = writer
        .write_all(encode(&Msg::Welcome { peer_id }).as_bytes())
        .await;

    // All outbound writes for this peer go through its writer task.
    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    runtime().spawn(async move {
        while let Some(line) = rx.recv().await {
            if writer.write_all(line.as_bytes()).await.is_err() {
                break;
            }
        }
    });
    {
        let mut g = inner.lock().unwrap();
        g.writers.insert(peer_id, tx.clone());
        g.connected.insert(peer_id, name.clone());
    }
    let mut e = NetEvent::new(EV_PEER_JOINED);
    e.peer_id = peer_id;
    e.name = name;
    let _ = ev.send(e);

    // Send the initial snapshot.
    {
        let g = inner.lock().unwrap();
        if let Some(f) = &g.snapshot_fn {
            let (board, to_move, outcome) = f();
            let _ = tx.send(encode(&Msg::Snapshot {
                board,
                to_move,
                outcome,
            }));
        }
    }

    while let Ok(Some(line)) = lines.next_line().await {
        match decode(&line) {
            Some(Msg::Move { m, hash }) => {
                {
                    let g = inner.lock().unwrap();
                    for (id, w) in &g.writers {
                        if *id != peer_id {
                            let _ = w.send(encode(&Msg::Move { m, hash }));
                        }
                    }
                }
                let mut e = NetEvent::new(EV_REMOTE_MOVE);
                e.peer_id = peer_id;
                e.m = m;
                e.hash = hash as i64;
                let _ = ev.send(e);
            }
            Some(Msg::SnapshotRequest) => {
                let g = inner.lock().unwrap();
                if let Some(f) = &g.snapshot_fn {
                    let (board, to_move, outcome) = f();
                    let _ = tx.send(encode(&Msg::Snapshot {
                        board,
                        to_move,
                        outcome,
                    }));
                }
            }
            _ => {}
        }
    }
    {
        let mut g = inner.lock().unwrap();
        g.writers.remove(&peer_id);
        g.connected.remove(&peer_id);
    }
    let mut e = NetEvent::new(EV_PEER_LEFT);
    e.peer_id = peer_id;
    let _ = ev.send(e);
}

async fn connect_client_loop(
    inner: Arc<Mutex<Inner>>,
    ev: mpsc::UnboundedSender<NetEvent>,
    peer: u32,
    name: String,
    addr: SocketAddr,
    port: u16,
) -> bool {
    let target = SocketAddr::new(addr.ip(), port);
    let stream = TcpStream::connect(target).await;
    let Ok(stream) = stream else { return false };
    inner.lock().unwrap().was_connected = true;
    let (reader, mut writer) = stream.into_split();
    let _ = writer
        .write_all(encode(&Msg::Hello { peer_id: peer, name }).as_bytes())
        .await;

    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    runtime().spawn(async move {
        while let Some(line) = rx.recv().await {
            if writer.write_all(line.as_bytes()).await.is_err() {
                break;
            }
        }
    });
    let host_tx = tx.clone();
    inner.lock().unwrap().client_writer = Some(tx);

    let mut lines = BufReader::new(reader).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        match decode(&line) {
            Some(Msg::Welcome { .. }) => {
                let _ = host_tx.send(encode(&Msg::SnapshotRequest));
            }
            Some(Msg::Start { .. }) => {
                inner.lock().unwrap().game_started = true;
                let mut e = NetEvent::new(EV_GAME_START);
                e.seat = 2;
                let _ = ev.send(e);
            }
            Some(Msg::Move { m, hash }) => {
                let mut e = NetEvent::new(EV_REMOTE_MOVE);
                e.m = m;
                e.hash = hash as i64;
                let _ = ev.send(e);
            }
            Some(Msg::Snapshot {
                board,
                to_move,
                outcome,
            }) => {
                let mut e = NetEvent::new(EV_SNAPSHOT);
                e.board = board;
                e.to_move = to_move;
                e.outcome = outcome;
                let _ = ev.send(e);
            }
            _ => {}
        }
    }
    inner.lock().unwrap().client_writer = None;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn wait_for<T>(mut f: impl FnMut() -> Option<T>) -> T {
        for _ in 0..100 {
            if let Some(v) = f() {
                return v;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("wait_for timed out");
    }

    #[tokio::test]
    async fn discover_join_start_relay() {
        let host = RoomClient::new(10, "H".to_string(), "relay-test".to_string());
        let peer = RoomClient::new(20, "P".to_string(), "relay-test".to_string());
        host.enter();
        peer.enter();
        host.create_room();

        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;

        host.start_game();
        let ev = wait_for(|| {
            peer.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_GAME_START)
        })
        .await;
        assert_eq!(ev.seat, 2);

        host.send_move(57, 123);
        let mv = wait_for(|| {
            peer.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_REMOTE_MOVE)
        })
        .await;
        assert_eq!((mv.m, mv.hash), (57, 123));

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn host_drop_promotes_peer() {
        let host = RoomClient::new(30, "H2".to_string(), "promo-test".to_string());
        let peer = RoomClient::new(40, "P2".to_string(), "promo-test".to_string());
        host.enter();
        peer.enter();
        host.create_room();

        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        assert!(!peer.is_host());

        host.leave();
        wait_for(|| peer.is_host().then_some(())).await;
        assert!(peer.is_host());

        peer.leave();
    }
}
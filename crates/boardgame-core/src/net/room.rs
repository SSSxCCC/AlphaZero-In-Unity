//! Room life-cycle owned by the Rust core: UDP multicast discovery, TCP star
//! topology through the host, host election, reconnect and an event queue the
//! UI (or a headless server) drains.

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::net::UdpSocket as TokioUdpSocket;
use tokio::sync::mpsc;

use super::protocol::{Announce, Msg, decode, decode_announce, encode, encode_announce};

pub const DISCOVERY_PORT: u16 = 45678;
pub const DISCOVERY_GROUP: &str = "239.255.0.1";
/// Preferred TCP port for the host, so clients behind NAT (e.g. the Android
/// emulator's slirp) can join by address without receiving multicast.
pub const HOST_TCP_PORT: u16 = 45679;

/// Log to stderr and, on platforms that expose a home directory (Android),
/// append the same line to `bg_net.log` so headless devices keep diagnostics.
fn nlog(msg: &str) -> bool {
    eprintln!("[net] {msg}");
    // Android app-private external dir first: readable through adb without root.
    let mut bases: Vec<String> = vec!["/sdcard/Android/data/com.sssxccc.boardgame/files".into()];
    for dir in ["HOME", "TMPDIR"] {
        if let Ok(base) = std::env::var(dir) {
            bases.push(base);
        }
    }
    let mut ok = false;
    for base in bases {
        use std::io::Write;
        let path = format!("{base}/bg_net.log");
        if let Some(parent) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let _ = writeln!(f, "{msg}");
            ok = true;
        }
    }
    ok
}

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
    /// Our own peer id; used to drop self-connections on the host listener.
    my: u32,
    is_host: bool,
    game_started: bool,
    /// Game tag of the started game; late joiners get a Start message too.
    game: String,
    was_connected: bool,
    /// Set by leave(): stops the reconnect loops.
    stopped: bool,
    /// Client side: true while the TCP link to the host is down (after having
    /// been up), false again once reconnected. UI shows "peer offline".
    link_down: bool,
    /// Client side: true while join attempts keep failing (stale or dead
    /// host), so the UI can say so instead of looking unresponsive.
    join_failed: bool,
    host_peer_id: u32,
    host_addr: Option<SocketAddr>,
    host_port: u16,
    listen_port: u16,
    discovered: HashMap<u32, (Announce, SocketAddr, Instant)>,
    connected: HashMap<u32, String>,
    /// Peer ids that have connected at least once; a full room allows only
    /// these back (strangers are refused).
    known: HashSet<u32>,
    /// Our seat (1 = creator slot / black, 2 = client slot / white). Stored on
    /// the person so promotion, demotion and reconnects never swap colours.
    seat: u8,
    /// Host-assigned seats for connected peers (peer -> seat); freed on leave
    /// so a vacant slot can be reused by its holder or a fresh joiner.
    peer_seats: HashMap<u32, u8>,
    /// Host mode: one writer task per peer, tagged with the connection
    /// generation that owns the entry (reconnect race guard).
    writers: HashMap<u32, (mpsc::UnboundedSender<String>, u64)>,
    /// Client mode: writer for the link to the host.
    client_writer: Option<mpsc::UnboundedSender<String>>,
    /// Monotonic id per client connect task; `client_gen` marks which task
    /// currently owns `client_writer`.
    conn_seq: u64,
    client_gen: u64,
    /// Number of live client connect tasks. The link flag flips only when the
    /// last one dies, so a stale duplicate connection tearing down does not
    /// raise a false "peer offline" while another connection is alive.
    conns: i64,
    /// Set when election (not create_room) made us host. A promoted client
    /// keeps watching for its original host: when the host returns and
    /// announces, the promoted side rejoins it and demotes itself.
    promoted: bool,
    /// True while a demote-rejoin connect attempt is in flight.
    rejoin_pending: bool,
    udp: Option<Arc<TokioUdpSocket>>,
    broadcast_on: bool,
    snapshot_fn: Option<SnapshotFn>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
    /// On-device diagnostics: discovery socket port and send/recv counters.
    discovery_bound: u16,
    send_ok: u64,
    send_err: u64,
    recv_total: u64,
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
        static HOOK: OnceLock<()> = OnceLock::new();
        HOOK.get_or_init(|| {
            std::panic::set_hook(Box::new(|info| {
                nlog(&format!("panic: {info}"));
            }));
        });
        let (ev_tx, ev_rx) = mpsc::unbounded_channel();
        let mut inner = Inner::default();
        inner.my = my_peer_id;
        Self {
            my_peer_id,
            my_name,
            game,
            inner: Arc::new(Mutex::new(inner)),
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
        for (w, _) in g.writers.values() {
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
        nlog("enter called");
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
        g.stopped = false;
        g.link_down = false;
        g.join_failed = false;
        g.promoted = false;
        g.rejoin_pending = false;
        // leave() aborts connect tasks without their exit handlers running.
        g.conns = 0;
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
            g.seat = 1;
            g.peer_seats.clear();
        }
        self.spawn_tcp_host();
    }

    /// Unicast announcement probe for networks that drop multicast or
    /// broadcast (e.g. the Android emulator's slirp NAT): send our announce
    /// straight to the given address for a dozen seconds. The receiver's
    /// discovery loop treats it like any announce and replies unicast, so
    /// both sides end up discovering each other.
    pub fn probe(&self, ip: String) {
        let inner = self.inner.clone();
        let my = self.my_peer_id;
        let name = self.my_name.clone();
        let game = self.game.clone();
        runtime().spawn(async move {
            let target: std::net::SocketAddr = match format!("{ip}:{DISCOVERY_PORT}").parse() {
                Ok(t) => t,
                Err(_) => return,
            };
            for _ in 0..12 {
                let (ann, udp) = {
                    let g = inner.lock().unwrap();
                    (g.my_announce(my, &name, &game), g.udp.clone())
                };
                if let Some(udp) = udp {
                    let _ = udp.send_to(encode_announce(&ann).as_bytes(), target).await;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });
    }

    /// Last lines of the on-device net log, for debugging where file reads
    /// from adb are not possible.
    pub fn log_tail(&self) -> String {
        let mut bases: Vec<String> = vec!["/sdcard/Android/data/com.sssxccc.boardgame/files".into()];
        for dir in ["HOME", "TMPDIR"] {
            if let Ok(base) = std::env::var(dir) {
                bases.push(base);
            }
        }
        for base in bases {
            let path = format!("{base}/bg_net.log");
            if let Ok(s) = std::fs::read_to_string(&path) {
                let mut lines: Vec<&str> = s
                    .lines()
                    .rev()
                    .filter(|l| !l.starts_with("debug "))
                    .take(8)
                    .collect();
                lines.reverse();
                return lines.join(" | ");
            }
        }
        String::new()
    }

    /// Human-readable discovery diagnostics for on-device debugging.
    pub fn debug(&self) -> String {
        let g = self.inner.lock().unwrap();
        let w = nlog(&format!(
            "debug bound={} send_ok={} send_err={} recv={}",
            g.discovery_bound, g.send_ok, g.send_err, g.recv_total
        ));
        format!(
            "bound={} send_ok={} send_err={} recv={} write={w}",
            g.discovery_bound, g.send_ok, g.send_err, g.recv_total
        )
    }

    /// Connects to the discovered host with the given peer id and keeps the
    /// link alive: retries until the host's TCP port is published, and after a
    /// mid-game link drop reconnects automatically (the host answers a
    /// SnapshotRequest on Welcome, so the client resyncs from its state).
    pub fn join(&self, peer_id: u32) {
        let inner = self.inner.clone();
        let ev = self.ev_tx.clone();
        let peer = self.my_peer_id;
        let name = self.my_name.clone();
        // Tracked so leave() aborts the retry loop and drops the socket.
        let h = runtime().spawn(async move {
            loop {
                if inner.lock().unwrap().stopped {
                    return;
                }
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
                    // Link up and later dropped (or never established): retry.
                    inner.lock().unwrap().join_failed = !ok;
                } else {
                    // No live entry for the host: the room is stale/unreachable.
                    inner.lock().unwrap().join_failed = true;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });
        self.inner.lock().unwrap().tasks.push(h);
    }

    /// Direct TCP join by address, for networks where multicast/broadcast do
    /// not cross the NAT (e.g. the Android emulator's slirp): no discovery
    /// needed, the host listens on [`HOST_TCP_PORT`] as well.
    pub fn join_by_address(&self, ip: String) {
        self.join_by_address_port(ip, HOST_TCP_PORT);
    }

    /// Same as [`Self::join_by_address`] but for hosts whose fixed TCP port
    /// was taken and fell back to an ephemeral one.
    pub fn join_by_address_port(&self, ip: String, port: u16) {
        let inner = self.inner.clone();
        let ev = self.ev_tx.clone();
        let peer = self.my_peer_id;
        let name = self.my_name.clone();
        // Tracked so leave() aborts the retry loop and drops the socket.
        let h = runtime().spawn(async move {
            let addr: std::net::IpAddr = match ip.trim().parse() {
                Ok(a) => a,
                Err(_) => {
                    nlog(&format!("join_by_address bad ip: {ip}"));
                    return;
                }
            };
            nlog(&format!("join_by_address {addr}:{port}"));
            loop {
                if inner.lock().unwrap().stopped {
                    return;
                }
                let ok = connect_client_loop(
                    inner.clone(),
                    ev.clone(),
                    peer,
                    name.clone(),
                    std::net::SocketAddr::new(addr, port),
                    port,
                )
                .await;
                // Link dropped: reconnect (host resyncs us on Welcome).
                inner.lock().unwrap().join_failed = !ok;
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });
        self.inner.lock().unwrap().tasks.push(h);
    }

    /// The TCP port our host listener actually holds (fixed port or the
    /// ephemeral fallback). Tests and same-machine peers need it because the
    /// fixed port may be taken.
    pub fn host_tcp_port(&self) -> u16 {
        self.inner.lock().unwrap().host_port
    }

    /// Host only: start the game for everyone.
    pub fn start_game(&self) {
        if !self.inner.lock().unwrap().is_host {
            return;
        }
        {
            let mut g = self.inner.lock().unwrap();
            g.game_started = true;
            g.game = self.game.clone();
        }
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
            for (w, _) in g.writers.values() {
                let _ = w.send(encode(&msg));
            }
        }
    }

    /// Send our current state to the peers: the host broadcasts to every
    /// writer, a client writes to the host (which applies and relays).
    pub fn push_state(&self) {
        let g = self.inner.lock().unwrap();
        if let Some(f) = &g.snapshot_fn {
            let (board, to_move, outcome) = f();
            let msg = Msg::Snapshot { board, to_move, outcome };
            if g.is_host {
                for (w, _) in g.writers.values() {
                    let _ = w.send(encode(&msg));
                }
            } else if let Some(w) = &g.client_writer {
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

    /// Our seat: assigned once (creator slot 1 / black, client slot 2 / white)
    /// and kept across promotion, demotion and reconnects so stone colours
    /// always stay with the person. 0 while unassigned (before create/join).
    pub fn seat(&self) -> u8 {
        self.inner.lock().unwrap().seat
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

    /// Client side: false while the TCP link to the host is down.
    pub fn link_up(&self) -> bool {
        !self.inner.lock().unwrap().link_down
    }

    /// Client side: true once the TCP link to the host is established
    /// (Welcome received), false before joining or while reconnecting.
    pub fn connected_to_host(&self) -> bool {
        self.inner.lock().unwrap().client_writer.is_some()
    }

    /// Client side: true while join attempts keep failing (dead/stale host).
    pub fn join_failed(&self) -> bool {
        self.inner.lock().unwrap().join_failed
    }

    /// Stops everything.
    pub fn leave(&self) {
        let mut g = self.inner.lock().unwrap();
        g.stopped = true;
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
        // Track the accept task so leave() can abort it (and, via the tasks
        // list, the per-connection handler tasks): dropping the sockets is
        // what makes peers notice the host left.
        let inner = self.inner.clone();
        let ev = self.ev_tx.clone();
        let h = runtime().spawn(async move {
            spawn_tcp_host_loop(inner, ev).await;
        });
        self.inner.lock().unwrap().tasks.push(h);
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

async fn spawn_tcp_host_loop(inner: Arc<Mutex<Inner>>, ev: mpsc::UnboundedSender<NetEvent>) {
    // Prefer a fixed port so NAT clients can join by address; fall back
    // to an ephemeral port when it is taken.
    let listener = match tokio::net::TcpListener::bind(("0.0.0.0", HOST_TCP_PORT)).await {
        Ok(l) => l,
        Err(e) => {
            nlog(&format!("fixed tcp bind failed: {e}; ephemeral"));
            match tokio::net::TcpListener::bind("0.0.0.0:0").await {
                Ok(l) => l,
                Err(_) => return,
            }
        }
    };
    inner.lock().unwrap().host_port = listener.local_addr().unwrap().port();
    loop {
        let accepted = listener.accept().await;
        let Ok((socket, _addr)) = accepted else { return };
        let link_inner = inner.clone();
        let ev2 = ev.clone();
        // Tracked so leave() aborts handlers and their sockets drop (peers
        // see a FIN/RST and raise the offline banner).
        let h = runtime().spawn(async move {
            handle_host_conn(link_inner, ev2, socket).await;
        });
        inner.lock().unwrap().tasks.push(h);
    }
}

fn bind_discovery() -> (Option<Arc<TokioUdpSocket>>, u16) {
    // Preferred path: socket2 with SO_REUSEADDR *before* binding, so several
    // rooms on one host (e.g. two tests, or a leftover process) can share the
    // fixed port; Windows then fans multicast out to every bound socket.
    let fixed: SocketAddr = format!("0.0.0.0:{DISCOVERY_PORT}").parse().unwrap();
    let zero: SocketAddr = "0.0.0.0:0".parse().unwrap();
    let mk = |addr: SocketAddr| -> Option<std::net::UdpSocket> {
        let s = socket2::Socket::new(
            socket2::Domain::IPV4,
            socket2::Type::DGRAM,
            Some(socket2::Protocol::UDP),
        )
        .ok()?;
        s.set_reuse_address(true).ok();
        s.bind(&socket2::SockAddr::from(addr)).ok()?;
        Some(std::net::UdpSocket::from(s))
    };
    let std_sock = match mk(fixed) {
        Some(s) => s,
        None => match mk(zero) {
            Some(s) => {
                nlog("fixed bind failed (socket2); using ephemeral");
                s
            }
            None => {
                // Some platforms (observed on HyperOS: socket() -> EPERM)
                // refuse socket2 creation; fall back to plain std.
                let std_fixed = match std::net::UdpSocket::bind(&fixed) {
                    Ok(s) => s,
                    Err(e1) => match std::net::UdpSocket::bind(&zero) {
                        Ok(s) => {
                            nlog(&format!("fixed bind failed: {e1}; using ephemeral"));
                            s
                        }
                        Err(e2) => {
                            nlog(&format!("udp bind failed: {e1} / {e2}"));
                            return (None, 0);
                        }
                    },
                };
                std_fixed
            }
        },
    };
    let port = std_sock.local_addr().map(|a| a.port()).unwrap_or(0);
    let mut sock = socket2::Socket::from(std_sock);
    sock.set_reuse_address(true).ok();
    sock.set_multicast_loop_v4(true).ok();
    sock.join_multicast_v4(&DISCOVERY_GROUP.parse().unwrap(), &std::net::Ipv4Addr::UNSPECIFIED)
        .ok();
    // Some virtualised networks (e.g. the Android emulator's slirp NAT) do
    // not deliver multicast; limited broadcast is a cheap fallback.
    sock.set_broadcast(true).ok();
    sock.set_nonblocking(true).ok();
    let std_back: std::net::UdpSocket = std::net::UdpSocket::from(sock);
    let async_sock = TokioUdpSocket::from_std(std_back).expect("udp from std");
    (Some(Arc::new(async_sock)), port)
}

async fn discovery_loop(
    inner: Arc<Mutex<Inner>>,
    ev: mpsc::UnboundedSender<NetEvent>,
    my: u32,
    name: String,
    game: String,
) {
    nlog("discovery loop start");
    let (udp, port) = bind_discovery();
    nlog(&format!("discovery bound port={port}"));
    {
        let mut g = inner.lock().unwrap();
        g.udp = udp.clone();
        g.listen_port = port;
        g.discovery_bound = port;
    }
    let Some(udp) = udp else { return };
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
                // unicast reply from whoever holds the fixed port. A host with
                // a full, stable room stops announcing so third parties cannot
                // discover it (and are refused even if they cached it).
                let ann = {
                    let g = inner.lock().unwrap();
                    if g.is_host && !g.connected.is_empty() {
                        continue;
                    }
                    g.my_announce(my, &name, &game)
                };
                let data = encode_announce(&ann);
                let r = udp.send_to(data.as_bytes(), group).await;
                {
                    let mut g = inner.lock().unwrap();
                    if r.is_ok() {
                        g.send_ok += 1;
                    } else {
                        g.send_err += 1;
                    }
                }
                nlog(&format!(
                    "send announce port={port} to {group} ok={}",
                    r.is_ok()
                ));
                // Mirror to limited broadcast for networks that drop multicast.
                let bcast: SocketAddr = "255.255.255.255:45678".parse().unwrap();
                let _ = udp.send_to(data.as_bytes(), bcast).await;
            }
            recv = udp.recv_from(&mut buf) => {
                let Ok((len, from)) = recv else { return };
                let announce = decode_announce(&buf[..len]);
                let Some(a) = announce else { continue };
                {
                    let mut g = inner.lock().unwrap();
                    g.recv_total += 1;
                }
                nlog(&format!(
                    "recv announce peer={} game={} port={} from={}",
                    a.peer_id, a.game, a.port, from
                ));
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
                // Unicast reply to the exact source address so senders that
                // cannot receive our multicast (NAT'd emulator networks, or
                // ephemeral-port senders) still discover us. On a plain LAN
                // this is a harmless duplicate of the multicast announce.
                {
                    let reply = {
                        let g = inner.lock().unwrap();
                        if !g.broadcast_on || (g.is_host && !g.connected.is_empty()) {
                            None
                        } else {
                            let ann = g.my_announce(my, &name, &game);
                            Some((encode_announce(&ann), from))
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
        let (min_alive, is_host, was_connected, has_client, host_addr, host_port, seen_host, promoted, rejoin_pending, other_host) = {
            let mut g = inner.lock().unwrap();
            g.discovered
                .retain(|_, (_, _, t)| now.duration_since(*t) < Duration::from_secs(6));
            let mut alive: Vec<u32> = vec![my];
            let mut seen = false;
            let mut other: Option<SocketAddr> = None;
            for (id, (a, sa, t)) in &g.discovered {
                if now.duration_since(*t) < Duration::from_secs(4) {
                    alive.push(*id);
                    if a.is_host {
                        seen = true;
                        if *id != my && other.is_none() {
                            other = Some(SocketAddr::new(sa.ip(), a.tcp_port));
                        }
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
                g.promoted,
                g.rejoin_pending,
                other,
            )
        };
        // Reconnect after a drop.
        if !is_host && was_connected && !has_client {
            if let Some(addr) = host_addr {
                let target = SocketAddr::new(addr.ip(), host_port);
                let inner2 = inner.clone();
                let ev2 = ev.clone();
                let nm = name.clone();
                let h = runtime().spawn(async move {
                    connect_client_loop(inner2, ev2, my, nm, target, target.port()).await;
                });
                inner.lock().unwrap().tasks.push(h);
            }
        }
        // Promoted client watching for its original host: if a host other
        // than us is announcing again (the dropped host returned), rejoin it
        // and demote. connect_client_loop demotes on Welcome.
        if is_host && promoted && other_host.is_some() && !rejoin_pending {
            let target = *other_host.as_ref().unwrap();
            let inner2 = inner.clone();
            let inner3 = inner.clone();
            let ev2 = ev.clone();
            let nm = name.clone();
            {
                let mut g = inner.lock().unwrap();
                g.rejoin_pending = true;
            }
            let h = runtime().spawn(async move {
                connect_client_loop(inner2, ev2, my, nm, target, target.port()).await;
                let mut g = inner3.lock().unwrap();
                g.rejoin_pending = false;
            });
            inner.lock().unwrap().tasks.push(h);
        }
        // Election: lowest live peer id takes over hosting. We are always
        // alive, so the list is seeded with our own id. Skipped while we
        // already hold a client link (a returned host we rejoined), and
        // while another host is still announcing (otherwise two clients on
        // the same LAN both end up hosting and neither shows a join list).
        if !is_host
            && !has_client
            && other_host.is_none()
            && (was_connected || seen_host)
            && min_alive == Some(my)
        {
            {
                let mut g = inner.lock().unwrap();
                g.is_host = true;
                g.host_peer_id = my;
                g.broadcast_on = true;
                g.promoted = true;
                // We host now: stale "host unreachable" warnings from the
                // dead-host era must not linger on the host view.
                g.join_failed = false;
                g.link_down = false;
            }
            let i2 = inner.clone();
            let e2 = ev.clone();
            let h = runtime().spawn(async move {
                spawn_tcp_host_loop(i2, e2).await;
            });
            inner.lock().unwrap().tasks.push(h);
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
    // Our own client loop can dial our own listener (loopback multicast /
    // address-join): drop the self connection instead of listing ourselves
    // as a peer.
    if peer_id == inner.lock().unwrap().my {
        return;
    }
    // A full, stable room refuses strangers: previously-connected peers may
    // rejoin, everyone else is closed without Welcome.
    let refuse = {
        let g = inner.lock().unwrap();
        !g.connected.is_empty() && !g.known.contains(&peer_id)
    };
    if refuse {
        eprintln!("[net] host refusing stranger {peer_id}");
        let _ = writer.write_all(encode(&Msg::Refuse {}).as_bytes()).await;
        return;
    }
    // Connection generation: tags the writers-map entry so that a duplicate
    // handler for the same peer (reconnect race) can tell whether it still
    // owns the entry at teardown.
    let my_gen = {
        let mut g = inner.lock().unwrap();
        g.conn_seq += 1;
        g.conn_seq
    };
    // Assign a stable seat: slot 1 is the creator's, slot 2 the client's.
    // A vacant slot (holder left) is reused, so a promoted client keeps its
    // seat and a fresh joiner takes the dead host's slot instead of swapping
    // colours mid-game.
    let seat = {
        let mut g = inner.lock().unwrap();
        let taken: Vec<u8> = g.peer_seats.values().copied().collect();
        [1u8, 2u8]
            .into_iter()
            .find(|s| *s != g.seat && !taken.contains(s))
            .unwrap_or(0)
    };
    {
        let mut g = inner.lock().unwrap();
        g.peer_seats.insert(peer_id, seat);
    }
    let _ = writer
        .write_all(encode(&Msg::Welcome { peer_id, seat }).as_bytes())
        .await;

    // Late joiners (or reconnecting clients) must enter the game too: if the
    // game is already running, push Start right after Welcome.
    let (started, game) = {
        let g = inner.lock().unwrap();
        (g.game_started, g.game.clone())
    };
    if started {
        let _ = writer
            .write_all(encode(&Msg::Start { game: game }).as_bytes())
            .await;
    }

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
        g.writers.insert(peer_id, (tx.clone(), my_gen));
        g.connected.insert(peer_id, name.clone());
        g.known.insert(peer_id);
    }
    let mut e = NetEvent::new(EV_PEER_JOINED);
    e.peer_id = peer_id;
    e.name = name;
    let _ = ev.send(e);

    // Send the initial snapshot through the map entry (it must stay the only
    // sender so that leave() clearing the map closes the writer task and the
    // peer sees a TCP FIN for link-down detection).
    {
        let g = inner.lock().unwrap();
        if let Some(f) = &g.snapshot_fn {
            let (board, to_move, outcome) = f();
            if let Some((w, _)) = g.writers.get(&peer_id) {
                eprintln!("[net] host sending initial snapshot to {peer_id}");
                let _ = w.send(encode(&Msg::Snapshot {
                    board,
                    to_move,
                    outcome,
                }));
            }
        }
    }
    drop(tx);

    while let Ok(Some(line)) = lines.next_line().await {
        match decode(&line) {
            Some(Msg::Move { m, hash }) => {
                {
                    let g = inner.lock().unwrap();
                    for (id, (w, _)) in &g.writers {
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
                eprintln!("[net] host got snapshot request");
                let g = inner.lock().unwrap();
                if let Some(f) = &g.snapshot_fn {
                    let (board, to_move, outcome) = f();
                    let payload = encode(&Msg::Snapshot {
                        board,
                        to_move,
                        outcome,
                    });
                    if let Some((w, _)) = g.writers.get(&peer_id) {
                        let _ = w.send(payload);
                    }
                }
            }
            // Client-driven state change (reset / finished game): apply it on
            // the host and relay to the remaining peers.
            Some(Msg::Snapshot {
                board,
                to_move,
                outcome,
            }) => {
                let mut e = NetEvent::new(EV_SNAPSHOT);
                e.board = board.clone();
                e.to_move = to_move;
                e.outcome = outcome.clone();
                let _ = ev.send(e);
                let payload = encode(&Msg::Snapshot {
                    board: board.clone(),
                    to_move,
                    outcome: outcome.clone(),
                });
                {
                    let g = inner.lock().unwrap();
                    for (id, (w, _)) in &g.writers {
                        if *id != peer_id {
                            let _ = w.send(payload.clone());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Only tear down the peer entry if it is still OUR writer: a duplicate
    // handler for the same peer (reconnect race) may own the entry now, and
    // removing it would half-close the live connection and raise a false
    // "peer left"/offline.
    let owned = {
        let mut g = inner.lock().unwrap();
        let owned = g
            .writers
            .get(&peer_id)
            .map(|(_, gen)| *gen == my_gen)
            .unwrap_or(false);
        if owned {
            g.writers.remove(&peer_id);
            g.connected.remove(&peer_id);
            g.peer_seats.remove(&peer_id);
        }
        owned
    };
    eprintln!("[net] host conn ended peer={peer_id} owned={owned} gen={my_gen}");
    if owned {
        let mut e = NetEvent::new(EV_PEER_LEFT);
        e.peer_id = peer_id;
        let _ = ev.send(e);
    }
}

/// Loopback fallback for announced IPs that are not directly reachable
/// because the host lives behind a NAT to this machine (emulator slirp).
/// Loopback addresses need no fallback.
fn fallback_target(ip: IpAddr, port: u16) -> Option<SocketAddr> {
    if ip.is_loopback() {
        None
    } else {
        Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port))
    }
}

/// Locate an adb binary without requiring it on PATH (emulator testing
/// machines often install it under a vendor SDK folder).
fn adb_exe() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("ADB_PATH") {
        if !p.trim().is_empty() && std::path::Path::new(&p).exists() {
            return Some(p.into());
        }
    }
    for var in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Ok(p) = std::env::var(var) {
            let cand = std::path::Path::new(&p).join("platform-tools").join(if cfg!(windows) { "adb.exe" } else { "adb" });
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    if let Ok(p) = std::env::var("LOCALAPPDATA") {
        let cand = std::path::Path::new(&p)
            .join("Android")
            .join("Sdk")
            .join("platform-tools")
            .join(if cfg!(windows) { "adb.exe" } else { "adb" });
        if cand.exists() {
            return Some(cand);
        }
    }
    if let Ok(p) = std::env::var("PATH") {
        for dir in p.split(if cfg!(windows) { ';' } else { ':' }) {
            if dir.is_empty() {
                continue;
            }
            let cand = std::path::Path::new(dir).join(if cfg!(windows) { "adb.exe" } else { "adb" });
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

/// Register `adb forward tcp:<port> tcp:<port>` so the loopback fallback
/// reaches a guest-side room listener. Emulator serials win over others so
/// the room host on the emulator is preferred. Once per port per process.
fn adb_forward_once(port: u16) {
    static DONE: OnceLock<Mutex<HashSet<u16>>> = OnceLock::new();
    let done = DONE.get_or_init(|| Mutex::new(HashSet::new()));
    {
        let mut d = done.lock().unwrap();
        if !d.insert(port) {
            return;
        }
    }
    let Some(exe) = adb_exe() else { return };
    let mut serials: Vec<String> = Vec::new();
    if let Ok(out) = std::process::Command::new(&exe).args(["devices"]).output() {
        for line in String::from_utf8_lossy(&out.stdout).lines().skip(1) {
            let line = line.trim();
            if line.is_empty() || !line.ends_with("device") && !line.contains("device ") {
                continue;
            }
            let serial = line.split_whitespace().next().unwrap_or("").to_string();
            if serial.is_empty() {
                continue;
            }
            if serial.starts_with("emulator-") {
                serials.insert(0, serial);
            } else {
                serials.push(serial);
            }
        }
    }
    if serials.is_empty() {
        let _ = std::process::Command::new(&exe)
            .args(["forward", &format!("tcp:{port}"), &format!("tcp:{port}")])
            .output();
        return;
    }
    for serial in &serials {
        let ok = std::process::Command::new(&exe)
            .args(["-s", serial, "forward", &format!("tcp:{port}"), &format!("tcp:{port}")])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            return;
        }
    }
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
    let stream = match stream {
        Ok(s) => s,
        // The announced IP can be NATed to this very machine: the Android
        // emulator's slirp forwards the guest's announce with the host's own
        // LAN IP as source, so a client on the host machine dials an address
        // where nothing listens. The room's TCP port on this machine (reached
        // via loopback) is the reachable path; if loopback also fails, ask
        // adb to forward the port into the guest and retry on the next round.
        Err(_) => match fallback_target(addr.ip(), port) {
            Some(f) => match TcpStream::connect(f).await {
                Ok(s) => s,
                Err(_) => {
                    adb_forward_once(port);
                    return false;
                }
            },
            None => {
                adb_forward_once(port);
                return false;
            }
        },
    };
    let my_gen = {
        let mut g = inner.lock().unwrap();
        g.was_connected = true;
        g.conn_seq += 1;
        g.conns += 1;
        g.conn_seq
    };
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
    {
        let mut g = inner.lock().unwrap();
        g.client_writer = Some(tx);
        g.client_gen = my_gen;
    }

    let mut lines = BufReader::new(reader).lines();
    let mut refused = false;
    while let Ok(Some(line)) = lines.next_line().await {
        match decode(&line) {
            Some(Msg::Welcome { seat, .. }) => {
                {
                    let mut g = inner.lock().unwrap();
                    g.link_down = false;
                    g.join_failed = false;
                    g.seat = seat;
                    // Demote: election had made us host; the original host is
                    // back and we rejoin it as a client.
                    if g.is_host && g.promoted {
                        g.is_host = false;
                        g.promoted = false;
                        g.broadcast_on = false;
                    }
                }
                eprintln!("[net] client got Welcome, requesting snapshot");
                let _ = host_tx.send(encode(&Msg::SnapshotRequest));
            }
            Some(Msg::Refuse) => {
                // Full room: report failure so the UI says so; the caller's
                // retry loop keeps trying in case a seat frees up.
                eprintln!("[net] client refused by full host");
                refused = true;
                break;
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
                eprintln!("[net] client got snapshot");
                let mut e = NetEvent::new(EV_SNAPSHOT);
                e.board = board.clone();
                e.to_move = to_move;
                e.outcome = outcome.clone();
                let _ = ev.send(e);
            }
            _ => {}
        }
    }
    let conns_now = {
        let mut g = inner.lock().unwrap();
        // Only the connection that currently owns the client writer clears it;
        // the link flag drops only when the last live connection dies.
        if g.client_gen == my_gen {
            g.client_writer = None;
        }
        if g.conns > 0 {
            g.conns -= 1;
        }
        if g.conns == 0 {
            g.link_down = true;
        }
        g.conns
    };
    eprintln!(
        "[net] client read loop ended peer={peer} conns={conns_now} gen={my_gen}"
    );
    !refused
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_target_only_for_non_loopback() {
        assert_eq!(
            fallback_target(IpAddr::V4(Ipv4Addr::new(192, 168, 31, 34)), 45679),
            Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 45679))
        );
        assert_eq!(fallback_target(IpAddr::V4(Ipv4Addr::LOCALHOST), 45679), None);
    }

    async fn wait_for<T>(mut f: impl FnMut() -> Option<T>) -> T {
        // 40s budget: election/promotion timing is flaky under full-suite CPU
        // load (TESTING.md flaky note).
        for _ in 0..400 {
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
    async fn client_state_relayed_by_host() {
        // A client's reset/finished state must reach the other peers via the
        // host: a.push_state() -> host applies and relays -> b sees it.
        let host = RoomClient::new(50, "H3".to_string(), "relay2-test".to_string());
        let a = RoomClient::new(60, "A".to_string(), "relay2-test".to_string());
        let b = RoomClient::new(70, "B".to_string(), "relay2-test".to_string());
        host.enter();
        a.enter();
        b.enter();
        host.create_room();
        host.set_snapshot_provider(|| (vec![0u8; 225], 1, None));
        a.set_snapshot_provider(|| {
            (vec![0u8; 225], 2, Some("draw".to_string()))
        });
        b.set_snapshot_provider(|| (vec![0u8; 225], 1, None));

        let hosts = wait_for(|| a.discovered_hosts().first().cloned()).await;
        a.join(hosts.peer_id);
        b.join(hosts.peer_id);
        wait_for(|| (host.connected_peers().len() >= 2).then_some(())).await;

        a.push_state();
        // Only a's pushed state carries an outcome; earlier sync snapshots
        // from the host do not, so this identifies the relayed event.
        let ev = wait_for(|| {
            b.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_SNAPSHOT && e.outcome.is_some())
        })
        .await;
        assert_eq!(ev.to_move, 2, "relayed state must carry the pushed turn");

        host.leave();
        a.leave();
        b.leave();
    }

    #[tokio::test]
    async fn late_join_receives_game_start() {
        // A client that joins after the game started must still enter it.
        let host = RoomClient::new(100, "H5".to_string(), "latejoin-test".to_string());
        let peer = RoomClient::new(110, "P5".to_string(), "latejoin-test".to_string());
        host.enter();
        host.create_room();
        host.start_game();

        peer.enter();
        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        peer.join(hosts.peer_id);
        let ev = wait_for(|| {
            peer.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_GAME_START)
        })
        .await;
        assert_eq!(ev.seat, 2, "late joiner takes seat 2");

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn client_exit_and_rejoin_resumes_play() {
        // A client that exits entirely (app closed) must be able to come
        // back: on rejoin it resyncs and both sides can keep playing.
        let host = RoomClient::new(160, "H8".to_string(), "state-test".to_string());
        let peer = RoomClient::new(170, "P8".to_string(), "state-test".to_string());
        host.enter();
        host.create_room();
        host.set_snapshot_provider(|| (vec![0u8; 225], 1, None));
        peer.enter();
        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        eprintln!("[t] discovered");
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        eprintln!("[t] connected");

        // Host plays; peer receives the move.
        host.send_move(5, 111);
        wait_for(|| {
            peer.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_REMOTE_MOVE)
        })
        .await;
        eprintln!("[t] first move received");

        // Client exits; host drops it.
        peer.leave();
        wait_for(|| (host.connected_peers().is_empty()).then_some(())).await;
        eprintln!("[t] host saw peer leave");

        // Client returns and rejoins: resync snapshot, then play resumes
        // in both directions.
        peer.enter();
        let hosts2 = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        eprintln!("[t] rediscovered");
        peer.join(hosts2.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        eprintln!("[t] rejoined");
        assert!(peer.link_up(), "rejoined client link must be up");
        tokio::time::sleep(std::time::Duration::from_millis(600)).await;
        let all = peer.drain_events();
        eprintln!(
            "[t] post-rejoin event kinds: {:?}",
            all.iter().map(|e| e.kind).collect::<Vec<_>>()
        );
        let ev = all
            .into_iter()
            .find(|e| e.kind == EV_SNAPSHOT)
            .expect("rejoin must resync a snapshot");
        assert!(!ev.board.is_empty(), "rejoin must resync a snapshot");

        host.send_move(6, 222);
        wait_for(|| {
            peer.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_REMOTE_MOVE)
        })
        .await;
        peer.send_move(7, 333);
        wait_for(|| {
            host.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_REMOTE_MOVE)
        })
        .await;

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn host_rejoin_resumes_play() {
        // Host drops entirely and comes back: clients reconnect on their own
        // and play resumes in both directions.
        let host = RoomClient::new(180, "H9".to_string(), "hostback-test".to_string());
        let peer = RoomClient::new(190, "P9".to_string(), "hostback-test".to_string());
        host.enter();
        peer.enter();
        host.create_room();
        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;

        host.leave();
        wait_for(|| (!peer.link_up()).then_some(())).await;

        host.enter();
        host.create_room();
        wait_for(|| peer.link_up().then_some(())).await;
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;

        host.send_move(8, 444);
        wait_for(|| {
            peer.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_REMOTE_MOVE)
        })
        .await;
        peer.send_move(9, 555);
        wait_for(|| {
            host.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_REMOTE_MOVE)
        })
        .await;

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn host_return_demotes_promoted_client() {
        // Host drops -> client is promoted. Original host returns and hosts
        // again -> the promoted client must rejoin it and demote, so both
        // end up connected to the returning host.
        let host = RoomClient::new(300, "R1".to_string(), "demote-test".to_string());
        let peer = RoomClient::new(310, "R2".to_string(), "demote-test".to_string());
        host.enter();
        peer.enter();
        host.set_snapshot_provider(|| (vec![0u8; 225], 1, None));
        host.create_room();
        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;

        host.leave();
        wait_for(|| (peer.is_host()).then_some(())).await;
        eprintln!("[t] peer promoted");

        let back = RoomClient::new(320, "R3".to_string(), "demote-test".to_string());
        back.enter();
        back.create_room();
        eprintln!("[t] back hosting");
        wait_for(|| (!back.connected_peers().is_empty()).then_some(())).await;
        eprintln!("[t] peer rejoined back");
        assert!(!peer.is_host(), "rejoined client must demote");
        assert!(peer.link_up(), "rejoined client link must be up");

        host.leave();
        back.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn host_leave_stops_announcements() {
        // When the host leaves the room it must stop announcing, so the room
        // disappears from other instances' discovery lists (stale entries
        // expire within a few seconds).
        let host = RoomClient::new(200, "HA".to_string(), "bcast-stop-test".to_string());
        let peer = RoomClient::new(210, "PA".to_string(), "bcast-stop-test".to_string());
        host.enter();
        peer.enter();
        host.create_room();
        wait_for(|| peer.discovered_hosts().first().cloned()).await;

        host.leave();
        wait_for(|| (peer.discovered_hosts().is_empty()).then_some(())).await;

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn duplicate_client_connections_keep_link_up() {
        // Reconnect race: the join loop and the health tick can both spawn a
        // client connection. When the stale one dies it must NOT flip the link
        // flag while a live connection remains (otherwise the UI shows the
        // reconnecting banner even though the game link is fine).
        let host = RoomClient::new(140, "H7".to_string(), "dup-test".to_string());
        let peer = RoomClient::new(150, "P7".to_string(), "dup-test".to_string());
        host.enter();
        peer.enter();
        host.create_room();
        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        eprintln!("[t] discovered");
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        eprintln!("[t] connected");

        // Second, duplicate connection while the first is still alive.
        let info = hosts.clone();
        let inner2 = peer.inner.clone();
        let ev2 = peer.ev_tx.clone();
        let ip: std::net::IpAddr = info.addr.parse().unwrap();
        let addr = SocketAddr::new(ip, info.tcp_port);
        runtime().spawn(async move {
            connect_client_loop(inner2, ev2, 150, "P7".to_string(), addr,
                info.tcp_port)
            .await;
        });
        // The stale connection's writer task dies once its sender is
        // replaced, half-closing it; let the whole race settle.
        tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
        assert!(peer.link_up(), "live duplicate connection must keep link up");
        assert_eq!(host.connected_peers().len(), 1, "host sees exactly one link");

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn client_stays_online_after_game_start() {
        // Repro of the reported bug: with two clients, once the host starts
        // the game the client must keep reporting its link up (no reconnect
        // banner in the UI).
        let host = RoomClient::new(120, "H6".to_string(), "keepalive-test".to_string());
        let peer = RoomClient::new(130, "P6".to_string(), "keepalive-test".to_string());
        host.enter();
        peer.enter();
        host.create_room();
        host.set_snapshot_provider(|| (vec![0u8; 225], 1, None));
        peer.set_snapshot_provider(|| (vec![0u8; 225], 2, None));

        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        host.start_game();
        wait_for(|| {
            peer.drain_events()
                .into_iter()
                .any(|e| e.kind == EV_GAME_START)
                .then_some(())
        })
        .await;
        // Span a couple of UI poll cycles; the link must still be up.
        tokio::time::sleep(std::time::Duration::from_millis(800)).await;
        assert!(peer.link_up(), "client link must stay up after game start");
        assert_eq!(host.connected_peers().len(), 1, "host must keep the peer");

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn client_link_down_and_auto_reconnect() {
        let host = RoomClient::new(80, "H4".to_string(), "linkdown-test".to_string());
        let peer = RoomClient::new(90, "P4".to_string(), "linkdown-test".to_string());
        host.enter();
        peer.enter();
        host.create_room();

        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        eprintln!("[t] discovered");
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        eprintln!("[t] connected");
        assert!(peer.link_up(), "link must be up while connected");

        // Sudden host drop: the client must notice (link_down) ...
        host.leave();
        wait_for(|| (!peer.link_up()).then_some(())).await;
        eprintln!("[t] link down observed");

        // ... and reconnect automatically once the host comes back.
        host.enter();
        host.create_room();
        wait_for(|| peer.link_up().then_some(())).await;
        eprintln!("[t] reconnected");

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn client_connected_to_host_flag() {
        let host = RoomClient::new(95, "H5".to_string(), "connflag-test".to_string());
        let peer = RoomClient::new(96, "P5".to_string(), "connflag-test".to_string());
        host.enter();
        peer.enter();
        host.create_room();
        assert!(!peer.connected_to_host(), "flag must stay false before joining");

        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        peer.join(hosts.peer_id);
        wait_for(|| peer.connected_to_host().then_some(())).await;
        assert!(peer.connected_to_host(), "flag must be set once joined");
        assert_eq!(host.connected_peers().len(), 1);

        // Host drop clears the flag so the UI can show a disconnected state.
        host.leave();
        wait_for(|| (!peer.connected_to_host()).then_some(())).await;
        assert!(!peer.connected_to_host());

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn peer_not_promoted_while_host_announces() {
        // Two clients on one LAN: the lower peer id must not self-promote
        // while another host is still announcing, otherwise both end up
        // hosting and neither shows a join list.
        let host = RoomClient::new(50, "H6".to_string(), "no-double-host".to_string());
        let peer = RoomClient::new(40, "P6".to_string(), "no-double-host".to_string());
        host.enter();
        host.create_room();
        peer.enter();

        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        assert_eq!(hosts.peer_id, 50);
        // Span several election ticks.
        for _ in 0..3 {
            tokio::time::sleep(std::time::Duration::from_millis(2000)).await;
        }
        assert!(!peer.is_host(), "peer must stay a client while the host lives");
        assert_eq!(peer.discovered_hosts().len(), 1);
        assert_eq!(host.connected_peers().len(), 0);

        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        assert_eq!(host.connected_peers().len(), 1);

        host.leave();
        peer.leave();
    }

    #[tokio::test]
    async fn seats_stay_with_people_across_promotion() {
        // Reported bug: host A (black) closes, client B (white) gets promoted
        // and a fresh client C joins — colours must stay with the people:
        // B keeps white (seat 2), C takes the vacant slot (seat 1, black).
        let host = RoomClient::new(70, "H7".to_string(), "seat-stable".to_string());
        let peer = RoomClient::new(80, "P7".to_string(), "seat-stable".to_string());
        host.enter();
        peer.enter();
        host.create_room();
        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        peer.join(hosts.peer_id);
        wait_for(|| (peer.seat() != 0).then_some(())).await;
        assert_eq!(host.seat(), 1);
        assert_eq!(peer.seat(), 2);

        // Host drops: the client is promoted but must KEEP its seat.
        host.leave();
        wait_for(|| (!peer.link_up()).then_some(())).await;
        wait_for(|| peer.is_host().then_some(())).await;
        assert_eq!(peer.seat(), 2, "promoted client keeps its seat");

        // A fresh client joins the promoted host and takes the dead slot.
        let third = RoomClient::new(90, "T7".to_string(), "seat-stable".to_string());
        third.enter();
        let hosts3 = wait_for(|| third.discovered_hosts().first().cloned()).await;
        third.join(hosts3.peer_id);
        wait_for(|| (third.seat() != 0).then_some(())).await;
        assert_eq!(third.seat(), 1, "fresh joiner takes the vacant slot");
        assert_eq!(peer.seat(), 2, "promoted host keeps its seat");

        host.leave();
        peer.leave();
        third.leave();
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

    #[tokio::test]
    async fn two_games_on_one_host_stay_isolated() {
        // Two rooms with different game tags on one machine must not see or
        // join each other; the second host falls back to an ephemeral TCP
        // port and its client still joins via discovery.
        let ha = RoomClient::new(700, "HA".to_string(), "game-a".to_string());
        let hb = RoomClient::new(710, "HB".to_string(), "game-b".to_string());
        let ca = RoomClient::new(720, "CA".to_string(), "game-a".to_string());
        let cb = RoomClient::new(730, "CB".to_string(), "game-b".to_string());
        for c in [&ha, &hb, &ca, &cb] {
            c.enter();
        }
        ha.create_room();
        hb.create_room();

        let hosts_a = wait_for(|| ca.discovered_hosts().first().cloned()).await;
        let hosts_b = wait_for(|| cb.discovered_hosts().first().cloned()).await;
        assert_eq!(hosts_a.peer_id, 700, "a's client sees only game-a hosts");
        assert_eq!(hosts_b.peer_id, 710, "b's client sees only game-b hosts");
        assert_eq!(ca.discovered_hosts().len(), 1);
        assert_eq!(cb.discovered_hosts().len(), 1);

        ca.join(hosts_a.peer_id);
        cb.join(hosts_b.peer_id);
        wait_for(|| (!ha.connected_peers().is_empty()).then_some(())).await;
        wait_for(|| (!hb.connected_peers().is_empty()).then_some(())).await;
        assert_eq!(ha.connected_peers(), vec![720]);
        assert_eq!(hb.connected_peers(), vec![730]);

        ha.send_move(11, 101);
        hb.send_move(22, 202);
        wait_for(|| {
            ca.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_REMOTE_MOVE)
                .map(|e| e.m)
        })
        .await;
        let mv_b = wait_for(|| {
            cb.drain_events()
                .into_iter()
                .find(|e| e.kind == EV_REMOTE_MOVE)
                .map(|e| e.m)
        })
        .await;
        assert_eq!(mv_b, 22);
        // Cross-talk check: a's client must not receive b's move.
        for _ in 0..10 {
            let evs: Vec<_> = ca
                .drain_events()
                .into_iter()
                .filter(|e| e.kind == EV_REMOTE_MOVE)
                .collect();
            assert!(evs.iter().all(|e| e.m == 11), "no cross-talk into game-a");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        ha.leave();
        hb.leave();
        ca.leave();
        cb.leave();
    }

    #[tokio::test]
    async fn full_room_refuses_strangers_and_hides_itself() {
        // With a peer connected the host stops announcing (room invisible) and
        // refuses a stranger that dials in; once the peer leaves the room
        // becomes visible again.
        let host = RoomClient::new(80, "H4".to_string(), "full-test".to_string());
        let peer = RoomClient::new(90, "A4".to_string(), "full-test".to_string());
        let stranger = RoomClient::new(100, "X".to_string(), "full-test".to_string());
        host.enter();
        peer.enter();
        stranger.enter();
        host.create_room();

        let hosts = wait_for(|| peer.discovered_hosts().first().cloned()).await;
        eprintln!("[t] full: discovered");
        peer.join(hosts.peer_id);
        wait_for(|| (!host.connected_peers().is_empty()).then_some(())).await;
        eprintln!("[t] full: peer joined");

        // The stranger dials the host directly (cached address/port): refused.
        stranger.join_by_address_port("127.0.0.1".to_string(), host.host_tcp_port());
        wait_for(|| stranger.join_failed().then_some(())).await;
        eprintln!("[t] full: stranger refused");
        assert_eq!(host.connected_peers(), vec![90], "stranger must not join");

        // Host stops announcing while full: the stranger sees no hosts.
        tokio::time::sleep(Duration::from_secs(7)).await;
        eprintln!(
            "[t] full: sleep done, hosts={:?}",
            stranger
                .discovered_hosts()
                .iter()
                .map(|h| h.peer_id)
                .collect::<Vec<_>>()
        );
        assert!(
            stranger.discovered_hosts().is_empty(),
            "full host must not announce"
        );

        // Peer leaves: the room becomes visible again.
        peer.leave();
        wait_for(|| host.connected_peers().is_empty().then_some(()))
            .await;
        eprintln!("[t] full: peer left");
        let hosts2 = wait_for(|| stranger.discovered_hosts().first().cloned()).await;
        assert_eq!(hosts2.peer_id, 80);

        host.leave();
        stranger.leave();
    }
}
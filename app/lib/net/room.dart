import 'dart:async';
import 'dart:io';

import 'discovery.dart';
import 'tcp_link.dart';

/// A host seen on the LAN via UDP announcements.
class DiscoveredHost {
  DiscoveredHost(this.announce, this.addr);

  DiscoveredHost._(this.announce, this.addr, this.lastSeen);

  Announce announce;
  final InternetAddress addr;
  DateTime lastSeen = DateTime.now();
}

/// Orchestrates room life-cycle: discovery, host/client roles, game
/// message relay, reconnect and host migration (lowest peer id wins).
class RoomController {
  RoomController({
    required this.myPeerId,
    required this.myName,
    required this.game,
    required void Function() onChange,
    required void Function(int seat) onGameStart,
    required Map<String, dynamic> Function() currentSnapshot,
    required void Function(Map<String, dynamic>) onResync,
  })  : _onChange = onChange,
        _onGameStart = onGameStart,
        _currentSnapshot = currentSnapshot,
        _onResync = onResync;

  final int myPeerId;
  final String myName;
  final String game;
  final void Function() _onChange;
  final void Function(int seat) _onGameStart;
  final Map<String, dynamic> Function() _currentSnapshot;
  final void Function(Map<String, dynamic>) _onResync;

  /// Moves received from peers, as (move, senderHash).
  final StreamController<(int, int)> _remoteMoves =
      StreamController<(int, int)>.broadcast();
  Stream<(int, int)> get remoteMoves => _remoteMoves.stream;

  bool isHost = false;
  bool gameStarted = false;
  bool _wasConnected = false;
  int? _hostPeerId;
  InternetAddress? _hostAddr;
  int _hostTcpPort = 0;

  final Map<int, DiscoveredHost> _discovered = <int, DiscoveredHost>{};
  final Map<int, String> _connectedPeers = <int, String>{};

  TcpHost? _tcpHost;
  TcpLink? _clientLink;
  Discovery? _discovery;
  Timer? _housekeeping;
  Timer? _reconnect;

  List<DiscoveredHost> get discoveredHosts {
    final now = DateTime.now();
    return _discovered.values
        .where((d) => d.announce.isHost && now.difference(d.lastSeen) < const Duration(seconds: 4))
        .toList()
      ..sort((a, b) => a.announce.name.compareTo(b.announce.name));
  }

  List<int> get connectedPeerIds => _connectedPeers.keys.toList();

  Future<void> enter() async {
    _discovery = Discovery(onAnnounce: _onAnnounce);
    await _discovery!.start();
    _housekeeping = Timer.periodic(const Duration(seconds: 2), (_) {
      _pruneStale();
      _maybePromoteToHost();
    });
    _reconnect = Timer.periodic(const Duration(seconds: 2), (_) => _tryReconnect());
    _onChange();
  }

  Future<void> createRoom() async {
    isHost = true;
    _hostPeerId = myPeerId;
    _tcpHost = TcpHost(
      onPeer: _onHostPeer,
      onPeerClosed: _onHostPeerClosed,
    );
    await _tcpHost!.start();
    _discovery!.startBroadcasting(_myAnnounce);
    _onChange();
  }

  Announce _myAnnounce() => Announce(
        name: myName,
        peerId: myPeerId,
        game: game,
        tcpPort: _tcpHost?.port ?? 0,
        isHost: isHost,
        hostPeerId: isHost ? myPeerId : (_hostPeerId ?? myPeerId),
        port: _discovery?.listenPort ?? kDiscoveryPort,
      );

  Future<void> join(DiscoveredHost d) async {
    isHost = false;
    _hostPeerId = d.announce.peerId;
    _hostAddr = d.addr;
    _hostTcpPort = d.announce.tcpPort;
    await _connect(_hostAddr!, _hostTcpPort);
    _onChange();
  }

  Future<void> _connect(InternetAddress addr, int port) async {
    await _clientLink?.close();
    try {
      final link = await connectToHost(addr, port, myPeerId, myName,
          onClosed: _onClientClosed);
      _clientLink = link;
      _wasConnected = true;
      link.messages.listen(_onClientMessage);
    } catch (_) {
      _clientLink = null;
    }
  }

  void _onAnnounce(Announce a, InternetAddress from) {
    if (a.peerId == myPeerId) return;
    final existing = _discovered[a.peerId];
    final lastSeen = existing?.lastSeen ?? DateTime.now();
    _discovered[a.peerId] = DiscoveredHost._(a, from, lastSeen);
    if (a.isHost) {
      final changedHost = _hostPeerId != a.peerId;
      _hostPeerId = a.peerId;
      _hostAddr = from;
      _hostTcpPort = a.tcpPort;
      if (!isHost && changedHost && _clientLink != null) {
        // Host migrated while we were connected: switch over.
        _connect(from, a.tcpPort);
      } else if (!isHost && _wasConnected && _clientLink == null) {
        _tryReconnect();
      }
    }
    _onChange();
  }

  void _onHostPeer(int peerId, String name, TcpLink link) {
    _connectedPeers[peerId] = name;
    link.send({'type': 'snapshot', ..._currentSnapshot()});
    link.messages.listen((m) => _onHostMessage(peerId, m));
    _onChange();
  }

  void _onHostMessage(int peerId, Map<String, dynamic> m) {
    switch (m['type']) {
      case 'move':
        // Relay to every other peer.
        _tcpHost?.broadcast(m, exceptPeerId: peerId);
        _remoteMoves.add((m['m'] as int, (m['hash'] as num?)?.toInt() ?? -1));
      case 'snapshotRequest':
        _tcpHost?.sendTo(peerId, {'type': 'snapshot', ..._currentSnapshot()});
      case 'start':
        // Peers may request a restart signal; ignore.
        break;
    }
  }

  void _onHostPeerClosed(int peerId) {
    _connectedPeers.remove(peerId);
    _onChange();
  }

  void _onClientMessage(Map<String, dynamic> m) {
    switch (m['type']) {
      case 'start':
        gameStarted = true;
        _onGameStart(2);
      case 'move':
        _remoteMoves.add((m['m'] as int, (m['hash'] as num?)?.toInt() ?? -1));
      case 'snapshot':
        _onResync(m);
      case 'welcome':
        // Ask for the latest state in case we missed messages.
        _clientLink?.send({'type': 'snapshotRequest'});
    }
    _onChange();
  }

  void _onClientClosed() {
    _clientLink = null;
    _onChange();
    // Host migration: lowest live peer id becomes host.
    _maybePromoteToHost();
  }

  void _tryReconnect() {
    if (isHost || !_wasConnected) return;
    if (_clientLink != null) return;
    final addr = _hostAddr;
    if (addr == null || _hostTcpPort == 0) return;
    _connect(addr, _hostTcpPort);
  }

  void _maybePromoteToHost() {
    if (isHost) return;
    final now = DateTime.now();
    final alive = <int>[
      myPeerId,
      ..._discovered.values
          .where((d) => now.difference(d.lastSeen) < const Duration(seconds: 4))
          .map((d) => d.announce.peerId),
      ..._connectedPeers.keys,
    ]..sort();
    if (alive.first == myPeerId) {
      isHost = true;
      _hostPeerId = myPeerId;
      _tcpHost = TcpHost(onPeer: _onHostPeer, onPeerClosed: _onHostPeerClosed);
      _tcpHost!.start().then((_) => _onChange());
      _discovery!.startBroadcasting(_myAnnounce);
      _onChange();
    }
  }

  void _pruneStale() {
    final now = DateTime.now();
    _discovered.removeWhere(
        (_, d) => now.difference(d.lastSeen) > const Duration(seconds: 6));
    _onChange();
  }

  /// Host only: start the game for everyone.
  void startGame() {
    if (!isHost) return;
    gameStarted = true;
    _tcpHost?.broadcast({'type': 'start', 'game': game});
    _onGameStart(1);
  }

  /// Game wire: send our move to peers (host relays, client sends to host).
  void sendMove(int m, int hash) {
    final msg = {'type': 'move', 'm': m, 'hash': hash};
    if (isHost) {
      _tcpHost?.broadcast(msg);
    } else {
      _clientLink?.send(msg);
    }
  }

  void requestSnapshot() {
    if (isHost) {
      _tcpHost?.broadcast({'type': 'snapshot', ..._currentSnapshot()});
    } else {
      _clientLink?.send({'type': 'snapshotRequest'});
    }
  }

  Future<void> leave() async {
    _housekeeping?.cancel();
    _reconnect?.cancel();
    _discovery?.stopBroadcasting();
    await _clientLink?.close();
    await _tcpHost?.stop();
    _clientLink = null;
    _tcpHost = null;
    isHost = false;
    gameStarted = false;
    _connectedPeers.clear();
  }

  Future<void> dispose() async {
    await leave();
    await _discovery?.dispose();
    await _remoteMoves.close();
  }
}

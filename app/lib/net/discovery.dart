import 'dart:async';
import 'dart:convert';
import 'dart:io';

/// UDP discovery: every peer joins the multicast group and listens on the
/// discovery port (or an ephemeral fallback); hosts announce every second.
const int kDiscoveryPort = 45678;
const String kDiscoveryGroup = '239.255.0.1';

/// One-second heartbeat announcing a peer/room on the LAN.
class Announce {
  const Announce({
    required this.name,
    required this.peerId,
    required this.game,
    required this.tcpPort,
    required this.isHost,
    required this.hostPeerId,
    required this.port,
  });

  final String name;
  final int peerId;
  final String game;
  final int tcpPort;
  final bool isHost;
  final int hostPeerId;

  /// UDP listen port of the announcing peer (may differ from 45678 when the
  /// fixed port is taken, e.g. two instances on one machine).
  final int port;

  Map<String, dynamic> toJson() => {
        'type': 'announce',
        'name': name,
        'peerId': peerId,
        'game': game,
        'tcpPort': tcpPort,
        'isHost': isHost,
        'hostPeerId': hostPeerId,
        'port': port,
      };

  static Announce? tryParse(String raw) {
    try {
      final j = jsonDecode(raw) as Map<String, dynamic>;
      if (j['type'] != 'announce') return null;
      return Announce(
        name: j['name'] as String,
        peerId: j['peerId'] as int,
        game: j['game'] as String,
        tcpPort: j['tcpPort'] as int,
        isHost: j['isHost'] as bool,
        hostPeerId: j['hostPeerId'] as int,
        port: (j['port'] as num?)?.toInt() ?? kDiscoveryPort,
      );
    } catch (_) {
      return null;
    }
  }
}

/// Listens for LAN announcements and (when hosting) broadcasts its own.
class Discovery {
  Discovery({required void Function(Announce announce, InternetAddress from) onAnnounce})
      : _onAnnounce = onAnnounce;

  final void Function(Announce, InternetAddress) _onAnnounce;
  RawDatagramSocket? _socket;
  Timer? _timer;
  Announce Function()? _makeAnnounce;

  /// The UDP port this peer listens on.
  int listenPort = kDiscoveryPort;

  Future<void> start() async {
    try {
      _socket = await RawDatagramSocket.bind(InternetAddress.anyIPv4, kDiscoveryPort);
      listenPort = kDiscoveryPort;
    } on SocketException {
      // Fixed port taken (e.g. second instance on this machine): use an
      // ephemeral port and announce it so hosts can reply directly.
      _socket = await RawDatagramSocket.bind(InternetAddress.anyIPv4, 0);
      listenPort = _socket!.port;
    }
    _socket!.multicastLoopback = true;
    _socket!.joinMulticast(InternetAddress(kDiscoveryGroup));
    _socket!.listen((event) {
      if (event != RawSocketEvent.read) return;
      final dg = _socket!.receive();
      if (dg == null) return;
      final a = Announce.tryParse(utf8.decode(dg.data));
      if (a == null) return;
      // Beacon addressed to a different UDP port than ours: reply with a
      // unicast beacon so the sender's peer can hear us too.
      if (a.port != listenPort) {
        final make = _makeAnnounce;
        if (make != null) {
          _socket!.send(utf8.encode(jsonEncode(make())), dg.address, dg.port);
        }
      }
      _onAnnounce(a, dg.address);
    });
  }

  /// Broadcast [makeAnnounce]() once per second until stopped.
  void startBroadcasting(Announce Function() make) {
    _makeAnnounce = make;
    _timer?.cancel();
    _sendNow();
    _timer = Timer.periodic(const Duration(seconds: 1), (_) => _sendNow());
  }

  void _sendNow() {
    final s = _socket;
    final make = _makeAnnounce;
    if (s == null || make == null) return;
    s.send(utf8.encode(jsonEncode(make())), InternetAddress(kDiscoveryGroup),
        kDiscoveryPort);
  }

  void stopBroadcasting() {
    _timer?.cancel();
    _makeAnnounce = null;
  }

  Future<void> dispose() async {
    _timer?.cancel();
    _socket?.close();
  }
}
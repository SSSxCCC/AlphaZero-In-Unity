import 'dart:async';
import 'dart:convert';
import 'dart:io';

/// UDP discovery port: every peer listens here, hosts broadcast every second.
const int kDiscoveryPort = 45678;

/// One-second heartbeat announcing a peer/room on the LAN.
class Announce {
  const Announce({
    required this.name,
    required this.peerId,
    required this.game,
    required this.tcpPort,
    required this.isHost,
    required this.hostPeerId,
  });

  final String name;
  final int peerId;
  final String game;
  final int tcpPort;
  final bool isHost;
  final int hostPeerId;

  Map<String, dynamic> toJson() => {
        'type': 'announce',
        'name': name,
        'peerId': peerId,
        'game': game,
        'tcpPort': tcpPort,
        'isHost': isHost,
        'hostPeerId': hostPeerId,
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

  Future<void> start() async {
    _socket = await RawDatagramSocket.bind(InternetAddress.anyIPv4, kDiscoveryPort);
    _socket!.broadcastEnabled = true;
    _socket!.listen((event) {
      if (event != RawSocketEvent.read) return;
      final dg = _socket!.receive();
      if (dg == null) return;
      final a = Announce.tryParse(utf8.decode(dg.data));
      if (a != null) _onAnnounce(a, dg.address);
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
    s.send(utf8.encode(jsonEncode(make())), InternetAddress.anyIPv4, kDiscoveryPort);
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
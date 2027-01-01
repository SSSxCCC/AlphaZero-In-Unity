import 'dart:async';
import 'dart:convert';
import 'dart:io';

/// Newline-delimited JSON over a TCP socket.
class TcpLink {
  TcpLink(Socket socket, {void Function()? onClosed})
      : _socket = socket,
        _onClosed = onClosed {
    _sub = socket.listen(_onData,
        onDone: () {
          _closed = true;
          _onClosed?.call();
          _controller.close();
        },
        onError: (_) {});
  }

  final Socket _socket;
  final void Function()? _onClosed;
  late final StreamSubscription<List<int>> _sub;
  final StreamController<Map<String, dynamic>> _controller =
      StreamController<Map<String, dynamic>>.broadcast();
  final List<int> _buf = <int>[];
  bool _closed = false;

  Stream<Map<String, dynamic>> get messages => _controller.stream;
  bool get isOpen => !_closed;

  void send(Map<String, dynamic> message) {
    if (_closed) return;
    _socket.add(utf8.encode('${jsonEncode(message)}\n'));
  }

  void _onData(List<int> chunk) {
    _buf.addAll(chunk);
    while (true) {
      final nl = _buf.indexOf(0x0a); // '\n'
      if (nl < 0) return;
      final line = utf8.decode(_buf.sublist(0, nl));
      _buf.removeRange(0, nl + 1);
      try {
        _controller.add(jsonDecode(line) as Map<String, dynamic>);
      } catch (_) {
        // skip malformed line
      }
    }
  }

  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    await _sub.cancel();
    await _socket.close();
    _controller.close();
  }
}

Future<TcpLink> connectToHost(
  InternetAddress host,
  int port,
  int myPeerId,
  String myName, {
  void Function()? onClosed,
}) async {
  final socket = await Socket.connect(host, port);
  final link = TcpLink(socket, onClosed: onClosed);
  link.send({'type': 'hello', 'peerId': myPeerId, 'name': myName});
  return link;
}

/// Host side: accepts peers, identifies them by their hello message.
class TcpHost {
  TcpHost({
    required void Function(int peerId, String name, TcpLink link) onPeer,
    required void Function(int peerId) onPeerClosed,
  })  : _onPeer = onPeer,
        _onPeerClosed = onPeerClosed;

  final void Function(int, String, TcpLink) _onPeer;
  final void Function(int) _onPeerClosed;

  ServerSocket? _server;
  final Map<int, _Conn> _peers = <int, _Conn>{};

  int get port => _server?.port ?? 0;

  Future<void> start() async {
    _server = await ServerSocket.bind(InternetAddress.anyIPv4, 0);
    _server!.listen((socket) {
      final conn = _Conn();
      final link = TcpLink(socket, onClosed: () {
        final id = conn.peerId;
        if (id != null && _peers[id] == conn) {
          _peers.remove(id);
          _onPeerClosed(id);
        }
      });
      link.messages.listen((m) {
        if (m['type'] == 'hello' && conn.peerId == null) {
          conn.peerId = m['peerId'] as int;
          conn.name = m['name'] as String;
          conn.link = link;
          _peers[conn.peerId!] = conn;
          link.send({'type': 'welcome', 'peerId': conn.peerId});
          _onPeer(conn.peerId!, conn.name, link);
        }
      });
    });
  }

  void broadcast(Map<String, dynamic> message, {int? exceptPeerId}) {
    for (final c in _peers.values) {
      if (c.peerId == exceptPeerId) continue;
      c.link?.send(message);
    }
  }

  void sendTo(int peerId, Map<String, dynamic> message) {
    _peers[peerId]?.link?.send(message);
  }

  List<int> get peerIds => _peers.keys.toList();

  Future<void> stop() async {
    for (final c in _peers.values) {
      await c.link?.close();
    }
    _peers.clear();
    await _server?.close();
  }
}

class _Conn {
  int? peerId;
  String name = '';
  TcpLink? link;
}

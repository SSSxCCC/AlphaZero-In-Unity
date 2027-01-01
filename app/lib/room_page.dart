import 'dart:async';
import 'dart:io';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import 'bridge/api.dart';
import 'bridge/net/room.dart';
import 'game_page.dart';
import 'net_session.dart';

/// LAN room screen: create a room (host) or join a discovered host,
/// then start the game for everyone. All room logic (discovery, relay,
/// election, reconnect) lives in the Rust core; this page only polls
/// [NetGame] and renders its state.
class RoomPage extends StatefulWidget {
  const RoomPage({super.key, required this.game});

  final String game;

  @override
  State<RoomPage> createState() => _RoomPageState();
}

String _gameLabel(String g) => g == 'gomoku' ? '五子棋' : g;

class _RoomPageState extends State<RoomPage> {
  final int _myPeerId = Random().nextInt(0x7fffffff);
  late final String _myName;
  NetGame? _room;
  Timer? _poll;
  List<HostInfo> _hosts = const [];
  List<int> _connected = const [];
  bool _isHost = false;
  bool _started = false;
  bool _entered = false;
  NetBoardSession? _net;

  @override
  void initState() {
    super.initState();
    _myName = Platform.localHostname;
    // Created synchronously so it stays on the test's clock; _refresh no-ops
    // until the Rust room client is ready.
    _poll = Timer.periodic(const Duration(milliseconds: 250), (_) => _refresh());
    _init();
  }

  Future<void> _init() async {
    try {
      final room = await NetGame.newInstance(
          myPeerId: _myPeerId, myName: _myName, game: widget.game);
      _room = room;
      await room.enter();
      debugPrint('room ready peer=$_myPeerId');
    } catch (e, st) {
      debugPrint('room init error: $e\n$st');
    }
  }

  Future<void> _refresh() async {
    final room = _room;
    if (room == null || !mounted) return;
    try {
      await room.drain();
      final started = await room.gameStarted();
      final hosts = await room.discoveredHosts();
      final connected = await room.connectedPeers();
      final isHost = await room.isHost();
      if (!mounted) return;
      setState(() {
        _hosts = hosts;
        _connected = connected;
        _isHost = isHost;
        _started = started;
      });
      if (started && !_entered) {
        _entered = true;
        _enterGame();
      }
    } catch (e, st) {
      debugPrint('refresh error: $e\n$st');
    }
  }

  Future<void> _enterGame() async {
    final room = _room;
    if (room == null || !mounted) return;
    final net = NetBoardSession(room);
    _net = net;
    net.notifier.addListener(() {
      if (mounted) setState(() {});
    });
    await net.snapshot();
    if (!mounted) return;
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => GomokuPage(
          createSession: () async => net,
          externalUpdates: net.notifier,
          titlePrefix: '${_gameLabel(widget.game)} · 联机',
        ),
      ),
    );
  }

  @override
  void dispose() {
    _poll?.cancel();
    _room?.leave();
    _net?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final room = _room;
    return Scaffold(
      appBar: AppBar(title: Text('局域网房间 · ${_gameLabel(widget.game)}')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              _isHost ? '你是主机（$_myName），等待玩家加入…' : '发现的主机：',
              style: const TextStyle(fontSize: 16),
            ),
            const SizedBox(height: 8),
            if (!_isHost)
              ..._hosts.map(
                (h) => ListTile(
                  title: Text(h.name),
                  subtitle: Text(h.addr),
                  trailing: FilledButton(
                    onPressed: room == null ? null : () => room.join(peerId: h.peerId),
                    child: const Text('加入'),
                  ),
                ),
              ),
            if (_isHost) ...[
              Text('已加入：${_connected.length} 人'),
              ..._connected.map((id) => ListTile(title: Text('玩家 #$id'))),
              const SizedBox(height: 12),
              FilledButton(
                onPressed: (_connected.isEmpty || _started || room == null)
                    ? null
                    : () => room.startGame(),
                child: Text(_started ? '游戏进行中' : '开始游戏'),
              ),
            ],
            const Spacer(),
            OutlinedButton(
              onPressed: (_isHost || room == null) ? null : () => room.createRoom(),
              child: const Text('创建房间（主机）'),
            ),
          ],
        ),
      ),
    );
  }
}
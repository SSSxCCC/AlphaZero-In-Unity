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

String _gameLabel(String g) {
  switch (g) {
    case 'gomoku':
      return '五子棋';
    case 'connect4':
      return '四子棋';
    case 'reversi':
      return '黑白棋';
    default:
      return g;
  }
}

class _RoomPageState extends State<RoomPage> {
  final int _myPeerId = Random().nextInt(0x7fffffff);
  late final String _myName;
  final TextEditingController _probeCtl = TextEditingController();
  NetGame? _room;
  Timer? _poll;
  List<HostInfo> _hosts = const [];
  List<int> _connected = const [];
  bool _isHost = false;
  String _err = '';
  String _dbg = '';
  bool _ready = false;
  bool _started = false;
  bool _entered = false;
  /// Client side: join attempts keep failing (dead/stale host).
  bool _joinFailed = false;
  /// Client side: TCP link to the host is currently up.
  bool _online = false;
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
      final dg = await RawDatagramSocket.bind(InternetAddress.anyIPv4, 0);
      dg.close();
    } catch (e) {
      if (mounted) setState(() => _err = 'dart udp: $e');
    }
    () async {
      try {
        final s = await RawSocket.connect('192.168.31.1', 80)
            .timeout(const Duration(seconds: 2));
        s.close();
        if (mounted) setState(() => _err = (_err.isEmpty ? '' : '$_err | ') + 'tcp ok');
      } catch (e) {
        if (mounted) setState(() => _err = (_err.isEmpty ? '' : '$_err | ') + 'tcp: $e');
      }
    }();
    try {
      final room = await NetGame.newInstance(
          myPeerId: _myPeerId, myName: _myName, game: widget.game);
      _room = room;
      await room.enter();
      debugPrint('room ready peer=$_myPeerId');
      if (mounted) setState(() => _ready = true);
    } catch (e, st) {
      debugPrint('room init error: $e\n$st');
      if (mounted) setState(() => _err = 'init: $e');
    }
  }

  Future<void> _refresh() async {
    final room = _room;
    if (room == null || !mounted) return;
    try {
      await room.drain();
      // Remote moves are applied inside Rust by drain(); nudge the UI so the
      // game page redraws with the fresh snapshot.
      final net = _net;
      if (net != null) {
        await net.snapshot();
      }
      final started = await room.gameStarted();
      final hosts = await room.discoveredHosts();
      final connected = await room.connectedPeers();
      final isHost = await room.isHost();
      final joinFailed = await room.joinFailed();
      final online = await room.connectedToHost();
      final dbg = await room.debug();
      final tail = await room.logTail();
      if (!mounted) return;
      setState(() {
        _hosts = hosts;
        _connected = connected;
        _isHost = isHost;
        _started = started;
        _joinFailed = joinFailed;
        _online = online;
        _dbg = tail.isEmpty ? dbg : '$dbg  tail: $tail';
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
    _probeCtl.dispose();
    _room?.leave();
    _net?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final room = _room;
    final scheme = Theme.of(context).colorScheme;
    Widget card(Widget child, Color bg) => Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: scheme.outlineVariant),
      ),
      child: child,
    );
    return Scaffold(
      appBar: AppBar(title: Text('局域网房间 · ${_gameLabel(widget.game)}')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Status card.
            card(
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    _isHost ? '你是主机（$_myName），等待玩家加入…' : '发现的主机：',
                    style: const TextStyle(fontSize: 16),
                  ),
                  if (_ready)
                    const Text('就绪',
                        style: TextStyle(color: Colors.green, fontSize: 12)),
                  if (_err.isNotEmpty)
                    Text(_err, style: const TextStyle(color: Colors.red, fontSize: 12)),
                  if (_joinFailed && !_isHost)
                    const Text(
                      '主机未响应（可能已离开或房间已关闭），自动重试中…',
                      style: TextStyle(color: Colors.orange, fontSize: 12),
                    ),
                  if (_started && !_isHost)
                    Padding(
                      padding: const EdgeInsets.only(top: 8),
                      child: FilledButton.tonal(
                        onPressed: _enterGame,
                        child: const Text('返回对局'),
                      ),
                    ),
                  if (_dbg.isNotEmpty)
                    Text(_dbg, style: const TextStyle(color: Colors.grey, fontSize: 12)),
                ],
              ),
              scheme.surfaceContainerHigh,
            ),
            // Create-room card first: below the fold on short windows the
            // button used to be easy to miss, leaving two clients staring at
            // an empty discovery list with nobody hosting.
            if (!_isHost)
              card(
                OutlinedButton(
                  onPressed: room == null ? null : () => room.createRoom(),
                  child: const Text('创建房间（主机）'),
                ),
                scheme.surfaceContainerHigh,
              ),
            // Discovery list card (client) / connected players card (host).
            if (!_isHost)
              card(
                _online && !_started
                    ? Padding(
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        child: Row(
                          children: [
                            const Icon(Icons.wifi, color: Colors.green),
                            const SizedBox(width: 8),
                            const Expanded(
                              child: Text(
                                '已连接主机，等待主机开始游戏…',
                                style: TextStyle(color: Colors.green),
                              ),
                            ),
                          ],
                        ),
                      )
                    : _hosts.isEmpty
                    ? Padding(
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        child: Row(
                          children: [
                            Icon(Icons.wifi_tethering_off,
                                color: scheme.onSurfaceVariant),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                '暂未发现主机。对方点「创建房间（主机）」后会出现在这里；'
                                '也可在下方按地址直连。',
                                style: TextStyle(color: scheme.onSurfaceVariant),
                              ),
                            ),
                          ],
                        ),
                      )
                    : Column(
                        children: _hosts
                            .map((h) => ListTile(
                                  title: Text(h.name),
                                  subtitle: Text(h.addr),
                                  trailing: FilledButton(
                                    onPressed: room == null
                                        ? null
                                        : () => room.join(peerId: h.peerId),
                                    child: const Text('加入'),
                                  ),
                                ))
                            .toList(),
                      ),
                scheme.surfaceContainerHighest,
              ),
            if (_isHost)
              card(
                Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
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
                ),
                scheme.surfaceContainerHighest,
              ),
            // Manual address card.
            card(
              Row(
                children: [
                  Expanded(
                    child: TextField(
                      controller: _probeCtl,
                      decoration: const InputDecoration(
                        hintText: '主机地址，如 192.168.31.34',
                        border: OutlineInputBorder(),
                        isDense: true,
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  OutlinedButton(
                    onPressed: (room == null || _probeCtl.text.trim().isEmpty)
                        ? null
                        : () {
                            // Direct TCP join (fixed host port): works even when
                            // multicast/broadcast do not cross NAT (emulator slirp).
                            room.joinByAddress(ip: _probeCtl.text.trim());
                            room.probe(ip: _probeCtl.text.trim());
                          },
                    child: const Text('按地址连接'),
                  ),
                ],
              ),
              scheme.surfaceContainerHigh,
            ),
          ],
        ),
      ),
    );
  }
}
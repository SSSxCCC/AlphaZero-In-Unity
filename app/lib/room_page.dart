import 'dart:io';
import 'dart:math';

import 'package:material_ui/material_ui.dart';

import 'bridge/api.dart';
import 'game_page.dart';
import 'net/room.dart';
import 'net_session.dart';

/// LAN room screen: create a room (host) or join a discovered host,
/// then start the game for everyone.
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
  late final RoomController _room;
  GomokuSession? _gomoku;
  Snapshot? _latest;
  NetworkSession? _net;

  @override
  void initState() {
    super.initState();
    _myName = Platform.localHostname;
    _room = RoomController(
      myPeerId: _myPeerId,
      myName: _myName,
      game: widget.game,
      onChange: () {
        if (mounted) setState(() {});
      },
      onGameStart: _enterGame,
      currentSnapshot: _currentSnapshot,
      onResync: (m) => _net?.resync(m),
    );
    _room.enter();
    _initSession();
  }

  Future<void> _initSession() async {
    _gomoku = await GomokuSession.newInstance();
    await _gomoku!.snapshot();
  }

  Map<String, dynamic> _currentSnapshot() {
    final s = _latest;
    if (s == null) {
      return {'board': List.filled(225, 0), 'toMove': 1, 'outcome': null};
    }
    return {'board': s.board.toList(), 'toMove': s.toMove, 'outcome': s.outcome};
  }

  Future<void> _enterGame(int seat) async {
    final gomoku = _gomoku;
    if (gomoku == null || !mounted) return;
    final net = NetworkSession(
      session: gomoku,
      mySeat: seat,
      remoteMoves: _room.remoteMoves,
      sendMove: _room.sendMove,
      onDesync: _room.requestSnapshot,
    );
    _net = net;
    net.notifier.addListener(() {
      _latest = net.notifier.value;
    });
    _latest = await net.snapshot();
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
    _room.dispose();
    _net?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final hosts = _room.discoveredHosts;
    final connected = _room.connectedPeerIds;
    return Scaffold(
      appBar: AppBar(title: Text('局域网房间 · ${_gameLabel(widget.game)}')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              _room.isHost ? '你是主机（$_myName），等待玩家加入…' : '发现的主机：',
              style: const TextStyle(fontSize: 16),
            ),
            const SizedBox(height: 8),
            if (!_room.isHost)
              ...hosts.map(
                (h) => ListTile(
                  title: Text(h.announce.name),
                  subtitle: Text(h.addr.address),
                  trailing: FilledButton(
                    onPressed: () => _room.join(h),
                    child: const Text('加入'),
                  ),
                ),
              ),
            if (_room.isHost) ...[
              Text('已加入：${connected.length} 人'),
              ...connected.map((id) => ListTile(title: Text('玩家 #$id'))),
              const SizedBox(height: 12),
              FilledButton(
                onPressed: connected.isEmpty || _room.gameStarted
                    ? null
                    : _room.startGame,
                child: Text(_room.gameStarted ? '游戏进行中' : '开始游戏'),
              ),
            ],
            if (!_room.isHost && _room.connectedPeerIds.isNotEmpty == false)
              const SizedBox.shrink(),
            const Spacer(),
            OutlinedButton(
              onPressed: _room.isHost ? null : _room.createRoom,
              child: const Text('创建房间（主机）'),
            ),
          ],
        ),
      ),
    );
  }
}
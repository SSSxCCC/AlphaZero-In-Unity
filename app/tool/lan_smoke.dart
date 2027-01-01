import 'dart:async';
import 'dart:io';

import 'package:boardgame/net/room.dart';

Future<void> main() async {
  Map<String, dynamic> snap() =>
      {'board': List.filled(225, 0), 'toMove': 1, 'outcome': null};
  final host = RoomController(
    myPeerId: 10,
    myName: 'H',
    game: 'gomoku',
    onChange: () => print('host change'),
    onGameStart: (s) => print('host game seat $s'),
    currentSnapshot: snap,
    onResync: (m) => print('host resync'),
  );
  final peer = RoomController(
    myPeerId: 20,
    myName: 'P',
    game: 'gomoku',
    onChange: () => print('peer change'),
    onGameStart: (s) => print('peer game seat $s'),
    currentSnapshot: snap,
    onResync: (m) => print('peer resync'),
  );
  await host.enter();
  await peer.enter();
  await host.createRoom();
  for (var i = 0; i < 20 && peer.discoveredHosts.isEmpty; i++) {
    await Future.delayed(const Duration(milliseconds: 200));
  }
  print('discovered: ${peer.discoveredHosts.length}');
  await peer.join(peer.discoveredHosts.first);
  for (var i = 0; i < 20 && host.connectedPeerIds.isEmpty; i++) {
    await Future.delayed(const Duration(milliseconds: 100));
  }
  print('connected: ${host.connectedPeerIds}');
  host.startGame();
  await Future.delayed(const Duration(milliseconds: 400));
  final inc = peer.remoteMoves.first;
  host.sendMove(57, 123);
  final e = await inc.timeout(const Duration(seconds: 3), onTimeout: () => (-1, -1));
  print('relay: $e');
  await host.dispose();
  await peer.dispose();
  exit(0);
}
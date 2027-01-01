import 'package:flutter_test/flutter_test.dart';

import 'package:boardgame/net/room.dart';

Map<String, dynamic> emptySnapshot() =>
    {'board': List.filled(225, 0), 'toMove': 1, 'outcome': null};

void main() {
  test('discover, join, host starts game, moves relay', () async {
    final seats = <String, int>{};
    RoomController mk(int id, String name) => RoomController(
          myPeerId: id,
          myName: name,
          game: 'gomoku',
          onChange: () {},
          onGameStart: (s) => seats[name] = s,
          currentSnapshot: emptySnapshot,
          onResync: (_) {},
        );

    final host = mk(10, 'H');
    final peer = mk(20, 'P');
    await host.enter();
    await peer.enter();
    await host.createRoom();

    for (var i = 0; i < 20 && peer.discoveredHosts.isEmpty; i++) {
      await Future.delayed(const Duration(milliseconds: 200));
    }
    expect(peer.discoveredHosts, isNotEmpty, reason: 'peer should see host');

    await peer.join(peer.discoveredHosts.first);
    for (var i = 0; i < 20 && host.connectedPeerIds.isEmpty; i++) {
      await Future.delayed(const Duration(milliseconds: 100));
    }
    expect(host.connectedPeerIds, contains(20));

    host.startGame();
    await Future.delayed(const Duration(milliseconds: 400));
    expect(seats['H'], 1);
    expect(seats['P'], 2);

    final incoming = peer.remoteMoves.first;
    host.sendMove(57, 123);
    expect(await incoming.timeout(const Duration(seconds: 3)), (57, 123));

    await host.dispose();
    await peer.dispose();
  });

  test('host drops: lowest peer id takes over hosting', () async {
    final seats = <String, int>{};
    RoomController mk(int id, String name) => RoomController(
          myPeerId: id,
          myName: name,
          game: 'gomoku',
          onChange: () {},
          onGameStart: (s) => seats[name] = s,
          currentSnapshot: emptySnapshot,
          onResync: (_) {},
        );

    final host = mk(10, 'H');
    final peer = mk(20, 'P');
    await host.enter();
    await peer.enter();
    await host.createRoom();

    for (var i = 0; i < 20 && peer.discoveredHosts.isEmpty; i++) {
      await Future.delayed(const Duration(milliseconds: 200));
    }
    await peer.join(peer.discoveredHosts.first);
    for (var i = 0; i < 20 && host.connectedPeerIds.isEmpty; i++) {
      await Future.delayed(const Duration(milliseconds: 100));
    }
    expect(peer.isHost, isFalse);

    await host.dispose(); // host leaves the LAN

    for (var i = 0; i < 60 && !peer.isHost; i++) {
      await Future.delayed(const Duration(milliseconds: 250));
    }
    expect(peer.isHost, isTrue, reason: 'survivor should promote itself');

    await peer.dispose();
  });
}
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated_io.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:boardgame/bridge/api.dart';
import 'package:boardgame/bridge/frb_generated.dart';
import 'package:boardgame/bridge/net/room.dart';

void main() {
  setUpAll(() {
    RustLib.init(
        externalLibrary:
            ExternalLibrary.open('../target/debug/boardgame_core.dll'));
  });

  test('rust net bridge: discover, join, connect', () async {
    final host = await NetGame.newInstance(
        myPeerId: 101, myName: 'H', game: 'bridge-test');
    final peer = await NetGame.newInstance(
        myPeerId: 202, myName: 'P', game: 'bridge-test');
    host.enter();
    peer.enter();
    host.createRoom();

    final seen = <HostInfo>[];
    for (var i = 0; i < 100 && seen.isEmpty; i++) {
      final hosts = await peer.discoveredHosts();
      if (hosts.isNotEmpty) seen.addAll(hosts);
      await Future.delayed(const Duration(milliseconds: 100));
    }
    expect(seen, isNotEmpty, reason: 'peer discovers host');
    final h = seen.first;
    print('seen: ${h.name} ${h.addr}:${h.tcpPort}');

    await peer.join(peerId: h.peerId);
    for (var i = 0; i < 100; i++) {
      final conn = await host.connectedPeers();
      if (conn.contains(202)) break;
      await Future.delayed(const Duration(milliseconds: 100));
    }
    final conn = await host.connectedPeers();
    expect(conn, contains(202), reason: 'host sees peer connected');

    host.leave();
    peer.leave();
  });
}
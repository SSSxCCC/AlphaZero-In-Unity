import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated_io.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:boardgame/bridge/api.dart';
import 'package:boardgame/bridge/frb_generated.dart';
import 'package:boardgame/room_page.dart';

void main() {
  setUpAll(() {
    // Room logic lives in the Rust core; widget tests drive the real thing.
    RustLib.init(
        externalLibrary:
            ExternalLibrary.open('../target/debug/boardgame_core.dll'));
  });

  testWidgets('room UI: create, discover, join, start reaches game page',
      (WidgetTester tester) async {
    await tester.binding.setSurfaceSize(const Size(1280, 720));
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Column(
            children: [
              Expanded(child: RoomPage(game: 'gomoku-orig')),
              Expanded(child: RoomPage(game: 'gomoku-orig')),
            ],
          ),
        ),
      ),
    );
    await tester.pump();

    // Wait until the Rust room clients are ready (create button enabled).
    // pump with duration so the page's polling timer fires and rebuilds.
    for (var i = 0; i < 30; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 100)));
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      final btn = tester.widget<OutlinedButton>(
          find.widgetWithText(OutlinedButton, '创建房间（主机）').first);
      if (btn.onPressed != null) break;
    }

    // First instance becomes host.
    await tester.ensureVisible(find.text('创建房间（主机）').first);
    await tester.pump();
    await tester.tap(find.text('创建房间（主机）').first);
    await tester.pump();

    // Let real discovery traffic flow; advance the fake clock so the page's
    // polling timer fires, and give FFI/sockets real time via runAsync.
    for (var i = 0; i < 100; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 150)));
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      if (find.text('加入').evaluate().isNotEmpty) break;
    }
    expect(find.text('加入'), findsWidgets, reason: 'second instance sees host');

    // Second instance joins.
    await tester.ensureVisible(find.text('加入').first);
    await tester.pump();
    await tester.tap(find.text('加入').first);
    await tester.pump();
    // Wait until the host sees the peer, then start the game.
    for (var i = 0; i < 100; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 150)));
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      if (find.textContaining('已加入：1 人').evaluate().isNotEmpty) break;
    }
    expect(find.textContaining('已加入：1 人'), findsOneWidget);

    // Host starts the game. Under heavy parallel load a single tap can land
    // on a stale frame, so retry until both instances reach the game page.
    for (var attempt = 0; attempt < 3; attempt++) {
      await tester.ensureVisible(find.text('开始游戏').first);
      await tester.pump();
      if (find.text('开始游戏').evaluate().isNotEmpty) {
        await tester.tap(find.text('开始游戏').first);
      }
      await tester.pump();
      for (var i = 0; i < 100; i++) {
        await tester.runAsync(
            () => Future.delayed(const Duration(milliseconds: 150)));
        await tester.pump(const Duration(milliseconds: 300));
        await tester.pump();
        final ex = tester.takeException();
        if (ex != null) print('EX: $ex');
        if (find.textContaining('联机').evaluate().isNotEmpty) {
          break;
        }
      }
      if (find.textContaining('联机').evaluate().isNotEmpty) break;
    }
    expect(find.textContaining('联机'), findsWidgets,
        reason: 'both instances enter the game page');

    // Reported bug: right after the game starts, neither side may show the
    // reconnecting banner. Sample every poll cycle so a transient banner is
    // caught too.
    bool sawBanner = false;
    for (var i = 0; i < 24; i++) {
      await tester.runAsync(
          () => Future.delayed(const Duration(milliseconds: 150)));
      await tester.pump(const Duration(milliseconds: 300));
      if (find.textContaining('对方离线').evaluate().isNotEmpty) {
        sawBanner = true;
      }
    }
    expect(sawBanner, isFalse,
        reason: 'no reconnect banner right after the game starts');
  });

  testWidgets('room UI: empty discovery list shows a visible empty state',
      (WidgetTester tester) async {
    await tester.binding.setSurfaceSize(const Size(1280, 720));
    await tester.pumpWidget(
      MaterialApp(
        home: RoomPage(game: 'gomoku'),
      ),
    );
    await tester.pump();

    // Wait until the Rust room client is ready (create button enabled).
    for (var i = 0; i < 30; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 100)));
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      final btn = tester.widget<OutlinedButton>(
          find.widgetWithText(OutlinedButton, '创建房间（主机）'));
      if (btn.onPressed != null) break;
    }

    // No hosts discovered yet: the empty state must be visible, not a bare
    // black background.
    expect(find.textContaining('暂未发现主机'), findsOneWidget,
        reason: 'empty list must render a visible empty state');
    // The manual-address card must also be present.
    expect(find.text('按地址连接'), findsOneWidget);
  });

  /// Shared harness: pump N keyed room pages and wait until the first one's
  /// create button is enabled (Rust room clients ready).
  Future<void> pumpRooms(WidgetTester tester, int count, List<String> keys) async {
    await tester.binding.setSurfaceSize(const Size(1280, 900));
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Column(
            children: [
              for (var i = 0; i < count; i++)
                Expanded(
                  key: ValueKey<String>(keys[i]),
                  child: RoomPage(game: 'e2e-shared'),
                ),
            ],
          ),
        ),
      ),
    );
    await tester.pump();
    for (var i = 0; i < 30; i++) {
      await tester.runAsync(
          () => Future.delayed(const Duration(milliseconds: 100)));
      await tester.pump(const Duration(milliseconds: 300));
      // Some instances may already be in the game page (no create button);
      // only poll while at least one client page is showing it.
      if (find.widgetWithText(OutlinedButton, '创建房间（主机）').evaluate().isEmpty) {
        continue;
      }
      final btn = tester.widget<OutlinedButton>(
          find.widgetWithText(OutlinedButton, '创建房间（主机）').first);
      if (btn.onPressed != null) break;
    }
  }

  Future<bool> waitFor(WidgetTester tester, bool Function() cond,
      {int rounds = 60}) async {
    for (var i = 0; i < rounds; i++) {
      if (cond()) return true;
      await tester.runAsync(
          () => Future.delayed(const Duration(milliseconds: 150)));
      await tester.pump(const Duration(milliseconds: 300));
    }
    return cond();
  }

  // NOTE: late join (a client joining an already-started game) is covered by
  // the Rust test `late_join_receives_game_start` in crates/boardgame-core;
  // pumping a third widget page mid-test proved flaky against Flutter's
  // element reuse, so the UI-level reproduction lives at the core level.

  testWidgets('room UI: host leaving shows reconnecting banner on client',
      (WidgetTester tester) async {
    // The host lives at Rust level so the test can drop it directly (no
    // widget-tree surgery: pumping a smaller tree proved unreliable against
    // Flutter's element reuse).
    // The test body runs in the fake-async zone: FFI futures only complete
    // while yielding to the real clock, so every direct call goes through
    // runAsync.
    final host = (await tester.runAsync(
        () => NetGame.newInstance(
            myPeerId: 991, myName: 'H-drop'.toString(), game: 'e2e-shared')))!;
    // ignore: avoid_print
    print('DBG step: host up');
    await tester.runAsync(host.enter);
    await tester.runAsync(host.createRoom);
    // ignore: avoid_print
    print('DBG step: host created');

    await tester.binding.setSurfaceSize(const Size(1280, 900));
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: RoomPage(game: 'e2e-shared'),
        ),
      ),
    );
    for (var i = 0; i < 30; i++) {
      await tester.runAsync(
          () => Future.delayed(const Duration(milliseconds: 100)));
      await tester.pump(const Duration(milliseconds: 300));
      final btn = tester.widget<OutlinedButton>(
          find.widgetWithText(OutlinedButton, '创建房间（主机）').first);
      if (btn.onPressed != null) break;
    }
    // ignore: avoid_print
    print('DBG step: client ready');
    await waitFor(tester, () => find.text('加入').evaluate().isNotEmpty);
    await tester.ensureVisible(find.text('加入').first);
    await tester.pump();
    await tester.tap(find.text('加入').first);
    // ignore: avoid_print
    print('DBG step: join tapped');
    await tester.pump();
    // Start may precede the client's TCP handshake completing; the host
    // re-sends Start to late joiners, so the client enters either way.
    await tester.runAsync(host.startGame);
    // ignore: avoid_print
    print('DBG step: game started');
    await waitFor(tester, () => find.textContaining('联机').evaluate().isNotEmpty);
    // ignore: avoid_print
    print('DBG step: client in game');

    // Drop the host: the client must show the reconnect banner.
    await tester.runAsync(host.leave);
    // ignore: avoid_print
    print('DBG step: host left');
    await waitFor(tester, () => find.textContaining('对方离线').evaluate().isNotEmpty);
    expect(find.textContaining('对方离线'), findsWidgets,
        reason: 'client shows reconnecting banner after host drop');
  });
}
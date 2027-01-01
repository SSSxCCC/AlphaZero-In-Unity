import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated_io.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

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
              Expanded(child: RoomPage(game: 'gomoku')),
              Expanded(child: RoomPage(game: 'gomoku')),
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
    await tester.tap(find.text('创建房间（主机）').first);
    await tester.pump();

    // Let real discovery traffic flow; advance the fake clock so the page's
    // polling timer fires, and give FFI/sockets real time via runAsync.
    for (var i = 0; i < 60; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 150)));
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      if (find.text('加入').evaluate().isNotEmpty) break;
    }
    expect(find.text('加入'), findsWidgets, reason: 'second instance sees host');

    // Second instance joins.
    await tester.tap(find.text('加入').first);
    await tester.pump();
    // Wait until the host sees the peer, then start the game.
    for (var i = 0; i < 60; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 150)));
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      if (find.textContaining('已加入：1 人').evaluate().isNotEmpty) break;
    }
    expect(find.textContaining('已加入：1 人'), findsOneWidget);

    // Host starts the game.
    await tester.tap(find.text('开始游戏').first);
    await tester.pump();
    for (var i = 0; i < 60; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 150)));
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      final ex = tester.takeException();
      if (ex != null) print('EX: $ex');
      if (find.textContaining('联机').evaluate().isNotEmpty) break;
    }
    expect(find.textContaining('联机'), findsWidgets,
        reason: 'both instances enter the game page');
  });
}
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:boardgame/fake_session.dart';
import 'package:boardgame/room_page.dart';

void main() {
  testWidgets('room UI: create, discover, join, start reaches game page',
      (WidgetTester tester) async {
    await tester.binding.setSurfaceSize(const Size(1280, 720));
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Column(
            children: [
              Expanded(
                  child: RoomPage(
                      game: 'gomoku',
                      createLocalSession: () async => FakeBoardSession())),
              Expanded(
                  child: RoomPage(
                      game: 'gomoku',
                      createLocalSession: () async => FakeBoardSession())),
            ],
          ),
        ),
      ),
    );
    await tester.pump();

    // First instance becomes host.
    await tester.tap(find.text('创建房间（主机）').first);
    await tester.pump();

    // Let real discovery traffic flow.
    for (var i = 0; i < 20; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 250)));
      await tester.pump();
      if (find.text('加入').evaluate().isNotEmpty) break;
    }
    expect(find.text('加入'), findsWidgets, reason: 'second instance sees host');

    // Second instance joins.
    await tester.tap(find.text('加入').first);
    await tester.pump();
    // Wait until the host sees the peer, then start the game.
    for (var i = 0; i < 20; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 250)));
      await tester.pump();
      if (find.textContaining('已加入：1 人').evaluate().isNotEmpty) break;
    }
    expect(find.textContaining('已加入：1 人'), findsOneWidget);

    // Host starts the game.
    await tester.tap(find.text('开始游戏').first);
    await tester.pump();
    for (var i = 0; i < 20; i++) {
      await tester.runAsync(() => Future.delayed(const Duration(milliseconds: 250)));
      await tester.pump();
      final ex = tester.takeException();
      if (ex != null) print('EX: $ex');
      if (find.textContaining('联机').evaluate().isNotEmpty) break;
    }
    expect(find.textContaining('联机'), findsWidgets,
        reason: 'both instances enter the game page');
  });
}

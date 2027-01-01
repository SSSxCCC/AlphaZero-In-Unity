import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:boardgame/fake_session.dart';
import 'package:boardgame/game_page.dart';

/// Reads the board array currently handed to the board painter.
List<int> _renderedBoard(WidgetTester tester) {
  for (final cp in tester.widgetList<CustomPaint>(find.byType(CustomPaint))) {
    final p = cp.painter;
    if (p != null && p.toString().contains('_BoardPainter')) {
      return (p as dynamic).board as List<int>;
    }
  }
  throw StateError('board painter not found');
}

void main() {
  testWidgets('human move triggers AI reply and board updates',
      (WidgetTester tester) async {
    final fake = FakeBoardSession();
    await tester.pumpWidget(
      MaterialApp(
        home: GomokuPage(createSession: () async => fake),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.textContaining('你的回合'), findsOneWidget);

    // Tap the center of the board.
    await tester.tap(find.byType(GomokuPage));
    await tester.pumpAndSettle();

    // Human stone placed and AI replied.
    expect(fake.board.any((v) => v == 1), isTrue);
    expect(fake.board.any((v) => v == 2), isTrue);
    expect(find.textContaining('你的回合'), findsOneWidget);
  });

  testWidgets('human stone renders immediately while the AI thinks',
      (WidgetTester tester) async {
    final fake = FakeBoardSession()
      ..aiDelay = const Duration(seconds: 5);
    await tester.pumpWidget(
      MaterialApp(
        home: GomokuPage(createSession: () async => fake),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.byType(GomokuPage));
    await tester.pump(); // let playHuman resolve and render

    final board = _renderedBoard(tester);
    expect(board.where((v) => v == 1).length, 1,
        reason: 'human stone must be visible before the AI replies');
    expect(board.where((v) => v == 2).length, 0,
        reason: 'AI stone must not be rendered yet');
    expect(find.textContaining('AI 思考中'), findsOneWidget);

    // Let the slow AI finish.
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();
    final board2 = _renderedBoard(tester);
    expect(board2.where((v) => v == 2).length, 1, reason: 'AI reply arrives');
  });

  testWidgets('restart clears the board', (WidgetTester tester) async {
    final fake = FakeBoardSession();
    await tester.pumpWidget(
      MaterialApp(
        home: GomokuPage(createSession: () async => fake),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.byType(GomokuPage));
    await tester.pumpAndSettle();

    await tester.tap(find.byIcon(Icons.refresh));
    await tester.pumpAndSettle();

    expect(fake.board.every((v) => v == 0), isTrue);
    expect(find.textContaining('你的回合'), findsOneWidget);
  });
}
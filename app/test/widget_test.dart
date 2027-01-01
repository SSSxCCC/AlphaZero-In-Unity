import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:boardgame/fake_session.dart';
import 'package:boardgame/game_page.dart';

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
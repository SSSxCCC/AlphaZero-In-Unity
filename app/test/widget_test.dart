import 'package:flutter_test/flutter_test.dart';

import 'package:boardgame/main.dart';

void main() {
  testWidgets('board renders and accepts a tap', (WidgetTester tester) async {
    await tester.pumpWidget(const BoardGameApp());

    // App shows the gomoku page.
    expect(find.text('五子棋（占位 AI）'), findsOneWidget);

    // Tap the center of the board; the AI responds after its delay.
    await tester.tap(find.byType(GomokuPage));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));

    expect(find.text('五子棋（占位 AI）'), findsOneWidget);
  });
}
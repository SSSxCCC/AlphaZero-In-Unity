import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:boardgame/fake_session.dart';
import 'package:boardgame/game_page.dart';

void main() {
  testWidgets('board box layout probe', (WidgetTester tester) async {
    await tester.binding.setSurfaceSize(const Size(1280, 720));
    final fake = FakeBoardSession();
    await tester.pumpWidget(
      MaterialApp(home: GomokuPage(createSession: () async => fake)),
    );
    await tester.pumpAndSettle();
    final rect = tester.getRect(find.byType(Container).first);
    print('BOARD RECT: $rect');
  });
}
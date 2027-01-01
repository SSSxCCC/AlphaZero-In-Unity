import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:boardgame/main_menu.dart';

void main() {
  testWidgets('lan button layout', (WidgetTester tester) async {
    await tester.binding.setSurfaceSize(const Size(1280, 720));
    await tester.pumpWidget(const MaterialApp(home: MainMenuPage()));
    await tester.pump();
    final r1 = tester.getRect(find.text('人机'));
    final r2 = tester.getRect(find.text('局域网'));
    print('AI rect: $r1  LAN rect: $r2');
    expect(r2.right, lessThanOrEqualTo(1280));
  });
}

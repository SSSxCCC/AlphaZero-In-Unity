import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:boardgame/main_menu.dart';

void main() {
  testWidgets('main menu shows game rows with AI and LAN modes',
      (WidgetTester tester) async {
    await tester.pumpWidget(const MaterialApp(home: MainMenuPage()));
    await tester.pump();
    expect(find.text('人机'), findsOneWidget);
    expect(find.text('局域网'), findsOneWidget);
  });
}

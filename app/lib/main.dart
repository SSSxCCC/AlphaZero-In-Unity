import 'dart:io';

import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated_io.dart';
import 'package:material_ui/material_ui.dart';

import 'bridge/frb_generated.dart';
import 'main_menu.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    await RustLib.init(
        externalLibrary: ExternalLibrary.open(_nativeLibName()));
  } catch (e) {
    runApp(_InitErrorApp(error: '$e'));
    return;
  }
  runApp(const BoardGameApp());
}

String _nativeLibName() {
  if (Platform.isWindows) return 'boardgame_core.dll';
  return 'libboardgame_core.so';
}

class _InitErrorApp extends StatelessWidget {
  const _InitErrorApp({required this.error});

  final String error;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      home: Scaffold(
        body: Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Text(
              'Rust 核心加载失败（先构建：cargo build --release -p boardgame-core）\n\n$error',
              textAlign: TextAlign.center,
            ),
          ),
        ),
      ),
    );
  }
}

/// 棋类合集入口：主菜单 → 人机 / 局域网。
class BoardGameApp extends StatelessWidget {
  const BoardGameApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Board Game Collection',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(useMaterial3: true, brightness: Brightness.dark),
      home: const MainMenuPage(),
    );
  }
}
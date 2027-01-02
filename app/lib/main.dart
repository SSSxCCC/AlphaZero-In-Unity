import 'dart:io';

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated_io.dart';
import 'package:material_ui/material_ui.dart';

import 'bridge/api.dart' show setModelsDir;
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
  await _bundleModels();
  runApp(const BoardGameApp());
}

/// Copy any bundled AlphaZero models (assets/models/az-*.bin, present only
/// when the build picked them up) into a writable directory and point the
/// Rust core at it. Missing models are fine: the UI then lists only the
/// rule-based AIs.
Future<void> _bundleModels() async {
  try {
    final dir = Directory('${Directory.systemTemp.path}boardgame_models');
    await dir.create(recursive: true);
    for (final game in ['gomoku', 'connect4', 'reversi']) {
      try {
        final data = await rootBundle.load('assets/models/az-$game.bin');
        final file = File('${dir.path}${Platform.pathSeparator}az-$game.bin');
        await file.writeAsBytes(
          data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
        );
      } catch (_) {
        // no bundled model for this game
      }
    }
    await setModelsDir(path: dir.path);
  } catch (_) {
    // keep default search paths
  }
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
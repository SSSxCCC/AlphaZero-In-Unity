import 'dart:io';

import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated_io.dart';
import 'package:material_ui/material_ui.dart';

import 'bridge/ai.dart';
import 'bridge/api.dart';
import 'bridge/frb_generated.dart';
import 'session.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    await RustLib.init(externalLibrary: ExternalLibrary.open(_nativeLibName()));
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
            padding: EdgeInsets.all(24),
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

/// 棋类合集入口。五子棋已接入 Rust 核心（规则 + alpha-beta AI）。
class BoardGameApp extends StatelessWidget {
  const BoardGameApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Board Game Collection',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(useMaterial3: true, brightness: Brightness.dark),
      home: const GomokuPage(),
    );
  }
}

class GomokuPage extends StatefulWidget {
  const GomokuPage({super.key, this.createSession});

  /// Injection point for widget tests.
  final Future<BoardSession> Function()? createSession;

  @override
  State<GomokuPage> createState() => _GomokuPageState();
}

class _GomokuPageState extends State<GomokuPage> {
  BoardSession? _session;
  Snapshot? _snap;
  bool _busy = false;
  Difficulty _difficulty = Difficulty.normal;

  @override
  void initState() {
    super.initState();
    _init();
  }

  Future<void> _init() async {
    final session = await (widget.createSession?.call() ?? defaultSession());
    final snap = await session.snapshot();
    if (!mounted) return;
    setState(() {
      _session = session;
      _snap = snap;
    });
  }

  bool get _finished => _snap?.outcome != null;

  Future<void> _tapCell(int idx) async {
    final session = _session;
    if (session == null || _busy || _finished) return;
    setState(() => _busy = true);
    var snap = await session.playHuman(idx);
    if (snap == null) {
      if (mounted) setState(() => _busy = false);
      return;
    }
    if (snap.outcome == null && snap.toMove == 2) {
      final ai = await session.playAi(_difficulty);
      if (ai != null) snap = ai;
    }
    if (!mounted) return;
    setState(() {
      _snap = snap;
      _busy = false;
    });
  }

  Future<void> _restart() async {
    final session = _session;
    if (session == null) return;
    setState(() => _busy = true);
    final snap = await session.reset();
    if (!mounted) return;
    setState(() {
      _snap = snap;
      _busy = false;
    });
  }

  String get _status {
    final outcome = _snap?.outcome;
    if (outcome == null) return _busy ? 'AI 思考中…' : '你的回合';
    if (outcome == 'draw') return '平局';
    if (outcome == 'win:1') return '你赢了！';
    return 'AI 赢了';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('五子棋 · $_status'),
        actions: [
          if (_snap != null)
            DropdownButton<Difficulty>(
              value: _difficulty,
              dropdownColor: Colors.grey[850],
              underline: const SizedBox(),
              onChanged: _busy
                  ? null
                  : (d) {
                      if (d != null) setState(() => _difficulty = d);
                    },
              items: const [
                DropdownMenuItem(value: Difficulty.easy, child: Text('简单')),
                DropdownMenuItem(value: Difficulty.normal, child: Text('普通')),
                DropdownMenuItem(value: Difficulty.hard, child: Text('困难')),
                DropdownMenuItem(value: Difficulty.expert, child: Text('专家')),
              ],
            ),
          IconButton(
            icon: const Icon(Icons.refresh),
            tooltip: '重新开局',
            onPressed: _busy ? null : _restart,
          ),
        ],
      ),
      body: Center(
        child: _snap == null
            ? const CircularProgressIndicator()
            : AspectRatio(
                aspectRatio: 1,
                child: LayoutBuilder(
                  builder: (context, cons) {
                    final size = _snap!.size;
                    final cell = cons.maxWidth / size;
                    return GestureDetector(
                      onTapDown: (d) {
                        final c = (d.localPosition.dx / cell).floor().clamp(0, size - 1);
                        final r = (d.localPosition.dy / cell).floor().clamp(0, size - 1);
                        _tapCell(r * size + c);
                      },
                      child: CustomPaint(
                        size: Size(cons.maxWidth, cons.maxWidth),
                        painter: _BoardPainter(_snap!.board, size, cell),
                      ),
                    );
                  },
                ),
              ),
      ),
    );
  }
}

class _BoardPainter extends CustomPainter {
  _BoardPainter(this.board, this.size, this.cell);

  final Uint8List board;
  final int size;
  final double cell;

  @override
  void paint(Canvas canvas, Size canvasSize) {
    final grid = Paint()
      ..color = Colors.white38
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;
    for (int i = 0; i <= size; i++) {
      final off = i * cell;
      canvas.drawLine(Offset(off, 0), Offset(off, canvasSize.height), grid);
      canvas.drawLine(Offset(0, off), Offset(canvasSize.width, off), grid);
    }
    final black = Paint()..color = Colors.black87;
    final white = Paint()..color = Colors.white;
    final radius = cell * 0.4;
    for (int r = 0; r < size; r++) {
      for (int c = 0; c < size; c++) {
        final v = board[r * size + c];
        if (v == 0) continue;
        final center = Offset((c + 0.5) * cell, (r + 0.5) * cell);
        canvas.drawCircle(center, radius, v == 1 ? black : white);
      }
    }
  }

  @override
  bool shouldRepaint(_BoardPainter old) => true;
}
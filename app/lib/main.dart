import 'dart:math';

import 'package:flutter/material.dart';

void main() => runApp(const BoardGameApp());

/// 棋类合集入口。当前为五子棋占位界面：
/// TODO: 规则与 AI 全部走 Rust core（flutter_rust_bridge），本文件只做 UI。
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

const int boardSize = 15;

class GomokuPage extends StatefulWidget {
  const GomokuPage({super.key});

  @override
  State<GomokuPage> createState() => _GomokuPageState();
}

class _GomokuPageState extends State<GomokuPage> {
  // 0 = empty, 1 = human, 2 = AI.
  // TODO: replace with Rust `Game` core state via flutter_rust_bridge.
  List<int> board = List.filled(boardSize * boardSize, 0);
  int toMove = 1;
  int? winner; // null = ongoing, 0 = draw
  final Random rng = Random();

  void tapCell(int idx) {
    if (winner != null || board[idx] != 0 || toMove != 1) return;
    setState(() {
      board[idx] = 1;
      toMove = 2;
    });
    if (_checkWin(1)) {
      setState(() => winner = 1);
      return;
    }
    // Placeholder AI: random move. Rust MCTS / alpha-beta will plug in here.
    Future.delayed(const Duration(milliseconds: 250), () {
      if (!mounted) return;
      final empty = <int>[
        for (int i = 0; i < board.length; i++)
          if (board[i] == 0) i,
      ];
      if (empty.isEmpty) {
        setState(() => winner = 0);
        return;
      }
      final m = empty[rng.nextInt(empty.length)];
      setState(() {
        board[m] = 2;
        toMove = 1;
        if (_checkWin(2)) winner = 2;
      });
    });
  }

  bool _checkWin(int p) {
    const dirs = [
      [0, 1],
      [1, 0],
      [1, 1],
      [1, -1],
    ];
    for (int r = 0; r < boardSize; r++) {
      for (int c = 0; c < boardSize; c++) {
        if (board[r * boardSize + c] != p) continue;
        for (final d in dirs) {
          final pr = r - d[0];
          final pc = c - d[1];
          if (pr >= 0 &&
              pc >= 0 &&
              pr < boardSize &&
              pc < boardSize &&
              board[pr * boardSize + pc] == p) {
            continue; // not the start of the run
          }
          int count = 0;
          int rr = r;
          int cc = c;
          while (rr >= 0 &&
              cc >= 0 &&
              rr < boardSize &&
              cc < boardSize &&
              board[rr * boardSize + cc] == p) {
            count++;
            rr += d[0];
            cc += d[1];
          }
          if (count >= 5) return true;
        }
      }
    }
    return false;
  }

  String get _status {
    if (winner == null) return '五子棋（占位 AI）';
    if (winner == 1) return '你赢了！';
    if (winner == 2) return 'AI 赢了';
    return '平局';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text(_status)),
      body: Center(
        child: AspectRatio(
          aspectRatio: 1,
          child: LayoutBuilder(
            builder: (context, cons) {
              final cell = cons.maxWidth / boardSize;
              return GestureDetector(
                onTapDown: (d) {
                  final c = (d.localPosition.dx / cell).floor().clamp(0, boardSize - 1);
                  final r = (d.localPosition.dy / cell).floor().clamp(0, boardSize - 1);
                  tapCell(r * boardSize + c);
                },
                child: CustomPaint(
                  size: Size(cons.maxWidth, cons.maxWidth),
                  painter: _BoardPainter(board, cell),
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
  _BoardPainter(this.board, this.cell);

  final List<int> board;
  final double cell;

  @override
  void paint(Canvas canvas, Size size) {
    final grid = Paint()
      ..color = Colors.white38
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;
    for (int i = 0; i <= boardSize; i++) {
      final off = i * cell;
      canvas.drawLine(Offset(off, 0), Offset(off, size.height), grid);
      canvas.drawLine(Offset(0, off), Offset(size.width, off), grid);
    }
    final black = Paint()..color = Colors.black87;
    final white = Paint()..color = Colors.white;
    final radius = cell * 0.4;
    for (int r = 0; r < boardSize; r++) {
      for (int c = 0; c < boardSize; c++) {
        final v = board[r * boardSize + c];
        if (v == 0) continue;
        final center = Offset((c + 0.5) * cell, (r + 0.5) * cell);
        canvas.drawCircle(center, radius, v == 1 ? black : white);
      }
    }
  }

  @override
  bool shouldRepaint(_BoardPainter old) => true;
}
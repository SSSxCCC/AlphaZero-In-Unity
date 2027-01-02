import 'dart:math';
import 'dart:typed_data';

import 'bridge/api.dart';
import 'session.dart';

/// Pure-Dart fake session for widget tests (random AI).
class FakeBoardSession implements BoardSession {
  static const int size = 15;

  /// Simulated AI think time (tests use it to verify the human's stone is
  /// rendered while the AI is still searching).
  Duration aiDelay = Duration.zero;

  final Uint8List board = Uint8List(size * size);
  int toMove = 1;
  String? outcome;
  final Random rng = Random(1);
  /// Last move cell per seat (index 0 unused, -1 = none), mirrors the Rust
  /// session; cell 0 is a legal cell so 0 cannot be the sentinel.
  final List<int> lastBySeat = [-1, -1, -1];
  /// Winning line cells, mirrors the Rust session's win_cells.
  Uint32List winCellsList = Uint32List(0);

  @override
  Future<Snapshot> snapshot() async => Snapshot(
        board: Uint8List.fromList(board),
        size: size,
        height: size,
        colMode: false,
        toMove: toMove,
        history: Uint32List(0),
        outcome: outcome,
        hash: BigInt.zero,
        lastMoves: [
          for (int seat = 1; seat <= 2; seat++)
            if (lastBySeat[seat] >= 0) MoveMark(seat: seat, cell: lastBySeat[seat]),
        ],
        winCells: winCellsList,
      );

  @override
  Future<Snapshot?> playHuman(int m) async {
    if (outcome != null || m < 0 || m >= board.length || board[m] != 0) {
      return null;
    }
    board[m] = 1;
    lastBySeat[1] = m;
    toMove = 2;
    _checkEnd();
    return snapshot();
  }

  @override
  Future<Snapshot?> playAiSpec(String id) async {
    if (outcome != null) return null;
    if (aiDelay > Duration.zero) await Future.delayed(aiDelay);
    if (outcome != null) return null;
    final empty = <int>[
      for (int i = 0; i < board.length; i++)
        if (board[i] == 0) i,
    ];
    if (empty.isEmpty) return null;
    final m = empty[rng.nextInt(empty.length)];
    board[m] = 2;
    lastBySeat[2] = m;
    toMove = 1;
    _checkEnd();
    return snapshot();
  }

  @override
  Future<Snapshot> reset() async {
    board.fillRange(0, board.length, 0);
    toMove = 1;
    outcome = null;
    lastBySeat.setRange(0, 3, [-1, -1, -1]);
    winCellsList = Uint32List(0);
    return snapshot();
  }

  @override
  Future<Snapshot> restoreFrom(List<int> board, int toMove) async {
    this.board.setRange(0, this.board.length, board);
    this.toMove = toMove;
    outcome = null;
    return snapshot();
  }

  void _checkEnd() {
    const dirs = [
      [0, 1],
      [1, 0],
      [1, 1],
      [1, -1],
    ];
    for (int r = 0; r < size; r++) {
      for (int c = 0; c < size; c++) {
        final p = board[r * size + c];
        if (p == 0) continue;
        for (final d in dirs) {
          final pr = r - d[0];
          final pc = c - d[1];
          if (pr >= 0 && pc >= 0 && pr < size && pc < size && board[pr * size + pc] == p) {
            continue;
          }
          int count = 0;
          int rr = r;
          int cc = c;
          while (rr >= 0 && cc >= 0 && rr < size && cc < size && board[rr * size + cc] == p) {
            count++;
            rr += d[0];
            cc += d[1];
          }
          if (count >= 5) {
            outcome = 'win:$p';
            final line = <int>[];
            int lr = r;
            int lc = c;
            for (int k = 0; k < count; k++) {
              line.add(lr * size + lc);
              lr += d[0];
              lc += d[1];
            }
            winCellsList = Uint32List.fromList(line);
            return;
          }
        }
      }
    }
    if (board.every((v) => v != 0)) outcome = 'draw';
  }
}
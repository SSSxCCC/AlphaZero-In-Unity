import 'package:flutter_test/flutter_test.dart';

import 'package:boardgame/game_page.dart';

void main() {
  group('boardDiff', () {
    test('reports changed cells with old and new values', () {
      final prev = List<int>.filled(9, 0);
      prev[4] = 1;
      final next = List<int>.from(prev);
      next[4] = 2; // reversi-style flip
      next[0] = 1; // fresh drop
      final diff = boardDiff(prev, next);
      expect(diff.length, 2);
      expect(diff[0], [0, 1]);
      expect(diff[4], [1, 2]);
    });

    test('empty diff when boards match', () {
      final a = List<int>.filled(16, 0)..[5] = 2;
      final b = List<int>.from(a);
      expect(boardDiff(a, b), isEmpty);
    });

    test('length mismatch yields empty diff', () {
      expect(boardDiff([0, 0], [0, 0, 0]), isEmpty);
    });
  });
}
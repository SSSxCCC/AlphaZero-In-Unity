import 'package:flutter/foundation.dart';

import 'bridge/ai.dart';
import 'bridge/api.dart';
import 'session.dart';

/// BoardSession backed by the Rust [NetGame].
///
/// The Rust core applies peer moves and resync snapshots itself while the
/// room is being drained; local moves go out on the wire via `playLocal`,
/// which enforces seat and legality in Rust.
class NetBoardSession implements BoardSession {
  NetBoardSession(this.game);

  final NetGame game;

  /// Emits every state change (local or remote) so the UI can refresh.
  final ValueNotifier<Snapshot?> notifier = ValueNotifier<Snapshot?>(null);

  @override
  Future<Snapshot> snapshot() async {
    final s = await game.snapshot();
    notifier.value = s;
    return s;
  }

  @override
  Future<Snapshot?> playHuman(int m) async {
    final s = await game.playLocal(m: m);
    if (s != null) notifier.value = s;
    return s;
  }

  /// No AI in network mode.
  @override
  Future<Snapshot?> playAi(Difficulty difficulty) async => null;

  @override
  Future<Snapshot> reset() async {
    final s = await game.reset();
    notifier.value = s;
    return s;
  }

  /// The Rust core resyncs from peer snapshots internally; this only refreshes.
  @override
  Future<Snapshot> restoreFrom(List<int> board, int toMove) => game.snapshot();

  void dispose() {
    notifier.dispose();
  }
}
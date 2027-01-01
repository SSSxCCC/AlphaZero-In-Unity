import 'dart:async';

import 'package:flutter/foundation.dart';

import 'bridge/ai.dart';
import 'bridge/api.dart';
import 'session.dart';

/// BoardSession over the LAN wire.
///
/// Local moves go through the Rust core (which enforces turn and legality)
/// and are sent to peers; peer moves are applied through the same core.
/// A hash mismatch or a rejected remote move triggers a resync request.
class NetworkSession implements BoardSession {
  NetworkSession({
    required BoardSession session,
    required this.mySeat,
    required Stream<(int, int)> remoteMoves,
    required void Function(int move, int hash) sendMove,
    required VoidCallback onDesync,
  })  : _session = session,
        _sendMove = sendMove,
        _onDesync = onDesync {
    _sub = remoteMoves.listen((e) => _applyRemote(e.$1, e.$2));
  }

  final BoardSession _session;
  final int mySeat;
  final void Function(int, int) _sendMove;
  final VoidCallback _onDesync;
  late final StreamSubscription<(int, int)> _sub;

  /// Emits every state change (local or remote) so the UI can refresh.
  final ValueNotifier<Snapshot?> notifier = ValueNotifier<Snapshot?>(null);

  @override
  Future<Snapshot> snapshot() async {
    final s = await _session.snapshot();
    notifier.value = s;
    return s;
  }

  @override
  Future<Snapshot?> playHuman(int m) async {
    final before = await _session.snapshot();
    if (before.outcome != null) return before;
    if (before.toMove != mySeat) return before; // not our turn
    final s = await _session.playHuman(m);
    if (s != null) {
      _sendMove(m, s.hash.toInt());
      notifier.value = s;
    }
    return s ?? before;
  }

  /// No AI in network mode.
  @override
  Future<Snapshot?> playAi(Difficulty difficulty) async => null;

  @override
  Future<Snapshot> reset() async {
    final s = await _session.reset();
    notifier.value = s;
    return s;
  }

  Future<void> _applyRemote(int m, int senderHash) async {
    final s = await _session.playHuman(m);
    if (s == null) {
      _onDesync();
      return;
    }
    if (senderHash >= 0 && s.hash.toInt() != senderHash) {
      _onDesync();
      return;
    }
    notifier.value = s;
  }

  /// Restore from a peer snapshot (reconnect / desync recovery).
  Future<void> resync(Map<String, dynamic> snapshot) async {
    final board = (snapshot['board'] as List).cast<int>();
    final toMove = (snapshot['toMove'] as num).toInt();
    await restoreFrom(board, toMove);
  }

  @override
  Future<Snapshot> restoreFrom(List<int> board, int toMove) async {
    final s = await _session.restoreFrom(board, toMove);
    notifier.value = s;
    return s;
  }

  void dispose() {
    _sub.cancel();
    notifier.dispose();
  }
}

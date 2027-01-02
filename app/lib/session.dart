import 'bridge/ai.dart';
import 'bridge/api.dart';

/// UI-facing abstraction over a board game session.
/// The real implementation talks to the Rust core via flutter_rust_bridge;
/// tests inject a fake.
abstract class BoardSession {
  Future<Snapshot> snapshot();
  Future<Snapshot?> playHuman(int m);
  Future<Snapshot?> playAi(Difficulty difficulty);
  Future<Snapshot> reset();

  /// Overwrite state from a peer snapshot (reconnect / desync recovery).
  Future<Snapshot> restoreFrom(List<int> board, int toMove);
}

/// Production session backed by the Rust core.
class RustBoardSession implements BoardSession {
  RustBoardSession(this._session);

  final GameSession _session;

  @override
  Future<Snapshot> snapshot() => _session.snapshot();

  @override
  Future<Snapshot?> playHuman(int m) => _session.playHuman(m: m);

  @override
  Future<Snapshot?> playAi(Difficulty difficulty) =>
      _session.playAi(difficulty: difficulty);

  @override
  Future<Snapshot> reset() => _session.reset();

  @override
  Future<Snapshot> restoreFrom(List<int> board, int toMove) =>
      _session.restore(board: board, toMove: toMove);
}

/// Creates the real session (Rust core over FFI) for the given game.
Future<BoardSession> defaultSession({String game = 'gomoku'}) async =>
    RustBoardSession(await GameSession.newInstance(game: game));
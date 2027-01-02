import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import 'bridge/api.dart';
import 'net_session.dart';
import 'session.dart';

/// Index -> [old, new] for every cell whose value changed between two
/// boards. Shared by the UI animation layer and unit tests.
Map<int, List<int>> boardDiff(List<int> prev, List<int> next) {
  final out = <int, List<int>>{};
  if (prev.length != next.length) return out;
  for (int i = 0; i < prev.length; i++) {
    if (prev[i] != next[i]) out[i] = [prev[i], next[i]];
  }
  return out;
}

/// Playable board page. [createSession] injects the session source
/// (local AI by default, network session for LAN play);
/// [externalUpdates] pushes remote state changes into the UI.
class GomokuPage extends StatefulWidget {
  const GomokuPage({
    super.key,
    this.createSession,
    this.externalUpdates,
    this.titlePrefix = '五子棋',
    this.game = 'gomoku',
  });

  final Future<BoardSession> Function()? createSession;
  final ValueListenable<Snapshot?>? externalUpdates;
  final String titlePrefix;

  /// Registered game name used when [createSession] is not injected.
  final String game;

  @override
  State<GomokuPage> createState() => _GomokuPageState();
}

class _GomokuPageState extends State<GomokuPage>
    with SingleTickerProviderStateMixin {
  BoardSession? _session;
  Snapshot? _snap;
  bool _busy = false;
  bool _myTurn = true;
  /// Seat in net play (1 or 2); 0 in single-player. Drives the win label.
  int _seat = 0;
  /// Net play only: false while the opponent's link is down (reconnecting).
  bool _online = true;
  Timer? _onlinePoll;
  /// Selected AI id (see `aiOptions`); the difficulty dropdown became an AI
  /// picker so rule search and the AlphaZero net can be chosen side by side.
  String _aiId = 'rule:normal';
  List<AiOption> _aiOptions = const [
    AiOption(id: 'rule:easy', label: 'Easy', algorithm: 'Alpha-Beta search'),
    AiOption(id: 'rule:normal', label: 'Normal', algorithm: 'Alpha-Beta search'),
    AiOption(id: 'rule:hard', label: 'Hard', algorithm: 'Alpha-Beta search'),
  ];
  final GlobalKey _boxKey = GlobalKey();
  /// Previously rendered board; diffed against new snapshots so the UI can
  /// animate drops and reversi-style flips instead of snapping silently.
  List<int>? _prevBoard;
  /// Cells changed by the latest snapshot: index -> [old, new].
  Map<int, List<int>> _animCells = const {};
  AnimationController? _anim;
  double _animT = 1.0;

  @override
  void initState() {
    super.initState();
    _anim = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 420),
    )..addListener(() => setState(() => _animT = _anim!.value));
    _init();
    if (widget.externalUpdates != null) {
      widget.externalUpdates!.addListener(_onExternal);
    } else {
      _loadAiOptions();
    }
  }

  /// Selector ids with Chinese labels; unknown ids keep the Rust label.
  static const Map<String, String> _aiZh = {
    'rule:easy': '简单',
    'rule:normal': '普通',
    'rule:hard': '困难',
    'az': 'AlphaZero',
  };

  String _aiLabel(AiOption o) => _aiZh[o.id] ?? o.label;

  /// Pull the AI list from the Rust core: rule options always, plus the
  /// AlphaZero entry when a trained model file exists for this game. Falls
  /// back to the built-in list when the Rust library is not initialised
  /// (widget tests) so the page stays usable.
  Future<void> _loadAiOptions() async {
    try {
      final opts = await aiOptions(game: widget.game);
      if (opts.isNotEmpty && mounted) {
        setState(() => _aiOptions = opts);
      }
    } catch (_) {
      // keep the built-in list
    }
  }

  @override
  void dispose() {
    widget.externalUpdates?.removeListener(_onExternal);
    _onlinePoll?.cancel();
    _anim?.dispose();
    super.dispose();
  }

  void _onExternal() {
    final v = widget.externalUpdates?.value;
    if (v != null && mounted) {
      _setSnap(v);
      _updateTurn();
    }
  }

  /// Stores [snap] as the visible state, diffing it against the previous
  /// board and running the change animation when there is a change.
  void _setSnap(Snapshot snap, {bool animate = true}) {
    final prev = _prevBoard;
    final diff =
        animate && prev != null ? boardDiff(prev, snap.board) : <int, List<int>>{};
    _prevBoard = List<int>.of(snap.board);
    setState(() {
      _snap = snap;
      _animCells = diff;
    });
    final ctrl = _anim;
    if (ctrl == null) return;
    if (diff.isEmpty) {
      ctrl.value = 1.0;
    } else {
      ctrl.value = 0.0;
      ctrl.forward(from: 0.0);
    }
  }

  Future<void> _init() async {
    final session =
        await (widget.createSession?.call() ?? defaultSession(game: widget.game));
    final snap = await session.snapshot();
    if (!mounted) return;
    setState(() => _session = session);
    _setSnap(snap, animate: false);
    await _updateTurn();
    if (session is NetBoardSession) {
      _onlinePoll = Timer.periodic(const Duration(milliseconds: 1500), (_) {
        _pollOnline(session);
      });
      _pollOnline(session);
    }
  }

  /// Polls opponent reachability so the status line can show a reconnecting
  /// banner while the link is down (both sides keep retrying in Rust).
  Future<void> _pollOnline(NetBoardSession session) async {
    final online = await session.game.opponentOnline();
    if (!mounted) return;
    if (online != _online) setState(() => _online = online);
  }

  /// In LAN mode the seat decides whose turn it is; the label must not claim
  /// "your turn" while the peer is thinking.
  Future<void> _updateTurn() async {
    final session = _session;
    final snap = _snap;
    if (session is! NetBoardSession || snap == null) return;
    final seat = await session.game.seat();
    if (!mounted) return;
    setState(() {
      _myTurn = snap.toMove == seat;
      _seat = seat;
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
    if (!mounted) return;
    // Show the human's stone immediately; the AI search may take seconds
    // (it runs on a Rust worker thread, so the UI stays responsive).
    _setSnap(snap);
    if (widget.externalUpdates == null && snap.outcome == null && snap.toMove == 2) {
      final ai = await session.playAiSpec(_aiId);
      if (ai != null) snap = ai;
    }
    if (!mounted) return;
    _setSnap(snap);
    setState(() => _busy = false);
    _updateTurn();
  }

  Future<void> _restart() async {
    final session = _session;
    if (session == null) return;
    setState(() => _busy = true);
    final snap = await session.reset();
    if (!mounted) return;
    _setSnap(snap);
    setState(() => _busy = false);
    _updateTurn();
  }

  String get _status {
    final outcome = _snap?.outcome;
    if (outcome == null) {
      if (!_online) return '对方离线，重连中…';
      if (_busy) return 'AI 思考中…';
      return _myTurn ? '你的回合' : '对方回合';
    }
    if (outcome == 'draw') return '平局';
    if (_seat == 0) return outcome == 'win:1' ? '你赢了！' : 'AI 赢了';
    return outcome == 'win:$_seat' ? '你赢了！' : '对方赢了';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('${widget.titlePrefix} · $_status'),
        actions: [
          if (_snap != null && widget.externalUpdates == null)
            DropdownButton<String>(
              value: _aiId,
              dropdownColor: Colors.grey[850],
              underline: const SizedBox(),
              onChanged: _busy
                  ? null
                  : (id) {
                      if (id != null) setState(() => _aiId = id);
                    },
              items: [
                for (final o in _aiOptions)
                  DropdownMenuItem(value: o.id, child: Text('${_aiLabel(o)} · ${o.algorithm}')),
              ],
            ),
          IconButton(
            icon: const Icon(Icons.refresh),
            tooltip: '重新开局',
            onPressed: _busy ? null : _restart,
          ),
        ],
      ),
      body: LayoutBuilder(
        builder: (context, cons) {
          if (_snap == null) return const Center(child: CircularProgressIndicator());
          final w = _snap!.size;
          final h = _snap!.height;
          final colMode = _snap!.colMode;
          // Fit the board preserving square cells (works for any aspect).
          final cellX = (cons.maxWidth - 44) / w;
          final cellY = (cons.maxHeight - 44) / h;
          final cell = cellX < cellY ? cellX : cellY;
          return Center(
            child: Container(
              key: _boxKey,
              width: cell * w + 20,
              height: cell * h + 20,
              // 木质棋盘底色，黑棋/白棋都清晰可见
              decoration: BoxDecoration(
                color: const Color(0xFFE0A860),
                borderRadius: BorderRadius.circular(10),
                boxShadow: const [
                  BoxShadow(color: Colors.black54, blurRadius: 12),
                ],
              ),
              padding: const EdgeInsets.all(10),
              child: GestureDetector(
                onTapDown: (d) {
                  final c = (d.localPosition.dx / cell).floor().clamp(0, w - 1);
                  final r = (d.localPosition.dy / cell).floor().clamp(0, h - 1);
                  // Gravity games take a column index; others a cell index.
                  _tapCell(colMode ? c : r * w + c);
                },
                child: CustomPaint(
                  size: Size(cell * w, cell * h),
                  painter: _BoardPainter(
                    _snap!.board,
                    w,
                    h,
                    cell,
                    colMode: colMode,
                    marks: _snap!.lastMoves,
                    winCells: _snap!.winCells,
                    animCells: _animCells,
                    animT: _animT,
                  ),
                ),
              ),
            ),
          );
        },
      ),
    );
  }
}

class _BoardPainter extends CustomPainter {
  _BoardPainter(
    this.board,
    this.w,
    this.h,
    this.cell, {
    required this.colMode,
    required this.marks,
    required this.winCells,
    required this.animCells,
    required this.animT,
  });

  final dynamic board;
  final int w;
  final int h;
  final double cell;
  /// Column-index moves (gravity games): last-move marks store columns.
  final bool colMode;
  /// Per-seat last moves from the session; drawn as a ring so the player can
  /// see at a glance where each side last played (big boards included).
  final List<MoveMark> marks;
  /// Cells of the winning line; highlighted so the win reason is visible.
  final Uint32List winCells;
  /// Cells changed by the latest move: index -> [old, new].
  final Map<int, List<int>> animCells;
  /// Animation progress in [0, 1]; 1 means settled.
  final double animT;

  @override
  void paint(Canvas canvas, Size canvasSize) {
    final grid = Paint()
      ..color = Colors.black54
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;
    for (int i = 0; i <= w; i++) {
      canvas.drawLine(Offset(i * cell, 0), Offset(i * cell, h * cell), grid);
    }
    for (int j = 0; j <= h; j++) {
      canvas.drawLine(Offset(0, j * cell), Offset(w * cell, j * cell), grid);
    }
    final black = Paint()..color = Colors.black87;
    final white = Paint()..color = Colors.white;
    final radius = cell * 0.4;
    for (int r = 0; r < h; r++) {
      for (int c = 0; c < w; c++) {
        final idx = r * w + c;
        final v = board[idx] as int;
        final center = Offset((c + 0.5) * cell, (r + 0.5) * cell);
        final anim = animCells[idx];
        if (anim != null && animT < 1.0) {
          _paintAnim(canvas, center, radius, anim[0], anim[1]);
          continue;
        }
        if (v == 0) continue;
        canvas.drawCircle(center, radius, v == 1 ? black : white);
      }
    }
    _paintWinHighlight(canvas, radius);
    _paintLastMoveRings(canvas, radius);
  }

  /// Drop / flip / remove animation for one changed cell, so a reversi
  /// capture reads as "opponent played here and my stone flipped" instead of
  /// silently snapping.
  void _paintAnim(Canvas canvas, Offset center, double radius, int oldV, int newV) {
    final t = animT.clamp(0.0, 1.0);
    if (oldV == 0 && newV != 0) {
      final s = Curves.easeOutCubic.transform(t).clamp(0.05, 1.0);
      canvas.drawCircle(center, radius * s, _ink(newV));
    } else if (oldV != 0 && newV == 0) {
      final s = 1.0 - t;
      if (s > 0.02) canvas.drawCircle(center, radius * s, _ink(oldV));
    } else if (oldV != 0 && newV != 0) {
      if (t < 0.5) {
        _squash(canvas, center, radius, 1.0 - 2 * t, _ink(oldV));
      } else {
        _squash(canvas, center, radius, (2 * t - 1).clamp(0.02, 1.0), _ink(newV));
      }
    }
  }

  Paint _ink(int v) =>
      v == 1 ? (Paint()..color = Colors.black87) : (Paint()..color = Colors.white);

  void _squash(Canvas canvas, Offset center, double radius, double sx, Paint paint) {
    canvas.save();
    canvas.translate(center.dx, center.dy);
    canvas.scale(sx.clamp(0.02, 1.0), 1.0);
    canvas.drawCircle(Offset.zero, radius, paint);
    canvas.restore();
  }

  /// Glow + outline on every winning-line cell: the player sees *why* the
  /// game ended (five in a row, four in a row, ...).
  void _paintWinHighlight(Canvas canvas, double radius) {
    if (winCells.isEmpty) return;
    final fill = Paint()
      ..color = const Color(0x66FFD54F)
      ..style = PaintingStyle.fill;
    final stroke = Paint()
      ..color = const Color(0xFFFFB300)
      ..style = PaintingStyle.stroke
      ..strokeWidth = cell * 0.08;
    for (final ci in winCells) {
      final r = ci ~/ w;
      final c = ci % w;
      final center = Offset((c + 0.5) * cell, (r + 0.5) * cell);
      canvas.drawCircle(center, radius * 0.95, fill);
      canvas.drawCircle(center, radius * 0.95, stroke);
    }
  }

  /// Cyan ring around each seat's last stone.
  void _paintLastMoveRings(Canvas canvas, double radius) {
    final ring = Paint()
      ..color = const Color(0xFF29B6F6)
      ..style = PaintingStyle.stroke
      ..strokeWidth = cell * 0.07;
    for (final m in marks) {
      int idx = m.cell;
      if (colMode) {
        // Gravity games store a column: the last stone sits on top of the
        // stack (first non-empty cell scanning from the top row).
        final c = idx;
        int topRow = -1;
        for (int r = 0; r < h; r++) {
          if ((board[r * w + c] as int) != 0) {
            topRow = r;
            break;
          }
        }
        if (topRow < 0) continue;
        idx = topRow * w + c;
      }
      final r = idx ~/ w;
      final c = idx % w;
      final center = Offset((c + 0.5) * cell, (r + 0.5) * cell);
      canvas.drawCircle(center, radius * 1.15, ring);
    }
  }

  @override
  bool shouldRepaint(_BoardPainter old) => true;
}
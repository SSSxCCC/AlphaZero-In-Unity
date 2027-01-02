import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import 'bridge/ai.dart';
import 'bridge/api.dart';
import 'net_session.dart';
import 'session.dart';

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

class _GomokuPageState extends State<GomokuPage> {
  BoardSession? _session;
  Snapshot? _snap;
  bool _busy = false;
  bool _myTurn = true;
  /// Seat in net play (1 or 2); 0 in single-player. Drives the win label.
  int _seat = 0;
  /// Net play only: false while the opponent's link is down (reconnecting).
  bool _online = true;
  Timer? _onlinePoll;
  Difficulty _difficulty = Difficulty.normal;
  final GlobalKey _boxKey = GlobalKey();

  @override
  void initState() {
    super.initState();
    _init();
    if (widget.externalUpdates != null) {
      widget.externalUpdates!.addListener(_onExternal);
    }
  }

  @override
  void dispose() {
    widget.externalUpdates?.removeListener(_onExternal);
    _onlinePoll?.cancel();
    super.dispose();
  }

  void _onExternal() {
    final v = widget.externalUpdates?.value;
    if (v != null && mounted) {
      setState(() => _snap = v);
      _updateTurn();
    }
  }

  Future<void> _init() async {
    final session =
        await (widget.createSession?.call() ?? defaultSession(game: widget.game));
    final snap = await session.snapshot();
    if (!mounted) return;
    setState(() {
      _session = session;
      _snap = snap;
    });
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
    setState(() => _snap = snap);
    if (widget.externalUpdates == null && snap.outcome == null && snap.toMove == 2) {
      final ai = await session.playAi(_difficulty);
      if (ai != null) snap = ai;
    }
    if (!mounted) return;
    setState(() {
      _snap = snap;
      _busy = false;
    });
    _updateTurn();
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
                  painter: _BoardPainter(_snap!.board, w, h, cell),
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
  _BoardPainter(this.board, this.w, this.h, this.cell);

  final dynamic board;
  final int w;
  final int h;
  final double cell;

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
        final v = board[r * w + c] as int;
        if (v == 0) continue;
        final center = Offset((c + 0.5) * cell, (r + 0.5) * cell);
        canvas.drawCircle(center, radius, v == 1 ? black : white);
      }
    }
  }

  @override
  bool shouldRepaint(_BoardPainter old) => true;
}
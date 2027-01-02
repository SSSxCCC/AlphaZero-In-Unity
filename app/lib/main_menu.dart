import 'package:material_ui/material_ui.dart';

import 'bridge/api.dart';
import 'game_page.dart';
import 'room_page.dart';

/// Main menu: pick a game, then pick AI mode or LAN mode.
class MainMenuPage extends StatefulWidget {
  const MainMenuPage({super.key});

  @override
  State<MainMenuPage> createState() => _MainMenuPageState();
}

String _gameLabel(String g) {
  switch (g) {
    case 'gomoku':
      return '五子棋';
    case 'connect4':
      return '四子棋';
    case 'reversi':
      return '黑白棋';
    default:
      return g;
  }
}

class _MainMenuPageState extends State<MainMenuPage> {
  List<String> _games = const ['gomoku'];

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      _games = await gameList();
    } catch (_) {
      // keep default list
    }
    if (mounted) setState(() {});
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('棋类合集')),
      body: ListView(
        children: [
          for (final g in _games)
            ListTile(
              title: Text(_gameLabel(g)),
              trailing: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  TextButton(
                    onPressed: () => Navigator.push(
                      context,
                      MaterialPageRoute(
                        builder: (_) => GomokuPage(
                          game: g,
                          titlePrefix: _gameLabel(g),
                        ),
                      ),
                    ),
                    child: const Text('人机'),
                  ),
                  const SizedBox(width: 8),
                  FilledButton(
                    onPressed: () => Navigator.push(
                      context,
                      MaterialPageRoute(builder: (_) => RoomPage(game: g)),
                    ),
                    child: const Text('局域网'),
                  ),
                ],
              ),
            ),
        ],
      ),
    );
  }
}
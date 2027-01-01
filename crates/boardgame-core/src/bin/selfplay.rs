//! Self-play smoke test: two MCTS agents play a full game.
//!
//! Run with: cargo run -p boardgame-core --bin selfplay
//! Later this becomes the training-side data generator.

use boardgame_core::game::Game;
use boardgame_core::games::gomoku::Gomoku;
use boardgame_core::mcts;

fn main() {
    let g = Gomoku::standard();
    let mut s = g.initial();
    let mut seed: u64 = 0x2531_0101;
    let mut moves = 0;
    while g.is_terminal(&s).is_none() {
        let stats = mcts::search(&g, &s, 150, seed);
        let m = stats.first().expect("legal moves exist").m;
        let mover = s.to_move;
        s = g.apply(&s, m);
        println!("P{mover} move {} -> hash {:016x}", m, g.hash(&s));
        moves += 1;
        // Different seed per move so both sides play differently.
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    }
    println!("game over after {moves} moves: {:?}", g.is_terminal(&s));
    println!("replay log: {:?}", s.history);
}
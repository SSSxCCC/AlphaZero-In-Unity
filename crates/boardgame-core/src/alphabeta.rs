//! Negamax + alpha-beta search over any [`Game`], with pluggable evaluation.
//!
//! Used for tier-1 games (small boards) and as the fallback / easy-difficulty
//! engine. A transposition table and move ordering can be added later.

use crate::game::{Game, GameState, Outcome, Player};

pub trait Evaluator: Send + Sync {
    /// Static evaluation of `s` from `player`'s point of view (higher = better).
    fn evaluate(&self, s: &GameState, player: Player) -> f32;
}

/// Returns the negamax value of `s` for `s.to_move`.
pub fn negamax(
    game: &dyn Game,
    eval: &dyn Evaluator,
    s: &GameState,
    depth: i32,
    mut alpha: f32,
    beta: f32,
) -> f32 {
    if let Some(outcome) = game.is_terminal(s) {
        return match outcome {
            Outcome::Win(w) if w == s.to_move => 1.0 + depth as f32,
            Outcome::Win(_) => -(1.0 + depth as f32),
            Outcome::Draw => 0.0,
        };
    }
    if depth <= 0 {
        return eval.evaluate(s, s.to_move);
    }
    let mut best = f32::NEG_INFINITY;
    for m in game.legal_moves(s) {
        let child = game.apply(s, m);
        let v = -negamax(game, eval, &child, depth - 1, -beta, -alpha);
        if v > best {
            best = v;
        }
        if best > alpha {
            alpha = best;
        }
        if alpha >= beta {
            break; // cutoff
        }
    }
    best
}

/// Picks the best root move at the given search depth.
pub fn best_move(
    game: &dyn Game,
    eval: &dyn Evaluator,
    s: &GameState,
    depth: i32,
) -> Option<u32> {
    let mut best: Option<u32> = None;
    let mut best_v = f32::NEG_INFINITY;
    let mut alpha = f32::NEG_INFINITY;
    for m in game.legal_moves(s) {
        let child = game.apply(s, m);
        let v = -negamax(game, eval, &child, depth - 1, f32::NEG_INFINITY, -alpha);
        if v > best_v {
            best_v = v;
            best = Some(m);
        }
        if v > alpha {
            alpha = v;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::gomoku::{Gomoku, GomokuEvaluator};
    use crate::game::GameState;
    use crate::game::EMPTY;

    #[test]
    fn best_move_is_legal_on_empty_board() {
        let g = Gomoku::standard();
        let eval = GomokuEvaluator { game: g.clone() };
        let s = g.initial();
        let m = best_move(&g, &eval, &s, 2).expect("a move");
        assert!(g.legal_moves(&s).contains(&m));
    }

    #[test]
    fn blocks_an_open_three() {
        let g = Gomoku::standard();
        let eval = GomokuEvaluator {
            game: Gomoku::standard(),
        };
        // Player 1 has an open three on row 7 (cols 5..8). Player 2 to move.
        let mut board = vec![EMPTY; 15 * 15];
        for c in 5..8 {
            board[7 * 15 + c] = 1;
        }
        let s = GameState {
            board,
            to_move: 2,
            history: vec![],
        };
        let m = best_move(&g, &eval, &s, 2).expect("a move");
        let (r, c) = ((m / 15) as usize, (m % 15) as usize);
        assert_eq!(r, 7, "must block on the threatened row");
        assert!(c == 4 || c == 8, "must block at an end of the three, got ({r},{c})");
    }
}
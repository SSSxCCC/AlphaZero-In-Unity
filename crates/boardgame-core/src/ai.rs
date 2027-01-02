//! Per-game AI with difficulty tiers.
//!
//! Tier-1 style: negamax + alpha-beta over candidate moves (cells near the
//! action), with a pluggable evaluator. Difficulty = search depth + randomness.
//! MCTS / neural nets plug into the same entry point later.

use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;

use crate::alphabeta::Evaluator;
use crate::games::gomoku::{Gomoku, GomokuEvaluator};
use crate::game::{Game, GameState, Outcome, EMPTY};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Difficulty {
    Easy,
    Normal,
    Hard,
    Expert,
}

impl Difficulty {
    pub fn depth(self) -> i32 {
        match self {
            Difficulty::Easy => 1,
            Difficulty::Normal => 2,
            Difficulty::Hard => 3,
            Difficulty::Expert => 4,
        }
    }
}

/// Cells within `radius` of any stone (center if the board is empty).
fn candidate_moves(g: &Gomoku, s: &GameState, radius: usize) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut any = false;
    for r in 0..g.size {
        for c in 0..g.size {
            let idx = g.cell(r, c);
            if s.board[idx] == EMPTY {
                continue;
            }
            any = true;
            let r0 = r.saturating_sub(radius);
            let c0 = c.saturating_sub(radius);
            let r1 = (r + radius).min(g.size - 1);
            let c1 = (c + radius).min(g.size - 1);
            for rr in r0..=r1 {
                for cc in c0..=c1 {
                    let k = g.cell(rr, cc);
                    if s.board[k] == EMPTY && !out.contains(&(k as u32)) {
                        out.push(k as u32);
                    }
                }
            }
        }
    }
    if !any {
        let center = g.size / 2;
        out.push(g.cell(center, center) as u32);
    }
    out
}

fn negamax_c(
    g: &Gomoku,
    eval: &GomokuEvaluator,
    s: &GameState,
    depth: i32,
    mut alpha: f32,
    beta: f32,
) -> f32 {
    use crate::game::Outcome;
    if let Some(outcome) = g.is_terminal(s) {
        // Terminal scores must dominate the evaluator's 4^k weights (a four
        // alone scores 256), otherwise the search prefers "shape" over a win.
        return match outcome {
            Outcome::Win(w) if w == s.to_move => 10_000.0 + depth as f32,
            Outcome::Win(_) => -(10_000.0 + depth as f32),
            Outcome::Draw => 0.0,
        };
    }
    if depth <= 0 {
        return eval.evaluate(s, s.to_move);
    }
    // Order moves by the static value of the resulting position (cheap pruning win).
    let mut moves = candidate_moves(g, s, 2);
    let eval_ref = eval;
    moves.sort_by(|&a, &b| {
        let va = eval_ref.evaluate(&g.apply(s, a), s.to_move);
        let vb = eval_ref.evaluate(&g.apply(s, b), s.to_move);
        vb.partial_cmp(&va).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut best = f32::NEG_INFINITY;
    for m in moves {
        let child = g.apply(s, m);
        let v = -negamax_c(g, eval_ref, &child, depth - 1, -beta, -alpha);
        if v > best {
            best = v;
        }
        if best > alpha {
            alpha = best;
        }
        if alpha >= beta {
            break;
        }
    }
    best
}

/// Picks the AI move for the side to move. `seed` adds variety for Easy mode.
pub fn gomoku_ai_move(
    g: &Gomoku,
    s: &GameState,
    difficulty: Difficulty,
    seed: u64,
) -> Option<u32> {
    let candidates = candidate_moves(g, s, 2);
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        return Some(candidates[0]);
    }
    // Immediate-win and immediate-block shortcuts: never miss a completed
    // five, and never let the opponent complete one unopposed.
    let me = s.to_move;
    let other: u8 = if me == 1 { 2 } else { 1 };
    for &m in &candidates {
        let child = g.apply(s, m);
        if matches!(g.is_terminal(&child), Some(Outcome::Win(w)) if w == me) {
            return Some(m);
        }
    }
    for &m in &candidates {
        let mut threat = s.board.clone();
        threat[m as usize] = other;
        if g.winner(&threat) == Some(other) {
            return Some(m);
        }
    }
    // Easy: mostly random with a small chance of a depth-1 reply.
    if difficulty == Difficulty::Easy {
        let mut rng = StdRng::seed_from_u64(seed);
        if rng.random_range(0..4u32) != 0 {
            let idx = rng.random_range(0..candidates.len());
            return Some(candidates[idx]);
        }
    }
    let eval = GomokuEvaluator {
        game: g.clone(),
    };
    let depth = difficulty.depth();
    let mut best: Option<u32> = None;
    let mut best_v = f32::NEG_INFINITY;
    let mut alpha = f32::NEG_INFINITY;
    for m in candidates {
        let child = g.apply(s, m);
        let v = -negamax_c(g, &eval, &child, depth - 1, f32::NEG_INFINITY, -alpha);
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

/// Generic negamax over any [`Game`] with a pluggable evaluator (no move
/// ordering: new games keep branching small).
fn negamax_dyn(
    g: &dyn Game,
    eval: &dyn Evaluator,
    s: &GameState,
    depth: i32,
    mut alpha: f32,
    beta: f32,
) -> f32 {
    if let Some(outcome) = g.is_terminal(s) {
        return match outcome {
            Outcome::Win(w) if w == s.to_move => 10_000.0 + depth as f32,
            Outcome::Win(_) => -(10_000.0 + depth as f32),
            Outcome::Draw => 0.0,
        };
    }
    if depth <= 0 {
        return eval.evaluate(s, s.to_move);
    }
    let mut best = f32::NEG_INFINITY;
    for m in g.legal_moves(s) {
        let child = g.apply(s, m);
        let v = -negamax_dyn(g, eval, &child, depth - 1, -beta, -alpha);
        if v > best {
            best = v;
        }
        if best > alpha {
            alpha = best;
        }
        if alpha >= beta {
            break;
        }
    }
    best
}

/// Generic AI move for any registered game: immediate-win shortcut, Easy
/// randomness, then a root search over legal moves.
pub fn search_move(
    g: &dyn Game,
    eval: &dyn Evaluator,
    s: &GameState,
    difficulty: Difficulty,
    seed: u64,
) -> Option<u32> {
    let candidates = g.legal_moves(s);
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        return Some(candidates[0]);
    }
    let me = s.to_move;
    for &m in &candidates {
        if matches!(g.is_terminal(&g.apply(s, m)), Some(Outcome::Win(w)) if w == me) {
            return Some(m);
        }
    }
    if difficulty == Difficulty::Easy {
        let mut rng = StdRng::seed_from_u64(seed);
        if rng.random_range(0..4u32) != 0 {
            let idx = rng.random_range(0..candidates.len());
            return Some(candidates[idx]);
        }
    }
    let depth = difficulty.depth();
    let mut best: Option<u32> = None;
    let mut best_v = f32::NEG_INFINITY;
    let mut alpha = f32::NEG_INFINITY;
    for m in candidates {
        let child = g.apply(s, m);
        let v = -negamax_dyn(g, eval, &child, depth - 1, f32::NEG_INFINITY, -alpha);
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
    use crate::game::EMPTY;

    fn position_with_open_three() -> (Gomoku, GameState) {
        let g = Gomoku::standard();
        let mut board = vec![EMPTY; g.size * g.size];
        for c in 5..8 {
            board[g.cell(7, c)] = 1;
        }
        let s = GameState {
            board,
            to_move: 2,
            history: vec![],
        };
        (g, s)
    }

    #[test]
    fn ai_blocks_open_three_at_normal_plus() {
        let (g, s) = position_with_open_three();
        for d in [
            Difficulty::Normal,
            Difficulty::Hard,
            Difficulty::Expert,
        ] {
            let m = gomoku_ai_move(&g, &s, d, 1).expect("move");
            let (r, c) = ((m / g.size as u32) as usize, (m % g.size as u32) as usize);
            assert_eq!(r, 7, "{d:?}: must answer on the threatened row");
            assert!(c == 4 || c == 8, "{d:?}: must block an end, got ({r},{c})");
        }
    }

    #[test]
    fn ai_takes_an_immediate_win() {
        let g = Gomoku::standard();
        let mut board = vec![EMPTY; g.size * g.size];
        // AI (player 2) has an open three; it must complete four/five.
        for c in 5..8 {
            board[g.cell(7, c)] = 2;
        }
        // Player 1 has an unrelated stone.
        board[g.cell(0, 0)] = 1;
        let s = GameState {
            board,
            to_move: 2,
            history: vec![],
        };
        let m = gomoku_ai_move(&g, &s, Difficulty::Normal, 7).expect("move");
        let (r, c) = ((m / g.size as u32) as usize, (m % g.size as u32) as usize);
        assert_eq!(r, 7);
        assert!(c == 4 || c == 8, "must extend the three, got ({r},{c})");
    }

    #[test]
    fn ai_completes_four_into_five_at_every_tier() {
        let g = Gomoku::standard();
        let mut board = vec![EMPTY; g.size * g.size];
        // AI (player 2) has an open four; the fifth cell must be taken.
        for c in 5..9 {
            board[g.cell(7, c)] = 2;
        }
        board[g.cell(0, 0)] = 1;
        let s = GameState {
            board,
            to_move: 2,
            history: vec![],
        };
        for d in [
            Difficulty::Easy,
            Difficulty::Normal,
            Difficulty::Hard,
            Difficulty::Expert,
        ] {
            let m = gomoku_ai_move(&g, &s, d, 3).expect("move");
            assert!(
                m == g.cell(7, 4) as u32 || m == g.cell(7, 9) as u32,
                "{d:?}: must complete the five, got {m}"
            );
            let child = g.apply(&s, m);
            assert_eq!(g.winner(&child.board), Some(2), "{d:?}: completing the five must win");
        }
    }

    #[test]
    fn ai_blocks_an_open_four() {
        let g = Gomoku::standard();
        let mut board = vec![EMPTY; g.size * g.size];
        // Player 1 has an open four; AI (2) must take one of the ends.
        for c in 5..9 {
            board[g.cell(7, c)] = 1;
        }
        board[g.cell(0, 0)] = 2;
        let s = GameState {
            board,
            to_move: 2,
            history: vec![],
        };
        for d in [
            Difficulty::Normal,
            Difficulty::Hard,
            Difficulty::Expert,
        ] {
            let m = gomoku_ai_move(&g, &s, d, 5).expect("move");
            assert!(
                m == g.cell(7, 4) as u32 || m == g.cell(7, 9) as u32,
                "{d:?}: must block an end, got {m}"
            );
        }
    }

    #[test]
    fn connect4_ai_takes_immediate_win() {
        use crate::games::connect4::{Connect4, Connect4Evaluator};
        let g = Connect4::standard();
        // Player 2 owns column 2 rows 3..5; completing row 2 wins.
        let mut board = vec![EMPTY; 42];
        for r in [3usize, 4, 5] {
            board[g.cell(r, 2)] = 2;
        }
        board[g.cell(0, 0)] = 1;
        let s = GameState {
            board,
            to_move: 2,
            history: vec![],
        };
        let eval = Connect4Evaluator { game: g.clone() };
        for d in [
            Difficulty::Normal,
            Difficulty::Hard,
            Difficulty::Expert,
        ] {
            let m = search_move(&g, &eval, &s, d, 1).expect("move");
            assert_eq!(m, 2, "{d:?}: must complete the column");
            assert!(matches!(
                g.is_terminal(&g.apply(&s, m)),
                Some(Outcome::Win(2))
            ));
        }
    }

    #[test]
    fn reversi_ai_legal_and_deterministic() {
        use crate::games::reversi::{Reversi, ReversiEvaluator};
        let g = Reversi::standard();
        let s = g.initial();
        let eval = ReversiEvaluator { game: g.clone() };
        let legal = g.legal_moves(&s);
        for d in [
            Difficulty::Easy,
            Difficulty::Normal,
            Difficulty::Hard,
            Difficulty::Expert,
        ] {
            let m = search_move(&g, &eval, &s, d, 9).expect("move");
            assert!(legal.contains(&m), "{d:?}: illegal move {m}");
        }
        let a = search_move(&g, &eval, &s, Difficulty::Hard, 5);
        let b = search_move(&g, &eval, &s, Difficulty::Hard, 5);
        assert_eq!(a, b);
    }

    #[test]
    fn easy_mode_is_legal() {
        let (g, s) = position_with_open_three();
        let legal = g.legal_moves(&s);
        for seed in 0..20u64 {
            let m = gomoku_ai_move(&g, &s, Difficulty::Easy, seed).expect("move");
            assert!(legal.contains(&m));
        }
    }
}
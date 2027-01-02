//! Gomoku (five in a row): rules + line-based evaluator.
//!
//! Tier-1 style game: small board, exact search (alpha-beta) is strong here;
//! MCTS/AlphaZero can be added later for higher tiers.

use crate::alphabeta::Evaluator;
use crate::game::{fnv1a, Game, GameState, Outcome, Player, EMPTY};

#[derive(Clone)]
pub struct Gomoku {
    pub size: usize,
    pub win_length: usize,
}

impl Gomoku {
    pub fn standard() -> Self {
        Self {
            size: 15,
            win_length: 5,
        }
    }

    pub fn cell(&self, r: usize, c: usize) -> usize {
        r * self.size + c
    }

    fn inside(&self, r: isize, c: isize) -> bool {
        r >= 0 && c >= 0 && (r as usize) < self.size && (c as usize) < self.size
    }

    /// Returns the winner if any line of `win_length` is complete.
    pub fn winner(&self, board: &[u8]) -> Option<Player> {
        self.winner_line(board).map(|(p, _)| p)
    }

    /// Winner plus the exact cells of the winning line (UI highlight).
    pub fn winner_line(&self, board: &[u8]) -> Option<(Player, Vec<usize>)> {
        const DIRS: [(isize, isize); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];
        for r in 0..self.size {
            for c in 0..self.size {
                let p = board[self.cell(r, c)];
                if p == EMPTY {
                    continue;
                }
                for (dr, dc) in DIRS {
                    // Only count runs that START at this cell.
                    let pr = r as isize - dr;
                    let pc = c as isize - dc;
                    if self.inside(pr, pc) && board[self.cell(pr as usize, pc as usize)] == p {
                        continue;
                    }
                    let mut count = 0;
                    let mut rr = r as isize;
                    let mut cc = c as isize;
                    while self.inside(rr, cc) && board[self.cell(rr as usize, cc as usize)] == p {
                        count += 1;
                        rr += dr;
                        cc += dc;
                    }
                    if count >= self.win_length {
                        let mut line = Vec::with_capacity(count);
                        let mut lr = r;
                        let mut lc = c;
                        for _ in 0..count {
                            line.push(self.cell(lr, lc));
                            lr = (lr as isize + dr) as usize;
                            lc = (lc as isize + dc) as usize;
                        }
                        return Some((p, line));
                    }
                }
            }
        }
        None
    }
}

impl Game for Gomoku {
    fn name(&self) -> &'static str {
        "gomoku"
    }

    fn width(&self) -> usize {
        self.size
    }

    fn height(&self) -> usize {
        self.size
    }

    fn initial(&self) -> GameState {
        GameState::new(vec![EMPTY; self.size * self.size], 1)
    }

    fn is_terminal(&self, s: &GameState) -> Option<Outcome> {
        if let Some(w) = self.winner(&s.board) {
            return Some(Outcome::Win(w));
        }
        if s.board.iter().all(|&c| c != EMPTY) {
            Some(Outcome::Draw)
        } else {
            None
        }
    }

    fn legal_moves(&self, s: &GameState) -> Vec<u32> {
        s.board
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c == EMPTY)
            .map(|(i, _)| i as u32)
            .collect()
    }

    fn apply(&self, s: &GameState, m: u32) -> GameState {
        let mut board = s.board.clone();
        board[m as usize] = s.to_move;
        let mut history = s.history.clone();
        history.push(m);
        GameState {
            board,
            to_move: if s.to_move == 1 { 2 } else { 1 },
            history,
        }
    }

    fn hash(&self, s: &GameState) -> u64 {
        let mut data = s.board.clone();
        data.push(s.to_move);
        fnv1a(&data)
    }

    fn win_line(&self, s: &GameState) -> Option<Vec<usize>> {
        self.winner_line(&s.board).map(|(_, line)| line)
    }
}

/// Line-window heuristic evaluator: positive = good for `player`.
///
/// For every window of `win_length` cells: a window containing only one
/// player's stones contributes exponentially by count; mixed windows score 0.
pub struct GomokuEvaluator {
    pub game: Gomoku,
}

impl Evaluator for GomokuEvaluator {
    fn evaluate(&self, s: &GameState, player: Player) -> f32 {
        let g = &self.game;
        let other = if player == 1 { 2 } else { 1 };
        let weight = |k: usize| 4.0f32.powi(k as i32);
        let mut score = 0.0f32;
        for r in 0..g.size {
            for c in 0..g.size {
                for (dr, dc) in [(0isize, 1isize), (1, 0), (1, 1), (1, -1)] {
                    let er = r as isize + dr * (g.win_length as isize - 1);
                    let ec = c as isize + dc * (g.win_length as isize - 1);
                    if !g.inside(er, ec) {
                        continue;
                    }
                    let mut mine = 0usize;
                    let mut theirs = 0usize;
                    for k in 0..g.win_length {
                        let rr = r as isize + dr * k as isize;
                        let cc = c as isize + dc * k as isize;
                        match s.board[g.cell(rr as usize, cc as usize)] {
                            p if p == player => mine += 1,
                            p if p == other => theirs += 1,
                            _ => {}
                        }
                    }
                    if theirs == 0 {
                        score += weight(mine);
                    }
                    if mine == 0 {
                        score -= weight(theirs);
                    }
                }
            }
        }
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::replay_hashes;

    fn empty_game() -> (Gomoku, GameState) {
        let g = Gomoku::standard();
        let s = g.initial();
        (g, s)
    }

    #[test]
    fn initial_state_is_empty() {
        let (g, s) = empty_game();
        assert_eq!(s.board.len(), g.size * g.size);
        assert!(s.board.iter().all(|&c| c == EMPTY));
        assert_eq!(s.to_move, 1);
        assert_eq!(g.is_terminal(&s), None);
    }

    #[test]
    fn apply_places_and_switches_player() {
        let (g, s) = empty_game();
        let s2 = g.apply(&s, 112); // center of 15x15
        assert_eq!(s2.board[112], 1);
        assert_eq!(s2.to_move, 2);
        assert_eq!(s2.history, vec![112]);
    }

    #[test]
    fn horizontal_five_wins() {
        let (g, s) = empty_game();
        let mut board = s.board.clone();
        for c in 3..8 {
            board[g.cell(7, c)] = 1;
        }
        assert_eq!(g.winner(&board), Some(1));
        let s2 = GameState {
            board,
            to_move: 2,
            history: vec![],
        };
        assert_eq!(g.is_terminal(&s2), Some(Outcome::Win(1)));
    }

    #[test]
    fn diagonal_five_wins() {
        let (g, _) = empty_game();
        let mut board = vec![EMPTY; g.size * g.size];
        for k in 0..5 {
            board[g.cell(2 + k, 2 + k)] = 2;
        }
        assert_eq!(g.winner(&board), Some(2));
    }

    #[test]
    fn four_in_a_row_is_not_a_win() {
        let (g, _) = empty_game();
        let mut board = vec![EMPTY; g.size * g.size];
        for c in 3..7 {
            board[g.cell(7, c)] = 1;
        }
        assert_eq!(g.winner(&board), None);
    }

    #[test]
    fn replay_hashes_are_deterministic_and_order_sensitive() {
        let (g, s) = empty_game();
        let mut log = vec![];
        let mut cur = s.clone();
        let mut expected = vec![g.hash(&cur)];
        // A short scripted opening.
        for m in [112u32, 98, 113, 97] {
            cur = g.apply(&cur, m);
            log.push(m);
            expected.push(g.hash(&cur));
        }
        let replayed = replay_hashes(&g, &log);
        assert_eq!(replayed, expected);

        // Different order -> different hashes.
        let log2 = [112u32, 113, 98, 97];
        assert_ne!(replay_hashes(&g, &log2), expected);
    }

    #[test]
    fn evaluator_prefers_own_line() {
        let eval = GomokuEvaluator {
            game: Gomoku::standard(),
        };
        let mut board = vec![EMPTY; 15 * 15];
        // Player 1 open three.
        for c in 5..8 {
            board[7 * 15 + c] = 1;
        }
        let s = GameState {
            board,
            to_move: 2,
            history: vec![],
        };
        assert!(eval.evaluate(&s, 1) > 0.0);
        assert!(eval.evaluate(&s, 2) < 0.0);
    }
}
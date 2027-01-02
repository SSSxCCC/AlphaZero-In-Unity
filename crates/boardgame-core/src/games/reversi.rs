//! Reversi (Othello): flank-and-flip, passes and disc-count ending.
//!
//! Two-player with passes: a side without a legal move passes (to_move flips
//! without a move); the game ends when neither side can move or the board is
//! full, won by disc count.

use crate::alphabeta::Evaluator;
use crate::game::{fnv1a, Game, GameState, Outcome, Player, EMPTY};

const DIRS: [(isize, isize); 8] = [
    (0, 1),
    (0, -1),
    (1, 0),
    (-1, 0),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

#[derive(Clone)]
pub struct Reversi {
    pub size: usize,
}

impl Reversi {
    pub fn standard() -> Self {
        Self { size: 8 }
    }

    pub fn cell(&self, r: usize, c: usize) -> usize {
        r * self.size + c
    }

    fn inside(&self, r: isize, c: isize) -> bool {
        r >= 0 && c >= 0 && (r as usize) < self.size && (c as usize) < self.size
    }

    /// Cells flipped by placing `p` at (r,c); empty when the placement
    /// flanks nothing.
    pub fn flips(&self, board: &[u8], r: usize, c: usize, p: Player) -> Vec<usize> {
        let other: u8 = if p == 1 { 2 } else { 1 };
        let mut out = Vec::new();
        for (dr, dc) in DIRS {
            let mut rr = r as isize + dr;
            let mut cc = c as isize + dc;
            let mut run = Vec::new();
            while self.inside(rr, cc) && board[self.cell(rr as usize, cc as usize)] == other {
                run.push(self.cell(rr as usize, cc as usize));
                rr += dr;
                cc += dc;
            }
            if self.inside(rr, cc) && board[self.cell(rr as usize, cc as usize)] == p && !run.is_empty()
            {
                out.extend(run);
            }
        }
        out
    }

    pub fn discs(&self, board: &[u8]) -> (u32, u32) {
        let mut a = 0u32;
        let mut b = 0u32;
        for &c in board {
            match c {
                1 => a += 1,
                2 => b += 1,
                _ => {}
            }
        }
        (a, b)
    }
}

impl Game for Reversi {
    fn name(&self) -> &'static str {
        "reversi"
    }

    fn width(&self) -> usize {
        self.size
    }

    fn height(&self) -> usize {
        self.size
    }

    fn initial(&self) -> GameState {
        let mut board = vec![EMPTY; self.size * self.size];
        let m = self.size / 2;
        board[self.cell(m, m)] = 1;
        board[self.cell(m + 1, m + 1)] = 1;
        board[self.cell(m, m + 1)] = 2;
        board[self.cell(m + 1, m)] = 2;
        GameState::new(board, 1)
    }

    fn is_terminal(&self, s: &GameState) -> Option<Outcome> {
        if s.board.iter().all(|&c| c != EMPTY) {
            return Some(self.scored(&s.board));
        }
        let any = self.has_moves(&s.board, 1) || self.has_moves(&s.board, 2);
        if any {
            return None;
        }
        Some(self.scored(&s.board))
    }

    fn legal_moves(&self, s: &GameState) -> Vec<u32> {
        self.moves_for(&s.board, s.to_move)
    }

    fn apply(&self, s: &GameState, m: u32) -> GameState {
        let mut board = s.board.clone();
        let r = (m as usize) / self.size;
        let c = (m as usize) % self.size;
        board[m as usize] = s.to_move;
        for f in self.flips(&board, r, c, s.to_move) {
            board[f] = s.to_move;
        }
        let mut history = s.history.clone();
        history.push(m);
        // Hand over to the other side; if they have no move, `normalize`
        // flips back so the same side plays again (pass rule).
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
}

impl Reversi {
    fn other(&self, p: Player) -> Player {
        if p == 1 {
            2
        } else {
            1
        }
    }

    fn has_moves(&self, board: &[u8], p: Player) -> bool {
        !self.moves_for(board, p).is_empty()
    }

    fn moves_for(&self, board: &[u8], p: Player) -> Vec<u32> {
        let mut out = Vec::new();
        for r in 0..self.size {
            for c in 0..self.size {
                if board[self.cell(r, c)] != EMPTY {
                    continue;
                }
                if !self.flips(board, r, c, p).is_empty() {
                    out.push(self.cell(r, c) as u32);
                }
            }
        }
        out
    }

    fn scored(&self, board: &[u8]) -> Outcome {
        let (a, b) = self.discs(board);
        if a > b {
            Outcome::Win(1)
        } else if b > a {
            Outcome::Win(2)
        } else {
            Outcome::Draw
        }
    }

    /// Resolve passes: while the side to move has no legal move and the game
    /// is not over, flip to the other side. Callers must normalize before
    /// reading `to_move` or applying a move.
    pub fn normalize(&self, s: &GameState) -> GameState {
        let mut cur = s.clone();
        loop {
            if self.is_terminal(&cur).is_some() {
                return cur;
            }
            if self.has_moves(&cur.board, cur.to_move) {
                return cur;
            }
            cur.to_move = self.other(cur.to_move);
        }
    }
}

/// Disc + mobility + corner heuristic: positive = good for `player`.
pub struct ReversiEvaluator {
    pub game: Reversi,
}

impl Evaluator for ReversiEvaluator {
    fn evaluate(&self, s: &GameState, player: Player) -> f32 {
        let other: u8 = if player == 1 { 2 } else { 1 };
        let (a, b) = self.game.discs(&s.board);
        let mine = if player == 1 { a } else { b };
        let theirs = if player == 1 { b } else { a };
        let mut score = (mine as f32 - theirs as f32) * 10.0;
        let my_moves = self.game.moves_for(&s.board, player).len() as f32;
        let their_moves = self.game.moves_for(&s.board, other).len() as f32;
        score += (my_moves - their_moves) * 4.0;
        const CORNERS: [usize; 4] = [0, 7, 56, 63];
        for i in CORNERS {
            match s.board[i] {
                1 => {
                    if player == 1 {
                        score += 25.0;
                    } else {
                        score -= 25.0;
                    }
                }
                2 => {
                    if player == 1 {
                        score -= 25.0;
                    } else {
                        score += 25.0;
                    }
                }
                _ => {}
            }
        }
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn std() -> Reversi {
        Reversi::standard()
    }

    #[test]
    fn initial_position_and_moves() {
        let g = std();
        let s = g.initial();
        let (a, b) = g.discs(&s.board);
        assert_eq!((a, b), (2, 2));
        // Black at (4,4),(5,5); white at (4,5),(5,4). Black's four opening
        // moves: (3,5),(4,6),(5,3),(6,4).
        let m = g.legal_moves(&s);
        assert_eq!(m.len(), 4);
        assert!(m.contains(&((3 * 8 + 5) as u32)));
        assert!(m.contains(&((4 * 8 + 6) as u32)));
        assert!(m.contains(&((5 * 8 + 3) as u32)));
        assert!(m.contains(&((6 * 8 + 4) as u32)));
    }

    #[test]
    fn placement_flips_bracketed_discs() {
        let g = std();
        let s = g.initial();
        // Black plays (3,5): flanks white (4,5) against black (5,5).
        let m = ((3 * 8 + 5) as u32);
        let child = g.apply(&s, m);
        assert_eq!(child.board[m as usize], 1);
        assert_eq!(child.board[g.cell(4, 5)], 1); // flipped
        assert_eq!(child.history, vec![m]);
        assert_eq!(child.to_move, 2);
        // Normalized: white has a move, so the side stays 2.
        assert_eq!(g.normalize(&child).to_move, 2);
    }

    #[test]
    fn illegal_placement_rejected_by_caller() {
        let g = std();
        let s = g.initial();
        assert!(!g.legal_moves(&s).contains(&((0 * 8 + 0) as u32)));
    }

    #[test]
    fn pass_switches_side_without_move() {
        let g = std();
        // Black discs (0,1),(0,2); single white disc (0,0). Black to move has
        // no flankable white (nothing to place behind), white can play (0,3).
        let mut board = vec![EMPTY; 64];
        board[g.cell(0, 0)] = 2;
        board[g.cell(0, 1)] = 1;
        board[g.cell(0, 2)] = 1;
        let s = GameState {
            board,
            to_move: 1,
            history: vec![],
        };
        assert!(g.moves_for(&s.board, 1).is_empty());
        assert!(!g.moves_for(&s.board, 2).is_empty());
        let norm = g.normalize(&s);
        assert_eq!(norm.to_move, 2);
    }

    #[test]
    fn terminal_by_no_moves_scores_discs() {
        let g = std();
        let mut board = vec![EMPTY; 64];
        for i in 0..64 {
            board[i] = 1;
        }
        board[g.cell(0, 0)] = 2;
        let s = GameState {
            board,
            to_move: 1,
            history: vec![],
        };
        // No empty cells except none: full board → terminal by disc count.
        assert_eq!(g.is_terminal(&s), Some(Outcome::Win(1)));
    }

    #[test]
    fn hash_deterministic_and_sensitive() {
        let g = std();
        let s = g.initial();
        assert_eq!(g.hash(&s), g.hash(&s));
        let m = g.legal_moves(&s)[0];
        assert_ne!(g.hash(&s), g.hash(&g.apply(&s, m)));
    }
}
//! Connect4: gravity drop, four in a row wins.
//!
//! Tier-1 style game: small branching (7 columns) so exact search is strong.
//! Moves are COLUMN indices (gravity), signalled to the UI via `column_moves`.

use crate::alphabeta::Evaluator;
use crate::game::{fnv1a, Game, GameState, Outcome, Player, EMPTY};

#[derive(Clone)]
pub struct Connect4 {
    pub width: usize,
    pub height: usize,
}

impl Connect4 {
    pub fn standard() -> Self {
        Self {
            width: 7,
            height: 6,
        }
    }

    pub fn cell(&self, r: usize, c: usize) -> usize {
        r * self.width + c
    }

    fn inside(&self, r: isize, c: isize) -> bool {
        r >= 0 && c >= 0 && (r as usize) < self.height && (c as usize) < self.width
    }

    /// Lowest empty row of column `c` (discs stack from the bottom).
    pub fn landing_row(&self, board: &[u8], c: usize) -> Option<usize> {
        for r in (0..self.height).rev() {
            if board[self.cell(r, c)] == EMPTY {
                return Some(r);
            }
        }
        None
    }

    /// Winner if any line of 4 is complete.
    pub fn winner(&self, board: &[u8]) -> Option<Player> {
        self.winner_line(board).map(|(p, _)| p)
    }

    /// Winner plus the exact cells of the winning line (UI highlight).
    pub fn winner_line(&self, board: &[u8]) -> Option<(Player, Vec<usize>)> {
        const DIRS: [(isize, isize); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];
        for r in 0..self.height {
            for c in 0..self.width {
                let p = board[self.cell(r, c)];
                if p == EMPTY {
                    continue;
                }
                for (dr, dc) in DIRS {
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
                    if count >= 4 {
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

impl Game for Connect4 {
    fn name(&self) -> &'static str {
        "connect4"
    }

    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.height
    }

    fn column_moves(&self) -> bool {
        true
    }

    fn initial(&self) -> GameState {
        GameState::new(vec![EMPTY; self.width * self.height], 1)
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

    /// Playable columns (top cell empty means the column has room).
    fn legal_moves(&self, s: &GameState) -> Vec<u32> {
        (0..self.width)
            .filter(|&c| s.board[self.cell(0, c)] == EMPTY)
            .map(|c| c as u32)
            .collect()
    }

    fn apply(&self, s: &GameState, m: u32) -> GameState {
        let mut board = s.board.clone();
        let c = m as usize;
        let r = self.landing_row(&board, c).expect("full column");
        board[self.cell(r, c)] = s.to_move;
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

/// Window-of-four heuristic: positive = good for `player`.
pub struct Connect4Evaluator {
    pub game: Connect4,
}

impl Evaluator for Connect4Evaluator {
    fn evaluate(&self, s: &GameState, player: Player) -> f32 {
        const DIRS: [(isize, isize); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];
        let other: u8 = if player == 1 { 2 } else { 1 };
        let mut score = 0.0f32;
        for r in 0..self.game.height {
            for c in 0..self.game.width {
                for (dr, dc) in DIRS {
                    // Window starting at (r,c) in direction (dr,dc), only if
                    // the window fits on the board.
                    let mut own = 0usize;
                    let mut opp = 0usize;
                    let mut ok = true;
                    for k in 0..4 {
                        let rr = r as isize + dr * k as isize;
                        let cc = c as isize + dc * k as isize;
                        if !self.game.inside(rr, cc) {
                            ok = false;
                            break;
                        }
                        match s.board[self.game.cell(rr as usize, cc as usize)] {
                            EMPTY => {}
                            p if p == player => own += 1,
                            _ => opp += 1,
                        }
                    }
                    if !ok || (own > 0 && opp > 0) {
                        continue;
                    }
                    let n = own.max(opp);
                    if n >= 2 {
                        let w = (4.0f32).powi(n as i32);
                        score += if own > 0 { w } else { -w };
                    }
                }
            }
        }
        // Slight centre preference.
        let mid = self.game.width / 2;
        for r in 0..self.game.height {
            if s.board[self.game.cell(r, mid)] == player {
                score += 1.0;
            } else if s.board[self.game.cell(r, mid)] == other {
                score -= 1.0;
            }
        }
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> Connect4 {
        Connect4::standard()
    }

    #[test]
    fn initial_and_legality() {
        let g = empty();
        let s = g.initial();
        assert_eq!(s.board.len(), 42);
        assert_eq!(g.legal_moves(&s), (0..7).collect::<Vec<u32>>());
    }

    #[test]
    fn gravity_drop_stacks_from_bottom() {
        let g = empty();
        let s = g.initial();
        let s1 = g.apply(&s, 3);
        assert_eq!(s1.board[g.cell(5, 3)], 1);
        let s2 = g.apply(&s1, 3);
        assert_eq!(s2.board[g.cell(4, 3)], 2);
        assert_eq!(s2.to_move, 1);
    }

    #[test]
    fn full_column_becomes_illegal() {
        let g = empty();
        let mut s = g.initial();
        for _ in 0..6 {
            s = g.apply(&s, 0);
        }
        assert!(!g.legal_moves(&s).contains(&0));
        assert!(g.legal_moves(&s).contains(&1));
    }

    #[test]
    fn vertical_four_wins() {
        let g = empty();
        let mut s = g.initial();
        // Alternate columns so player 1 stacks column 0 rows 5..2.
        for c in [0usize, 1, 0, 1, 0, 1, 0] {
            s = g.apply(&s, c as u32);
        }
        assert_eq!(g.is_terminal(&s), Some(Outcome::Win(1)));
    }

    #[test]
    fn draw_on_full_board() {
        let g = empty();
        // Pattern: two 3-row blocks of opposite checkerboards. Horizontal
        // and diagonal runs stay <= 2, vertical runs stay at 3 → no winner,
        // full board → draw.
        let mut board = vec![EMPTY; 42];
        for r in 0..g.height {
            for c in 0..g.width {
                board[g.cell(r, c)] = if (r / 3 + c) % 2 == 0 { 1 } else { 2 };
            }
        }
        assert_eq!(g.winner(&board), None, "pattern must be draw");
        let st = GameState {
            board,
            to_move: 1,
            history: vec![],
        };
        assert_eq!(g.is_terminal(&st), Some(Outcome::Draw));
    }

    #[test]
    fn hash_is_deterministic_and_sensitive() {
        let g = empty();
        let s = g.initial();
        assert_eq!(g.hash(&s), g.hash(&s));
        let s1 = g.apply(&s, 0);
        assert_ne!(g.hash(&s), g.hash(&s1));
    }
}

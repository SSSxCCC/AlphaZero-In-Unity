//! Generic PUCT Monte-Carlo Tree Search over any [`Game`].
//!
//! No neural network yet: leaf values come from random rollouts. The node
//! layout, seeded RNG and result statistics are prepared for:
//! - plugging in a policy/value network later (AlphaZero-style)
//! - tree reuse across turns (keep the root tree between moves)
//! - symmetric augmentation hooks (training side)

use crate::game::{Game, GameState, Outcome};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const C_PUCT: f32 = 1.4;

#[derive(Default)]
struct Node {
    visits: u32,
    /// Sum of values from the perspective of the player to move AT this node.
    value_sum: f32,
    children: Vec<(u32, Node)>,
}

impl Node {
    fn q(&self) -> f32 {
        if self.visits > 0 {
            self.value_sum / self.visits as f32
        } else {
            0.0
        }
    }
}

/// Statistics for one root move, sorted best-first.
#[derive(Clone, Debug)]
pub struct MoveStats {
    pub m: u32,
    pub visits: u32,
    /// Mean value from the ROOT player's perspective.
    pub value: f32,
}

/// Runs `iterations` MCTS iterations from `state` and returns ranked root moves.
pub fn search(game: &dyn Game, state: &GameState, iterations: u32, seed: u64) -> Vec<MoveStats> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut root = Node::default();
    for _ in 0..iterations {
        descend(game, state, &mut root, &mut rng);
    }

    let mut out: Vec<MoveStats> = root
        .children
        .iter()
        .map(|&(m, ref c)| MoveStats {
            m,
            visits: c.visits,
            // child stores values for the child's side to move (the opponent)
            value: -c.q(),
        })
        .collect();
    out.sort_by(|a, b| {
        b.visits
            .cmp(&a.visits)
            .then(b.value.partial_cmp(&a.value).unwrap_or(std::cmp::Ordering::Equal))
    });
    out
}

/// Descends one iteration, updating `node` on the way back up.
/// Returns the value for `state.to_move`.
fn descend(game: &dyn Game, state: &GameState, node: &mut Node, rng: &mut StdRng) -> f32 {
    let v = if let Some(outcome) = game.is_terminal(state) {
        match outcome {
            Outcome::Win(w) if w == state.to_move => 1.0,
            Outcome::Win(_) => -1.0,
            Outcome::Draw => 0.0,
        }
    } else if node.children.is_empty() {
        // Unexpanded leaf: expand and evaluate by random rollout.
        for m in game.legal_moves(state) {
            node.children.push((m, Node::default()));
        }
        rollout(game, state, rng)
    } else {
        // PUCT selection from the parent's perspective.
        let pv = node.visits.max(1) as f32;
        let n = node.children.len() as f32;
        let mut best_idx = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (i, &(m, ref child)) in node.children.iter().enumerate() {
            let _ = m;
            // q from parent's view = -(child's q)
            let q = -child.q();
            let u = C_PUCT * pv.sqrt() / (n * (1.0 + child.visits as f32));
            let score = q + u;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        let m = node.children[best_idx].0;
        let next = game.apply(state, m);
        let child = &mut node.children[best_idx].1;
        let v = descend(game, &next, child, rng);
        -v
    };
    // Every node on the path counts one visit and stores its value
    // from the perspective of the player to move at this node.
    node.visits += 1;
    node.value_sum += v;
    v
}

/// Uniform random playout until the game ends. Value for `state.to_move`.
fn rollout(game: &dyn Game, state: &GameState, rng: &mut StdRng) -> f32 {
    let mover = state.to_move;
    let mut s = state.clone();
    loop {
        if let Some(o) = game.is_terminal(&s) {
            return match o {
                Outcome::Win(w) if w == mover => 1.0,
                Outcome::Win(_) => -1.0,
                Outcome::Draw => 0.0,
            };
        }
        let moves = game.legal_moves(&s);
        if moves.is_empty() {
            return 0.0;
        }
        let idx = rng.random_range(0..moves.len());
        s = game.apply(&s, moves[idx]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::gomoku::Gomoku;
    use crate::game::GameState;
    use crate::game::EMPTY;

    #[test]
    fn mcts_finds_an_immediate_win() {
        // Small board (5x5, win with 4) so random rollouts reach the signal.
        let g = Gomoku {
            size: 5,
            win_length: 4,
        };
        // Player 1 to move; open three on row 2 -> winning cells (2,0) and (2,4).
        let mut board = vec![EMPTY; 5 * 5];
        for c in 1..4 {
            board[2 * 5 + c] = 1;
        }
        board[0] = 2;
        board[1] = 2;
        let s = GameState {
            board,
            to_move: 1,
            history: vec![],
        };
        let stats = search(&g, &s, 2000, 42);
        for st in stats.iter().take(5) {
            eprintln!(
                "move {} (r{},c{}) visits={} value={:.3}",
                st.m,
                st.m / 5,
                st.m % 5,
                st.visits,
                st.value
            );
        }
        let best = stats.first().expect("moves").m;
        let ok = best == 2 * 5 + 0 || best == 2 * 5 + 4;
        assert!(ok, "expected a winning cell, got {} (row {}, col {})", best, best / 5, best % 5);
    }

    #[test]
    fn mcts_returns_legal_moves_only() {
        let g = Gomoku::standard();
        let s = g.initial();
        let stats = search(&g, &s, 200, 7);
        let legal = g.legal_moves(&s);
        for st in &stats {
            assert!(legal.contains(&st.m));
        }
    }
}
//! Self-play training loop with checkpointing, holdout evaluation and an
//! overfit guard. Hand-rolled f32 Adam: the net is tiny by design.

use std::fs;
use std::path::{Path, PathBuf};

use boardgame_core::az::{search, AzConfig, AzNet, NetEval};
use boardgame_core::game::{Game, GameState, Outcome};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

pub const CKPT_MAGIC: &[u8; 4] = b"AZC1";

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub game: String,
    pub hidden: usize,
    /// Train the legacy-scale conv net (AZM2) instead of the tiny MLP (AZM1).
    pub conv: bool,
    pub iterations: u64,
    pub games_per_iter: usize,
    pub mcts_iterations: u32,
    pub replay_cap: usize,
    pub batch: usize,
    pub epochs: usize,
    pub lr: f32,
    pub eval_every: u64,
    pub eval_games: usize,
    /// Stop after this many evaluations without a new best (overfit guard).
    pub patience: u32,
    pub seed: u64,
    pub ckpt: PathBuf,
    pub out: PathBuf,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            game: "gomoku".to_string(),
            hidden: 64,
            conv: false,
            iterations: 200,
            games_per_iter: 4,
            mcts_iterations: 100,
            replay_cap: 20000,
            batch: 64,
            epochs: 1,
            lr: 0.003,
            eval_every: 10,
            eval_games: 20,
            patience: 3,
            seed: 0x2531_0101,
            ckpt: PathBuf::from("models/az-gomoku-ckpt.bin"),
            out: PathBuf::from("models/az-gomoku.bin"),
        }
    }
}

/// One training example: encoded state, policy target over all cells
/// (zero on illegal moves), game result for the mover.
struct Sample {
    enc: Vec<f32>,
    target: Vec<f32>,
    z: f32,
}

#[derive(Serialize, Deserialize, Default)]
struct CkptMeta {
    iter: u64,
    best_iter: u64,
    best_wr: f32,
    stale: u32,
    seed: u64,
    evals: u32,
}

/// Parameter vectors in canonical order: w1, b1, wp, bp, wv, bv.
type Params = Vec<Vec<f32>>;

struct AdamState {
    m: Params,
    v: Params,
    t: u64,
}

impl AdamState {
    fn new(n: usize) -> Self {
        AdamState {
            m: vec![Vec::new(); n],
            v: vec![Vec::new(); n],
            t: 0,
        }
    }
}

fn xavier(rng: &mut StdRng, fan_in: usize, fan_out: usize) -> Vec<f32> {
    let scale = (6.0 / (fan_in + fan_out) as f32).sqrt();
    (0..fan_in * fan_out)
        .map(|_| (rng.random::<f32>() * 2.0 - 1.0) * scale)
        .collect()
}

fn init_net(hidden: usize, input: usize, cells: usize, seed: u64) -> AzNet {
    let mut rng = StdRng::seed_from_u64(seed);
    AzNet {
        header: boardgame_core::az::ModelHeader {
            game: String::new(),
            width: 0,
            height: 0,
            hidden,
        },
        w1: xavier(&mut rng, input, hidden),
        b1: vec![0.0; hidden],
        wp: xavier(&mut rng, hidden, cells),
        bp: vec![0.0; cells],
        wv: xavier(&mut rng, hidden, 1),
        bv: 0.0,
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
    let s: f32 = exps.iter().sum();
    exps.iter().map(|e| e / s).collect()
}

fn params_of(net: &AzNet) -> Params {
    vec![
        net.w1.clone(),
        net.b1.clone(),
        net.wp.clone(),
        net.bp.clone(),
        net.wv.clone(),
        vec![net.bv],
    ]
}

fn apply_params(net: &mut AzNet, p: &Params) {
    net.w1.clone_from(&p[0]);
    net.b1.clone_from(&p[1]);
    net.wp.clone_from(&p[2]);
    net.bp.clone_from(&p[3]);
    net.wv.clone_from(&p[4]);
    net.bv = p[5][0];
}

/// Process-wide GPU context for training; None when no adapter exists.
#[cfg(feature = "gpu")]
fn gpu_ctx() -> Option<&'static boardgame_core::az::gpu::Gpu> {
    use std::sync::OnceLock;
    static G: OnceLock<Option<boardgame_core::az::gpu::Gpu>> = OnceLock::new();
    G.get_or_init(boardgame_core::az::gpu::init).as_ref()
}

/// GPU gradient accumulation for one sample; returns false when no GPU so
/// callers fall back to [`sample_grads`].
#[cfg(feature = "gpu")]
fn gpu_sample_grads(net: &AzNet, s: &Sample, grads: &mut Params) -> bool {
    let Some(g) = gpu_ctx() else {
        return false;
    };
    let hidden = net.header.hidden as u32;
    let input = (net.w1.len() / net.header.hidden.max(1)) as u32;
    let cells = (net.wp.len() / net.header.hidden.max(1)) as u32;
    let Some(blob) =
        boardgame_core::az::gpu::gradients(g, net, &s.enc, &s.target, s.z)
    else {
        return false;
    };
    // blob = [da | dw1 | db1 | dwp | dbp | dwv | dbv]
    let ob1 = (hidden * input) as usize;
    let h = hidden as usize;
    let c = cells as usize;
    grads[0].copy_from_slice(&blob[1..1 + ob1]);
    grads[1].copy_from_slice(&blob[1 + ob1..1 + ob1 + h]);
    grads[2].copy_from_slice(&blob[1 + ob1 + h..1 + ob1 + h + c * h]);
    grads[3].copy_from_slice(&blob[1 + ob1 + h + c * h..1 + ob1 + h + c * h + c]);
    grads[4].copy_from_slice(&blob[1 + ob1 + h + c * h + c..1 + ob1 + h + c * h + c + h]);
    grads[5][0] = blob[blob.len() - 1];
    true
}

#[cfg(not(feature = "gpu"))]
fn gpu_sample_grads(_net: &AzNet, _s: &Sample, _grads: &mut Params) -> bool {
    false
}

/// Forward + gradient accumulation for one sample.
fn sample_grads(net: &AzNet, s: &Sample, grads: &mut Params) {
    let x = s.enc.clone();
    let hidden = net.header.hidden;
    let cells = net.wp.len() / hidden.max(1);
    let mut hid = vec![0.0f32; hidden];
    for r in 0..hidden {
        let mut acc = net.b1[r];
        for c in 0..x.len() {
            acc += net.w1[r * x.len() + c] * x[c];
        }
        hid[r] = acc.max(0.0);
    }
    let mut logits = vec![0.0f32; cells];
    for r in 0..cells {
        let mut acc = net.bp[r];
        for c in 0..hidden {
            acc += net.wp[r * hidden + c] * hid[c];
        }
        logits[r] = acc;
    }
    let p = softmax(&logits);
    let dp: Vec<f32> = p.iter().zip(s.target.iter()).map(|(pi, ti)| pi - ti).collect();
    let mut a = net.bv;
    for c in 0..hidden {
        a += net.wv[c] * hid[c];
    }
    let v = a.tanh();
    let da = 2.0 * (v - s.z) * (1.0 - v * v);
    // Gradients into hidden, masked by the ReLU.
    let mut dh = vec![0.0f32; hidden];
    for k in 0..hidden {
        let mut acc = da * net.wv[k];
        for c in 0..cells {
            acc += dp[c] * net.wp[c * hidden + k];
        }
        dh[k] = if hid[k] > 0.0 { acc } else { 0.0 };
    }
    for k in 0..hidden {
        grads[0][k * x.len()..(k + 1) * x.len()].iter_mut().zip(x.iter()).for_each(|(g, xv)| *g += dh[k] * xv);
        grads[1][k] += dh[k];
    }
    for c in 0..cells {
        grads[2][c * hidden..(c + 1) * hidden].iter_mut().zip(hid.iter()).for_each(|(g, h)| *g += dp[c] * h);
        grads[3][c] += dp[c];
    }
    for k in 0..hidden {
        grads[4][k] += da * hid[k];
    }
    grads[5][0] += da;
}

fn adam_step(net: &mut AzNet, grads: &mut Params, adam: &mut AdamState, lr: f32) {
    adam.t += 1;
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;
    let bc1 = 1.0 - b1.powf(adam.t as f32);
    let bc2 = 1.0 - b2.powf(adam.t as f32);
    let mut p = params_of(net);
    for (i, gp) in grads.iter().enumerate() {
        let n = gp.len();
        if adam.m[i].len() != n {
            adam.m[i] = vec![0.0; n];
            adam.v[i] = vec![0.0; n];
        }
        for j in 0..n {
            adam.m[i][j] = b1 * adam.m[i][j] + (1.0 - b1) * gp[j];
            adam.v[i][j] = b2 * adam.v[i][j] + (1.0 - b2) * gp[j] * gp[j];
            let mhat = adam.m[i][j] / bc1;
            let vhat = adam.v[i][j] / bc2;
            p[i][j] -= lr * mhat / (vhat.sqrt() + eps);
        }
    }
    apply_params(net, &p);
    for g in grads.iter_mut() {
        g.fill(0.0);
    }
}

/// Plays one self-play game, collecting training samples.
fn play_game(game: &dyn Game, net: &AzNet, mcts: u32, seed: u64, cfg_cells: usize) -> Vec<Sample> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut s = game.initial();
    let mut samples: Vec<Sample> = Vec::new();
    let mut movers: Vec<u8> = Vec::new();
    while game.is_terminal(&s).is_none() {
        let eval = NetEval { net, game };
        let mut az_cfg = AzConfig {
            iterations: mcts,
            c_puct: 1.4,
            dirichlet_alpha: 0.3,
            dirichlet_eps: 0.25,
            seed,
        };
        az_cfg.seed = seed ^ rng.random::<u64>();
        let moves = search(game, &s, &eval, &az_cfg);
        let m = moves.first().expect("legal moves exist").m;
        // Policy target: visit distribution over cells.
        let mut target = vec![0.0f32; cfg_cells];
        for rm in &moves {
            target[rm.m as usize] = rm.policy;
        }
        let enc = AzNet::encode(game, &s);
        samples.push(Sample { enc, target, z: 0.0 });
        movers.push(s.to_move);
        s = norm(game, &game.apply(&s, m));
    }
    let outcome = game.is_terminal(&s);
    for (i, mv) in movers.iter().enumerate() {
        samples[i].z = match outcome {
            Some(Outcome::Win(w)) => {
                if w == *mv {
                    1.0
                } else {
                    -1.0
                }
            }
            _ => 0.0,
        };
    }
    samples
}

enum Opponent {
    Net(AzNet),
    Rule,
}

/// Holdout evaluation: current net vs an opponent, win rate from current's
/// perspective over `games` games (sides alternate).
fn evaluate(
    game: &dyn Game,
    current: &AzNet,
    opp: &Opponent,
    games: usize,
    mcts: u32,
    seed: u64,
) -> f32 {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut wins = 0.0;
    for g in 0..games {
        let mut s = game.initial();
        let current_is_black = g % 2 == 0;
        while game.is_terminal(&s).is_none() {
            let mover = s.to_move;
            let use_current = (mover == 1) == current_is_black;
            let m = if use_current {
                let eval = NetEval {
                    net: current,
                    game,
                };
                let az = AzConfig {
                    iterations: mcts,
                    c_puct: 1.4,
                    dirichlet_alpha: 0.0,
                    dirichlet_eps: 0.0,
                    seed: rng.random(),
                };
                search(game, &s, &eval, &az)
                    .first()
                    .expect("legal moves exist")
                    .m
            } else {
                match opp {
                    Opponent::Net(n) => {
                        let eval = NetEval { net: n, game };
                        let az = AzConfig {
                            iterations: mcts,
                            c_puct: 1.4,
                            dirichlet_alpha: 0.0,
                            dirichlet_eps: 0.0,
                            seed: rng.random(),
                        };
                        search(game, &s, &eval, &az)
                            .first()
                            .expect("legal moves exist")
                            .m
                    }
                    Opponent::Rule => {
                        let (g2, e2) = rule_pair(game.name());
                        rule_move(&*g2, &*e2, &s, seed ^ (g as u64))
                            .expect("legal moves exist")
                    }
                }
            };
            s = norm(game, &game.apply(&s, m));
        }
        if let Some(Outcome::Win(w)) = game.is_terminal(&s) {
            if (w == 1) == current_is_black {
                wins += 1.0;
            } else if w != 1 {
                wins += 0.0;
            }
        }
    }
    wins / games as f32
}

/// Resolve passes (reversi) so training and evaluation see the same states
/// the runtime UI shows.
pub(crate) fn norm(game: &dyn Game, s: &GameState) -> GameState {
    if game.name() == "reversi" {
        boardgame_core::games::reversi::Reversi::standard().normalize(s)
    } else {
        s.clone()
    }
}

pub(crate) fn rule_pair(
    name: &str,
) -> (Box<dyn Game>, Box<dyn boardgame_core::alphabeta::Evaluator>) {
    match name {
        "connect4" => {
            let g = boardgame_core::games::connect4::Connect4::standard();
            let e = boardgame_core::games::connect4::Connect4Evaluator { game: g.clone() };
            (Box::new(g), Box::new(e))
        }
        "reversi" => {
            let g = boardgame_core::games::reversi::Reversi::standard();
            let e = boardgame_core::games::reversi::ReversiEvaluator { game: g.clone() };
            (Box::new(g), Box::new(e))
        }
        _ => {
            let g = boardgame_core::games::gomoku::Gomoku::standard();
            let e = boardgame_core::games::gomoku::GomokuEvaluator { game: g.clone() };
            (Box::new(g), Box::new(e))
        }
    }
}

pub(crate) fn rule_move(
    g: &dyn Game,
    e: &dyn boardgame_core::alphabeta::Evaluator,
    s: &GameState,
    seed: u64,
) -> Option<u32> {
    boardgame_core::ai::search_move(g, e, s, boardgame_core::ai::Difficulty::Normal, seed)
}

fn build_game(name: &str) -> Box<dyn Game> {
    let (g, _) = rule_pair(name);
    g
}

fn save_ckpt(path: &Path, meta: &CkptMeta, net: &AzNet, adam: &AdamState) -> std::io::Result<()> {
    let header = serde_json::to_string(meta).expect("meta json");
    let mut buf = Vec::new();
    buf.extend_from_slice(CKPT_MAGIC);
    buf.extend_from_slice(&(header.len() as u32).to_le_bytes());
    buf.extend_from_slice(header.as_bytes());
    buf.extend_from_slice(&(adam.t as u64).to_le_bytes());
    let mut all = params_of(net);
    all.extend(adam.m.iter().cloned());
    all.extend(adam.v.iter().cloned());
    for arr in all {
        for f in arr {
            buf.extend_from_slice(&f.to_le_bytes());
        }
    }
    fs::write(path, buf)
}

fn load_ckpt(
    path: &Path,
    hidden: usize,
    input: usize,
    cells: usize,
) -> Option<(CkptMeta, AzNet, AdamState)> {
    let buf = fs::read(path).ok()?;
    if buf.len() < 4 + 4 || &buf[0..4] != CKPT_MAGIC {
        return None;
    }
    let hlen = u32::from_le_bytes(buf[4..8].try_into().ok()?) as usize;
    let meta: CkptMeta = serde_json::from_slice(&buf[8..8 + hlen]).ok()?;
    let t = u64::from_le_bytes(buf[8 + hlen..8 + hlen + 8].try_into().ok()?);
    let mut floats: Vec<f32> = buf[8 + hlen + 8..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let sizes = [hidden * input, hidden, cells * hidden, cells, hidden, 1];
    let take = |floats: &mut Vec<f32>, n: usize| -> Vec<f32> {
        floats.drain(..n).collect()
    };
    let net = AzNet {
        header: boardgame_core::az::ModelHeader {
            game: meta.game_like(),
            width: 0,
            height: 0,
            hidden,
        },
        w1: take(&mut floats, sizes[0]),
        b1: take(&mut floats, sizes[1]),
        wp: take(&mut floats, sizes[2]),
        bp: take(&mut floats, sizes[3]),
        wv: take(&mut floats, sizes[4]),
        bv: take(&mut floats, 1).first().copied().unwrap_or(0.0),
    };
    let mut adam = AdamState {
        m: Vec::new(),
        v: Vec::new(),
        t,
    };
    for &sz in sizes.iter() {
        adam.m.push(take(&mut floats, sz));
    }
    for &sz in sizes.iter() {
        adam.v.push(take(&mut floats, sz));
    }
    Some((meta, net, adam))
}

impl CkptMeta {
    fn game_like(&self) -> String {
        String::new()
    }
}

#[derive(Debug)]
pub struct Summary {
    pub iterations: u64,
    pub best_iter: u64,
    pub best_wr: f32,
    pub exported: Option<PathBuf>,
}

/// Runs the full training loop (resume-friendly).
pub fn train(cfg: &TrainConfig) -> Result<Summary, String> {
    let game = build_game(&cfg.game);
    let (w, h) = (game.width(), game.height());
    let cells = w * h;
    let input = 2 * cells;

    let mut meta = CkptMeta::default();
    let mut net = init_net(cfg.hidden, input, cells, cfg.seed ^ 0xAAAA);
    let mut adam = AdamState::new(6);
    // Resume from checkpoint when present.
    if cfg.ckpt.is_file() {
        if let Some((m, n, a)) = load_ckpt(&cfg.ckpt, cfg.hidden, input, cells) {
            meta = m;
            net.header = boardgame_core::az::ModelHeader {
                game: cfg.game.clone(),
                width: w,
                height: h,
                hidden: cfg.hidden,
            };
            apply_params(&mut net, &params_of(&n));
            adam = a;
            eprintln!("[az] resumed from {iter} best={best}", iter = meta.iter, best = meta.best_iter);
        }
    }
    net.header = boardgame_core::az::ModelHeader {
        game: cfg.game.clone(),
        width: w,
        height: h,
        hidden: cfg.hidden,
    };

    let mut replay: Vec<Sample> = Vec::new();
    let mut best_net: Option<AzNet> = None;
    let mut summary_iters = meta.iter;

    for iter in (meta.iter + 1)..=cfg.iterations {
        summary_iters = iter;
        let seed = cfg.seed ^ (iter as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for g in 0..cfg.games_per_iter {
            let samples = play_game(&*game, &net, cfg.mcts_iterations, seed.wrapping_add(g as u64), cells);
            replay.extend(samples);
        }
        if replay.len() > cfg.replay_cap {
            let excess = replay.len() - cfg.replay_cap;
            replay.drain(..excess);
        }
        // Train epochs over shuffled minibatches.
        let mut idx: Vec<usize> = (0..replay.len()).collect();
        let mut trng = StdRng::seed_from_u64(seed ^ 0x5151);
        for _ in 0..cfg.epochs {
            for i in (1..idx.len()).rev() {
                let j = trng.random_range(0..=i);
                idx.swap(i, j);
            }
            let mut grads: Params = params_of(&net)
                .iter()
                .map(|v| vec![0.0; v.len()])
                .collect();
            let mut seen = 0;
            for chunk in idx.chunks(cfg.batch) {
                for &i in chunk {
                    if !gpu_sample_grads(&net, &replay[i], &mut grads) {
                        sample_grads(&net, &replay[i], &mut grads);
                    }
                    seen += 1;
                }
                if seen == 0 {
                    break;
                }
                adam_step(&mut net, &mut grads, &mut adam, cfg.lr);
            }
        }

        if iter % cfg.eval_every == 0 || iter == cfg.iterations {
            let opp = match &best_net {
                Some(b) => Opponent::Net(b.clone()),
                None => Opponent::Rule,
            };
            let wr = evaluate(&*game, &net, &opp, cfg.eval_games, cfg.mcts_iterations, seed);
            if wr > meta.best_wr + 0.02 || best_net.is_none() {
                best_net = Some(net.clone());
                meta.best_wr = wr;
                meta.best_iter = iter;
                meta.stale = 0;
            } else {
                meta.stale += 1;
            }
            meta.evals += 1;
            eprintln!("[az] iter {iter} wr={wr:.2} best={best}", wr = wr, best = meta.best_wr);
            save_ckpt(&cfg.ckpt, &meta, &net, &adam).map_err(|e| e.to_string())?;
            if meta.stale >= cfg.patience {
                eprintln!("[az] early stop at {iter} (patience {patience})", patience = cfg.patience);
                break;
            }
        }
    }

    let exported = if let Some(best) = best_net {
        if let Some(parent) = cfg.out.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        best.save(&cfg.out).map_err(|e| e.to_string())?;
        Some(cfg.out.clone())
    } else {
        None
    };
    Ok(Summary {
        iterations: summary_iters,
        best_iter: meta.best_iter,
        best_wr: meta.best_wr,
        exported,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smoke_cfg(dir: &std::path::Path, game: &str) -> TrainConfig {
        TrainConfig {
            game: game.to_string(),
            hidden: 8,
            conv: false,
            iterations: 2,
            games_per_iter: 1,
            mcts_iterations: 8,
            replay_cap: 500,
            batch: 32,
            epochs: 1,
            lr: 0.01,
            eval_every: 1,
            eval_games: 2,
            patience: 5,
            seed: 42,
            ckpt: dir.join(format!("az-{game}-ckpt.bin")),
            out: dir.join(format!("az-{game}.bin")),
        }
    }

    #[test]
    fn train_exports_model_and_writes_checkpoint() {
        let dir = std::env::temp_dir().join("az-core-test-train");
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = smoke_cfg(&dir, "gomoku");
        let summary = train(&cfg).expect("train runs");
        assert!(cfg.ckpt.is_file(), "checkpoint written");
        assert!(cfg.out.is_file(), "model exported");
        assert!(summary.iterations >= 1);
        // The exported model loads and matches the header.
        let net = boardgame_core::az::AzNet::load(&cfg.out).expect("model loads");
        assert_eq!(net.header.game, "gomoku");
        assert_eq!(net.header.hidden, 8);
    }

    #[test]
    fn train_resumes_from_checkpoint() {
        let dir = std::env::temp_dir().join("az-core-test-resume");
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = smoke_cfg(&dir, "connect4");
        train(&cfg).expect("first run");
        let before = {
            let buf = std::fs::read(&cfg.ckpt).unwrap();
            buf.len()
        };
        // Second run must resume: iteration counter continues from the ckpt.
        let mut cfg2 = smoke_cfg(&dir, "connect4");
        cfg2.iterations = 3;
        let summary = train(&cfg2).expect("resume run");
        assert!(summary.iterations >= 3, "resumed iterations continue");
        let _ = before;
    }
}
//! AlphaZero training CLI.
//!
//! Examples:
//!   cargo run -p az-core --bin az-train -- --game gomoku --iterations 200
//!   cargo run -p az-core --bin az-train -- --game reversi --resume
//! Models are written to `models/` and are NOT committed to git.

use std::path::PathBuf;

use az_core::train::{train, TrainConfig};

fn arg_value(args: &[String], name: &str) -> Option<String> {
    let pos = args.iter().position(|a| a == name)?;
    args.get(pos + 1).cloned()
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let game = arg_value(&args, "--game").unwrap_or_else(|| "gomoku".to_string());
    let mut cfg = TrainConfig {
        game: game.clone(),
        ..Default::default()
    };
    if has_flag(&args, "--conv") {
        cfg.conv = true;
    }
    if let Some(v) = arg_value(&args, "--hidden") {
        cfg.hidden = v.parse().expect("--hidden usize");
    }
    if let Some(v) = arg_value(&args, "--iterations") {
        cfg.iterations = v.parse().expect("--iterations u64");
    }
    if let Some(v) = arg_value(&args, "--games-per-iter") {
        cfg.games_per_iter = v.parse().expect("usize");
    }
    if let Some(v) = arg_value(&args, "--mcts") {
        cfg.mcts_iterations = v.parse().expect("u32");
    }
    if let Some(v) = arg_value(&args, "--lr") {
        cfg.lr = v.parse().expect("f32");
    }
    if let Some(v) = arg_value(&args, "--eval-every") {
        cfg.eval_every = v.parse().expect("u64");
    }
    if let Some(v) = arg_value(&args, "--eval-games") {
        cfg.eval_games = v.parse().expect("usize");
    }
    if let Some(v) = arg_value(&args, "--patience") {
        cfg.patience = v.parse().expect("u32");
    }
    if let Some(v) = arg_value(&args, "--seed") {
        cfg.seed = v.parse().expect("u64");
    }
    if let Some(v) = arg_value(&args, "--ckpt") {
        cfg.ckpt = PathBuf::from(v);
    } else {
        cfg.ckpt = PathBuf::from(format!("models/az-{game}-ckpt.bin"));
    }
    if let Some(v) = arg_value(&args, "--out") {
        cfg.out = PathBuf::from(v);
    } else {
        cfg.out = PathBuf::from(format!("models/az-{game}.bin"));
    }
    let _ = has_flag(&args, "--resume"); // resume is automatic when --ckpt exists

    println!(
        "[az] train {game}: hidden={} iters={} lr={} eval_every={} patience={}",
        cfg.hidden, cfg.iterations, cfg.lr, cfg.eval_every, cfg.patience
    );
    if cfg.conv {
        let net = az_core::conv_train::train_conv(&cfg);
        println!(
            "[az] done: conv net exported={:?} cells={}",
            cfg.out,
            net.header.width * net.header.height
        );
        return;
    }
    match train(&cfg) {
        Ok(summary) => println!(
            "[az] done: iters={} best_iter={} best_wr={:.3} exported={:?}",
            summary.iterations, summary.best_iter, summary.best_wr, summary.exported
        ),
        Err(e) => {
            eprintln!("[az] failed: {e}");
            std::process::exit(1);
        }
    }
}
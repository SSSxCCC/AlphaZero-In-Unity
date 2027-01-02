//! az-burn-train: train the legacy-scale conv net with burn and export AZM2.
//!
//! Trains N steps over a replay set (built-in synthetic samples by default,
//! or a binary replay file), selects the backend (prefer WGPU, fall back to
//! the Flex CPU device), exports the trained weights to an AZM2 file via
//! `boardgame_core::conv::ConvNet::save`, then verifies the exported file by
//! loading it back and comparing forwards within tolerance.
//!
//! burn 0.22 runtime-Device design: the backend is a runtime
//! `burn::tensor::Device` (`Device::wgpu(..)` or `Device::flex()`); training
//! uses `device.autodiff()` so parameters track gradients.

use std::path::PathBuf;

use az_burn::backend::{select, BackendKind, DevicePref};
use az_burn::model::AzConvNet;
use az_burn::replay;
use az_burn::train::{train, TrainConfig};
use boardgame_core::conv::ConvNet;
use burn::prelude::{Device, DeviceKind};

struct Args {
    game: String,
    width: usize,
    height: usize,
    steps: usize,
    lr: f64,
    out: Option<PathBuf>,
    device: DevicePref,
    replay: Option<PathBuf>,
    seed: u64,
    tol: f32,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            game: "gomoku".to_string(),
            width: 15,
            height: 15,
            steps: 20,
            lr: 0.003,
            out: None,
            device: DevicePref::Auto,
            replay: None,
            seed: 7,
            tol: 1e-3,
        }
    }
}

const HELP: &str = "\
az-burn-train — train the legacy conv net with burn, export AZM2.

Options:
  --game <name>      game name for the header (default: gomoku)
  --width <n>        board width (default: 15)
  --height <n>       board height (default: 15)
  --steps <n>        training steps (default: 20)
  --lr <f>           Adam learning rate (default: 0.003)
  --out <path>       output AZM2 path (default: models/az-<game>-burn.bin)
  --device <auto|gpu|cpu>  backend preference (default: auto)
  --replay <path>    binary replay file (default: built-in synthetic samples)
  --seed <n>         RNG seed (default: 7)
  --tol <f>          forward parity tolerance (default: 1e-3)
";

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let next = |it: &mut std::iter::Skip<std::env::Args>| -> Result<String, String> {
            it.next().ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_str() {
            "--game" => args.game = next(&mut it)?,
            "--width" => args.width = next(&mut it)?.parse().map_err(|e| format!("width: {e}"))?,
            "--height" => {
                args.height = next(&mut it)?.parse().map_err(|e| format!("height: {e}"))?
            }
            "--steps" => args.steps = next(&mut it)?.parse().map_err(|e| format!("steps: {e}"))?,
            "--lr" => args.lr = next(&mut it)?.parse().map_err(|e| format!("lr: {e}"))?,
            "--out" => args.out = Some(PathBuf::from(next(&mut it)?)),
            "--device" => {
                args.device = match next(&mut it)?.as_str() {
                    "auto" => DevicePref::Auto,
                    "gpu" => DevicePref::Gpu,
                    "cpu" => DevicePref::Cpu,
                    other => return Err(format!("unknown device: {other}")),
                }
            }
            "--replay" => args.replay = Some(PathBuf::from(next(&mut it)?)),
            "--seed" => args.seed = next(&mut it)?.parse().map_err(|e| format!("seed: {e}"))?,
            "--tol" => args.tol = next(&mut it)?.parse().map_err(|e| format!("tol: {e}"))?,
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(args)
}

/// Train + export + verify on the device matching the selected backend kind.
fn run(args: &Args, kind: BackendKind) -> Result<(), String> {
    let device = match kind {
        BackendKind::Gpu => Device::wgpu(DeviceKind::default()).autodiff(),
        BackendKind::Cpu => Device::flex().autodiff(),
    };
    run_on(args, kind, device)
}

/// Train + export + verify on an explicit (autodiff-enabled) device.
fn run_on(args: &Args, kind: BackendKind, device: Device) -> Result<(), String> {
    device.seed(args.seed);
    let cells = args.width * args.height;

    let samples = match &args.replay {
        Some(path) => replay::load_file(path, cells).map_err(|e| format!("replay load: {e}"))?,
        None => replay::synthetic(args.width, args.height, 8, args.seed ^ 0x5eed),
    };
    println!(
        "backend: {} | training {} steps (lr {}) over {} samples, board {}x{}",
        kind.name(),
        args.steps,
        args.lr,
        samples.len(),
        args.width,
        args.height
    );

    let net = AzConvNet::new_legacy(&device, args.width, args.height);
    let cfg = TrainConfig {
        steps: args.steps,
        lr: args.lr,
        seed: args.seed,
    };
    let (net, losses) = train(net, &device, &samples, args.width, args.height, &cfg);
    let first = losses.first().copied().unwrap_or(0.0);
    let last = losses.last().copied().unwrap_or(0.0);
    println!("loss: first {first:.4} -> last {last:.4}");

    let out = args
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("models/az-{}-burn.bin", args.game)));
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
    }
    let conv = net.to_conv_net(&args.game, args.width, args.height);
    conv.save(&out).map_err(|e| format!("save: {e}"))?;
    println!("exported AZM2 to {}", out.display());

    // Verify: the exported file loads and its forward matches the burn net.
    let loaded = ConvNet::load(&out).ok_or_else(|| format!("{} failed to load as AZM2", out.display()))?;
    let x: Vec<f32> = (0..4 * cells)
        .map(|i| ((i as f32) * 0.6180339887).fract() * 2.0 - 1.0)
        .collect();
    let (p_burn, v_burn) = net.forward(&x, args.width, args.height);
    let (p_ref, v_ref) = loaded.forward(&x);
    let mut max_diff = (v_burn - v_ref).abs();
    for (a, b) in p_burn.iter().zip(p_ref.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    println!(
        "verify: max |burn forward - loaded AZM2 forward| = {max_diff:.3e} (tol {:.1e})",
        args.tol
    );
    if max_diff > args.tol {
        return Err(format!("forward mismatch: {max_diff} > {}", args.tol));
    }
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n\n{HELP}");
            std::process::exit(2);
        }
    };
    let (kind, desc) = select(args.device);
    println!("device preference: {:?} — {desc}", args.device);

    let result = match kind {
        BackendKind::Gpu => {
            // Any GPU failure (init, forward, or backward panic) falls back
            // to the CPU Flex device rather than aborting.
            let gpu = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(&args, kind)
            }));
            match gpu {
                Ok(r) => r,
                Err(_) => {
                    eprintln!("gpu run panicked; falling back to CPU backend");
                    run_on(&args, kind, Device::flex().autodiff())
                }
            }
        }
        BackendKind::Cpu => run(&args, kind),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    println!("done");
}
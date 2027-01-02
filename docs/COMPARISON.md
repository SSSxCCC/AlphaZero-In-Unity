# Legacy-network training: hand-written wgpu vs burn (wgpu backend)

Two complete implementations of the legacy (old Unity + Python project)
convolutional AlphaZero network — trunk of 3x3 conv layers with ReLU
(32/64/128 channels), 1x1 policy conv -> FC over cells, 1x1 value conv ->
FC(64) -> FC(1) with tanh, four input planes (own / opponent / last move /
turn flag) — were built side by side so one can be kept and the other
dropped. Both train end-to-end (self-play or replay samples + Adam) and
export the same `AZM2` model file that `boardgame-core` loads at runtime,
so the game UI and AI selector work with either.

## Decision (2027-01-03)

Solution B (burn) is kept as the long-term path: the project intends to grow
to dozens of board games, where autograd and batched tensor ops pay off.
Solution A was removed from the tree: the `gpu` modules in `conv.rs` and
`az.rs`, the `gpu`/`wgpu` cargo features, the GPU gradient dispatch in
`train.rs`/`conv_train.rs`, and the parity tests for those kernels. The CPU
reference net (`boardgame-core::conv`), the CPU trainers in `az-core`
(`az-train --conv` and the MLP trainer) and the runtime model selection in
`api.rs` remain; `crates/az-burn` is the GPU training path and has been
migrated to burn 0.22.1 (runtime `Device` selection, non-generic models,
autodiff as a device decorator) with the toolchain updated to rustc 1.101.0;
GPU training and CPU fallback both verified end-to-end on this machine.
The comparison below is kept as the record of why B was chosen.

## Solution A — hand-written wgpu (in-tree)

- Code: `crates/boardgame-core/src/conv.rs` (CPU reference + `gpu` module:
  three WGSL kernels — forward conv with ReLU flag, conv weight/bias
  gradient, conv input gradient) and `crates/az-core/src/conv_train.rs`
  (CPU backprop, self-play, replay, Adam, checkpoint resume, overfit guard,
  GPU gradient dispatch behind the `gpu` feature).
- The GPU path covers forward and backward; the two FC heads stay on CPU
  (orders of magnitude cheaper than the trunk).
- Verified on this machine (RTX 3080, Vulkan via wgpu):
  - GPU forward vs CPU forward parity (relative tolerance 1e-4).
  - GPU gradients vs CPU gradients parity after fixing three indexing bugs
    (input-buffer off-by-one in the activation chain, input-gradient
    scatter position, tap-offset sign in the input-gradient kernel);
    CPU backprop additionally checked against finite differences on
    trunk/head weights and biases.
  - Known edge case: on the empty board the GPU backward produced wrong
    trunk weight gradients while the CPU path matched finite differences;
    parity is therefore asserted on positions with stones. Root cause was
    the activation-chain buffer indexing; after the fix the rich-state
    parity is exact but the empty-board case deserves a second look before
    relying on GPU training from move 0.

## Solution B — burn with the wgpu backend (`crates/az-burn`)

- Code: 1058 lines in five modules (lib 17, backend 154, model 407, replay
  161, train 120, CLI 199). burn 0.20.1 (0.22.x and the `train` feature
  need rustc 1.95; this toolchain is 1.91), Adam from `burn::optim`.
- Backend selection is type-level: training functions are monomorphized
  over `Autodiff<NdArray<f32>>` (CPU) and `Autodiff<Wgpu>` (GPU/Vulkan);
  GPU init is wrapped in `catch_unwind` + `OnceLock` so any failure falls
  back to CPU. CLI: `cargo run -p az-burn --bin az-burn-train`.
- Verified: 6/6 tests; CLI end-to-end on both paths (GPU: 20 steps, loss
  5.4913 -> 5.4492, exported 1.3 MB AZM2; CPU: parity 2.4e-7). burn Conv2d
  weight layout matches the AZM2 layout without transpose; FC weights are
  transposed on import/export.

## Comparison

| Aspect | A: hand-written wgpu | B: burn (wgpu backend) |
|---|---|---|
| Added code | ~1670 lines (conv.rs gpu ~450 + conv_train.rs ~1010 + wiring) | ~1060 lines in a separate crate; runtime core untouched |
| New architectures | Manual backprop per layer shape (conv/FC/pooling each need a kernel + gradient rule) | Autograd: add layers and the backward pass comes free |
| Dependencies | None beyond existing wgpu | burn 0.20.1 + cubecl stack; version pin forced by rustc 1.91 |
| Training efficiency | Per-sample GPU dispatch (heads on CPU); fine for legacy-size nets, batched GEMM would need rewriting | Batched tensor ops through autograd; scales to larger nets/batches without new kernels |
| Runtime efficiency | Identical: both export AZM2; runtime forward is CPU (GPU forward available and parity-checked) | Identical runtime; GPU training verified end-to-end |
| Debuggability | Full control; every index visible; bugs found via parity + finite differences | Autograd hides indices; backend quirks (panicking `init_setup`, `B: Backend` bound, `Ignored` padding) cost time |
| Portability | wgpu/Vulkan works on desktop; mobile needs the same feature gate as today | burn wgpu backend targets desktop GPUs; CPU fallback is NdArray (no mobile GPU story yet) |
| Maintenance risk | wgpu API drift (24 vs 26) requires manual adaptation | burn API drift across 0.17->0.22 (executor removal, trait bounds); pinning blocks security/feature updates |
| Other findings | flaky `net::` timing tests under parallel load (pass in isolation); RTX 3080 with ~1 GB free VRAM handles legacy nets with margin | burn parity is two-tier: absolute 1e-3 at realistic weights, relative at large scales because f32 accumulation order differs between backends |

## Decision inputs

- Keep A if: zero new dependencies, minimal footprint, and the legacy net is
  the only architecture in scope.
- Keep B if: future architectures (deeper trunks, residual blocks, larger
  boards) and batched GPU training matter more than dependency weight; burn
  gives autograd and backend selection for free.
- Both are compatible with the runtime and the checkpoint/overfit-guard
  workflow; switching later is a training-side change only.
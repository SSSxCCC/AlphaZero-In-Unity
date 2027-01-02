//! Backend selection for az-burn.
//!
//! burn 0.20 backends are type-level (no runtime executor objects): the
//! "executor" choice is made by monomorphizing generic code over
//! `Autodiff<NdArray<f32>>` (CPU) or `Autodiff<Wgpu>` (GPU, fusion backend
//! over cubecl's WgpuRuntime). This module picks between them:
//!
//! 1. Probe for GPU adapters with a synchronous `wgpu::Instance::enumerate_adapters`
//!    call (no panics, unlike burn's own device selection which panics via
//!    `expect`/`panic!` when no adapter is found).
//! 2. Initialize the burn WGPU runtime with `init_setup::<AutoGraphicsApi>`
//!    (Vulkan on Windows), wrapped in `catch_unwind` because burn panics on
//!    failure rather than returning `Result`.
//! 3. Run a small GPU smoke test (conv forward) so kernel compilation happens
//!    here, not mid-training; any panic falls back to CPU.
//!
//! The selected backend is exposed via [`select`]'s description string and
//! [`BackendKind::name`].

use burn::backend::wgpu::{graphics::AutoGraphicsApi, init_setup, RuntimeOptions, WgpuDevice};
use burn::backend::{Autodiff, NdArray, Wgpu};
use burn::nn::conv::Conv2dConfig;
use burn::nn::PaddingConfig2d;
use burn::prelude::Tensor;
use std::panic;
use std::sync::OnceLock;

/// CPU backend: NdArray with autodiff.
pub type CpuBackend = Autodiff<NdArray<f32>>;

/// GPU backend: WGPU (fusion over cubecl WgpuRuntime) with autodiff.
pub type GpuBackend = Autodiff<Wgpu>;

/// Which backend kind was selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    /// WGPU backend (Vulkan via cubecl on Windows).
    Gpu,
    /// CPU NdArray backend.
    Cpu,
}

impl BackendKind {
    pub fn name(&self) -> &'static str {
        match self {
            BackendKind::Gpu => "wgpu",
            BackendKind::Cpu => "cpu",
        }
    }
}

/// Device preference for [`select`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DevicePref {
    /// Prefer GPU, fall back to CPU when GPU init fails.
    #[default]
    Auto,
    /// Prefer GPU (same fallback behavior as [`DevicePref::Auto`]).
    Gpu,
    /// Force the CPU backend.
    Cpu,
}

/// Number of wgpu adapters visible on this machine (0 = none). Synchronous,
/// non-panicking probe using the wgpu crate directly.
pub fn gpu_adapter_count() -> usize {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    instance.enumerate_adapters(wgpu::Backends::all()).len()
}

/// Initialize the burn WGPU runtime and run a GPU smoke test.
///
/// Runs at most once per process (`OnceLock`): burn's `init_setup` registers
/// a compute server for the device, and a second registration for the same
/// device panics ("A server is still registered for device ...").
///
/// Returns `Ok(description)` when the GPU backend is usable, `Err(reason)`
/// otherwise (no adapters, init panic, or compute panic).
pub fn init_gpu() -> Result<String, String> {
    static GPU_INIT: OnceLock<Result<String, String>> = OnceLock::new();
    GPU_INIT
        .get_or_init(|| {
            if gpu_adapter_count() == 0 {
                return Err("no wgpu adapters found".to_string());
            }
            let device = WgpuDevice::default();
            // burn's wgpu init panics (expect!/panic!) on failure instead of
            // returning Result, so guard it.
            let init = panic::catch_unwind(panic::AssertUnwindSafe(|| {
                init_setup::<AutoGraphicsApi>(&device, RuntimeOptions::default());
            }));
            if init.is_err() {
                return Err("wgpu runtime init panicked".to_string());
            }
            // Smoke test: force kernel compilation on a small conv so that any
            // GPU compute failure is caught here rather than mid-training.
            let smoke = panic::catch_unwind(panic::AssertUnwindSafe(|| {
                let conv = Conv2dConfig::new([4, 8], [3, 3])
                    .with_padding(PaddingConfig2d::Same)
                    .init::<GpuBackend>(&device);
                let x = Tensor::<GpuBackend, 4>::zeros([1, 4, 5, 5], &device);
                let y = conv.forward(x);
                let n =
                    y.into_data().to_vec::<f32>().map(|v| v.len()).map_err(|e| format!("{e:?}"))?;
                Ok::<usize, String>(n)
            }));
            match smoke {
                Ok(Ok(n)) => Ok(format!("wgpu/Vulkan, smoke conv produced {n} outputs")),
                Ok(Err(e)) => Err(format!("wgpu smoke test failed: {e}")),
                Err(_) => Err("wgpu smoke test panicked".to_string()),
            }
        })
        .clone()
}

/// Select a backend according to the device preference.
///
/// Returns the backend kind and a human-readable description of what was
/// chosen and why (exposed to the user).
pub fn select(pref: DevicePref) -> (BackendKind, String) {
    match pref {
        DevicePref::Cpu => (BackendKind::Cpu, "forced CPU".to_string()),
        DevicePref::Auto | DevicePref::Gpu => match init_gpu() {
            Ok(desc) => (BackendKind::Gpu, desc),
            Err(e) => (
                BackendKind::Cpu,
                format!("GPU unavailable ({e}); fell back to CPU NdArray"),
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_cpu_forces_cpu() {
        let (kind, desc) = select(DevicePref::Cpu);
        assert_eq!(kind, BackendKind::Cpu);
        assert!(desc.contains("CPU"));
    }

    #[test]
    fn select_auto_never_panics() {
        // On machines without a GPU this must fall back to CPU without
        // panicking; with a GPU it should select GPU.
        let (kind, desc) = select(DevicePref::Auto);
        println!("auto selection: {kind:?} — {desc}");
        if gpu_adapter_count() == 0 {
            assert_eq!(kind, BackendKind::Cpu);
        }
    }
}
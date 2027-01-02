//! Backend selection for az-burn.
//!
//! burn 0.22 backends are runtime devices (no type-level backend generics):
//! models are plain structs deriving `Module`, and the backend is chosen at
//! runtime with `burn::tensor::Device`. This module picks the device:
//!
//! 1. Probe for GPU adapters with a synchronous `wgpu::Instance::enumerate_adapters`
//!    call (no panics, unlike burn's own device selection which panics via
//!    `expect`/`panic!` when no adapter is found).
//! 2. Create the burn WGPU device with `Device::wgpu(DeviceKind::default())`
//!    (Vulkan on Windows), wrapped in `catch_unwind` because burn may panic
//!    on failure rather than returning `Result`.
//! 3. Run a small GPU smoke test (conv forward) so kernel compilation happens
//!    here, not mid-training; any panic falls back to CPU.
//!
//! The CPU path uses the Flex backend (`Device::flex()`, pure-Rust CPU;
//! NdArray is deprecated in burn 0.22). Autodiff is a device decorator:
//! `device.autodiff()` enables gradients for tensors created on that device.
//!
//! The selected backend is exposed via [`select`]'s description string and
//! [`BackendKind::name`].

use burn::nn::conv::Conv2dConfig;
use burn::nn::PaddingConfig2d;
use burn::prelude::{Device, DeviceKind, Tensor};
use std::future::Future;
use std::panic;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::task::{Context, Poll, Wake, Waker};

/// Which backend kind was selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    /// WGPU device (Vulkan via cubecl on Windows).
    Gpu,
    /// CPU Flex device (pure-Rust CPU).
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
    /// Force the CPU device.
    Cpu,
}

/// Number of wgpu adapters visible on this machine (0 = none). Synchronous,
/// non-panicking probe using the wgpu crate directly.
///
/// wgpu 30's `enumerate_adapters` is async; [`block_on`] keeps the probe
/// synchronous (this crate has no async runtime).
pub fn gpu_adapter_count() -> usize {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    block_on(instance.enumerate_adapters(wgpu::Backends::all())).len()
}

/// Minimal single-future executor: poll `future` on the current thread,
/// parking until the waker is notified. Enough for wgpu adapter enumeration,
/// which completes without external I/O.
fn block_on<F: Future>(mut future: F) -> F::Output {
    let notified = Arc::new((Mutex::new(false), Condvar::new()));
    struct WakeNotifier(Arc<(Mutex<bool>, Condvar)>);
    impl Wake for WakeNotifier {
        fn wake(self: Arc<Self>) {
            let (lock, cvar) = &*self.0;
            *lock.lock().unwrap() = true;
            cvar.notify_one();
        }
    }
    let waker = Waker::from(Arc::new(WakeNotifier(Arc::clone(&notified))));
    let mut cx = Context::from_waker(&waker);
    let mut future = unsafe { Pin::new_unchecked(&mut future) };
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => {
                let (lock, cvar) = &*notified;
                let mut state = lock.lock().unwrap();
                while !*state {
                    state = cvar.wait(state).unwrap();
                }
                *state = false;
            }
        }
    }
}

/// Create the burn WGPU device and run a GPU smoke test.
///
/// Runs at most once per process (`OnceLock`), so the probe and smoke test
/// happen once and later calls report the same result.
///
/// Returns `Ok(description)` when the GPU backend is usable, `Err(reason)`
/// otherwise (no adapters, device creation panic, or compute panic).
pub fn init_gpu() -> Result<String, String> {
    static GPU_INIT: OnceLock<Result<String, String>> = OnceLock::new();
    GPU_INIT
        .get_or_init(|| {
            if gpu_adapter_count() == 0 {
                return Err("no wgpu adapters found".to_string());
            }
            // Smoke test: create a wgpu device and force kernel compilation
            // on a small conv so that any GPU init or compute failure is
            // caught here rather than mid-training. burn's device creation
            // and compute may panic (expect!/panic!) instead of returning
            // Result, so guard with catch_unwind.
            let smoke = panic::catch_unwind(panic::AssertUnwindSafe(|| {
                let device = Device::wgpu(DeviceKind::default());
                let conv = Conv2dConfig::new([4, 8], [3, 3])
                    .with_padding(PaddingConfig2d::Same)
                    .init(&device);
                let x = Tensor::<4>::zeros([1, 4, 5, 5], &device);
                let y = conv.forward(x);
                let n =
                    y.into_data().try_to_vec::<f32>().map(|v| v.len()).map_err(|e| format!("{e:?}"))?;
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
                format!("GPU unavailable ({e}); fell back to CPU Flex"),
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
//! Quarantined zero-dependency CPU SIMD leaf crate & GPU crossover router for `squiz`.
//!
//! Keeps all `unsafe` SIMD intrinsics isolated behind safe slice APIs so `squiz` itself
//! enforces `#![forbid(unsafe_code)]` while dispatching at runtime via `OnceLock<CpuCaps>`
//! with zero `SIGILL` risk across baseline `x86_64` and `aarch64` CPUs.

pub mod caps;
pub mod router;
pub mod sandbox;
pub mod vision;

pub use caps::{cpu_caps, CpuCaps, CpuTier};
pub use router::{
    probe_gpu_availability, ExecutionBackend, GpuAvailability, LifecycleMode, RouteDecision,
    WorkloadProfile, WorkloadRouter,
};
pub use sandbox::{apply_sandbox, SandboxError, SandboxMode, SandboxPolicy, SandboxStatus};
pub use vision::{
    argmax_f32, argmax_f32_scalar, rgb_u8_to_bgr_nchw_f32, rgb_u8_to_bgr_nchw_f32_scalar,
    threshold_f32_gt_bitmask, threshold_f32_gt_bitmask_scalar,
};

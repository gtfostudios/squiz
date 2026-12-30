//! Lightweight GPU availability probe and Headless GPU Cold-Start Crossover Router.
//!
//! Avoids paying the 20–100 ms + 50–120 MiB Vulkan/CUDA cold-start penalty on short CLI runs,
//! headless servers, or small workloads by probing lightweight OS device nodes first and
//! escalating to GPU only when a resident context is warranted and the workload crosses
//! break-even arithmetic/pixel thresholds.

use crate::caps::{cpu_caps, CpuCaps, CpuTier};
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(any(target_os = "linux", target_os = "windows"))]
use std::path::Path;
use std::sync::OnceLock;

/// Lightweight, zero-driver-init probe of host GPU device presence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuAvailability {
    /// At least one Linux DRM render node (`/dev/dri/renderD*`) exists.
    pub drm_render_node: bool,
    /// NVIDIA kernel device (`/dev/nvidiactl` or `/dev/nvidia0`) or WSL2 `/dev/dxg` exists.
    pub nvidia_or_dxg: bool,
    /// At least one Vulkan ICD manifest exists under `/usr/share/vulkan/icd.d` or `/etc/vulkan/icd.d`.
    pub vulkan_icd_present: bool,
    /// Windows Direct3D 12 / DXGI runtime DLLs are present (DirectML candidate).
    pub directml_available: bool,
}

impl GpuAvailability {
    /// Returns `true` when the host appears capable of initializing a headless GPU backend.
    #[must_use]
    pub const fn any_usable(&self) -> bool {
        self.drm_render_node || self.nvidia_or_dxg || self.directml_available
    }
}

static GPU_AVAIL: OnceLock<GpuAvailability> = OnceLock::new();

/// Probe host GPU availability without loading Vulkan/CUDA shared libraries (sub-millisecond).
#[inline]
pub fn probe_gpu_availability() -> &'static GpuAvailability {
    GPU_AVAIL.get_or_init(detect_gpu_availability)
}

fn detect_gpu_availability() -> GpuAvailability {
    #[cfg(target_os = "linux")]
    {
        let drm_render_node = fs::read_dir("/dev/dri")
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("renderD"))
            });
        let nvidia_or_dxg = Path::new("/dev/nvidiactl").exists()
            || Path::new("/dev/nvidia0").exists()
            || Path::new("/dev/dxg").exists();
        let vulkan_icd_present =
            has_json_files("/usr/share/vulkan/icd.d") || has_json_files("/etc/vulkan/icd.d");
        GpuAvailability {
            drm_render_node,
            nvidia_or_dxg,
            vulkan_icd_present,
            directml_available: false,
        }
    }
    #[cfg(target_os = "windows")]
    {
        let sys_root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
        let sys32 = Path::new(&sys_root).join("System32");
        let directml_available =
            sys32.join("d3d12.dll").exists() && sys32.join("dxgi.dll").exists();
        GpuAvailability {
            drm_render_node: false,
            nvidia_or_dxg: false,
            vulkan_icd_present: false,
            directml_available,
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        GpuAvailability {
            drm_render_node: false,
            nvidia_or_dxg: false,
            vulkan_icd_present: false,
            directml_available: false,
        }
    }
}

#[cfg(target_os = "linux")]
fn has_json_files(dir: &str) -> bool {
    fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.path().extension().is_some_and(|ext| ext == "json"))
}

/// Process lifetime mode used to weigh GPU cold-start amortization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecycleMode {
    /// Short-lived CLI invocation (cannot amortize 20–100 ms GPU init on small jobs).
    OneShotCli,
    /// Persistent server/daemon or interactive session that keeps a warm GPU context.
    PersistentDaemon,
}

/// Workload size hints passed to [`WorkloadRouter::select`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkloadProfile {
    /// Total pixels to shade/composite/diff across the job (e.g. `1280 * 800 * frames`).
    pub total_pixels: u64,
    /// Number of sequential frames or tiles in the batch.
    pub frame_count: u32,
    /// Estimated arithmetic ops (e.g. `num_vectors * dims` for batch ANN scoring).
    pub estimated_ops: u64,
    /// Estimated host↔device transfer bytes if offloaded to discrete GPU.
    pub transfer_bytes: u64,
    /// Whether this process can amortize GPU device init across many calls.
    pub lifecycle: LifecycleMode,
    /// Whether the calling binary actually compiled in a GPU backend (`cfg!(feature = "gpu")`).
    pub gpu_backend_compiled: bool,
}

impl Default for WorkloadProfile {
    fn default() -> Self {
        Self {
            total_pixels: 0,
            frame_count: 1,
            estimated_ops: 0,
            transfer_bytes: 0,
            lifecycle: LifecycleMode::OneShotCli,
            gpu_backend_compiled: false,
        }
    }
}

/// Selected execution backend returned by [`WorkloadRouter::select`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionBackend {
    /// Execute on host CPU using runtime-dispatched SIMD at the given [`CpuTier`].
    CpuSimd(CpuTier),
    /// Escalate to a resident GPU compute backend (caller MUST still keep a CPU fallback on init error).
    GpuCompute,
}

/// Explainable routing decision for logs, benchmarks, and `--doctor` diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteDecision {
    pub backend: ExecutionBackend,
    pub reason: &'static str,
}

/// Crossover policy enforcing the Headless GPU Cold-Start Crossover Law.
///
/// Defaults calibrated for mixed ARM64 / x86_64 + discrete/integrated GPU fleets:
/// - Minimum pixels: `16_000_000` (~15× `1280×800` frames)
/// - Minimum batch frames for one-shot CLI: `12`
/// - Minimum arithmetic ops: `25_000_000`
/// - Maximum host↔device transfer-to-compute ratio: reject pure memory-copy workloads where
///   `estimated_ops < transfer_bytes * 4` (PCIe bandwidth bound — faster on CPU L2/L3 cache).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkloadRouter {
    pub cpu: CpuCaps,
    pub gpu: GpuAvailability,
    pub min_pixels_for_gpu: u64,
    pub min_cli_frames_for_gpu: u32,
    pub min_ops_for_gpu: u64,
    pub force_cpu: bool,
}

impl WorkloadRouter {
    /// Construct a router from the live host CPU & GPU probes, honoring `GTFO_HW_FORCE_CPU=1`.
    #[must_use]
    pub fn host() -> Self {
        let force_cpu = std::env::var("GTFO_HW_FORCE_CPU")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
        Self::new(*cpu_caps(), *probe_gpu_availability(), force_cpu)
    }

    /// Construct a router with explicit capabilities (deterministic for tests & simulations).
    #[must_use]
    pub const fn new(cpu: CpuCaps, gpu: GpuAvailability, force_cpu: bool) -> Self {
        Self {
            cpu,
            gpu,
            min_pixels_for_gpu: 16_000_000,
            min_cli_frames_for_gpu: 12,
            min_ops_for_gpu: 25_000_000,
            force_cpu,
        }
    }

    /// Select the fastest safe backend for `workload`.
    #[must_use]
    pub const fn select(&self, workload: WorkloadProfile) -> RouteDecision {
        if self.force_cpu {
            return RouteDecision {
                backend: ExecutionBackend::CpuSimd(self.cpu.tier),
                reason: "forced to CPU SIMD via GTFO_HW_FORCE_CPU",
            };
        }
        if !workload.gpu_backend_compiled {
            return RouteDecision {
                backend: ExecutionBackend::CpuSimd(self.cpu.tier),
                reason: "GPU backend feature not compiled in; using CPU SIMD",
            };
        }
        if !self.gpu.any_usable() {
            return RouteDecision {
                backend: ExecutionBackend::CpuSimd(self.cpu.tier),
                reason: "no usable GPU render node detected; using CPU SIMD",
            };
        }

        let crosses_pixels = workload.total_pixels >= self.min_pixels_for_gpu;
        let crosses_ops = workload.estimated_ops >= self.min_ops_for_gpu;

        if !crosses_pixels && !crosses_ops {
            return RouteDecision {
                backend: ExecutionBackend::CpuSimd(self.cpu.tier),
                reason: "below GPU cold-start crossover threshold; CPU SIMD is faster",
            };
        }

        if matches!(workload.lifecycle, LifecycleMode::OneShotCli)
            && workload.frame_count < self.min_cli_frames_for_gpu
            && !crosses_ops
        {
            return RouteDecision {
                backend: ExecutionBackend::CpuSimd(self.cpu.tier),
                reason: "short one-shot CLI run cannot amortize 20-100ms GPU init",
            };
        }

        if workload.transfer_bytes > 0
            && workload.estimated_ops > 0
            && workload.estimated_ops < workload.transfer_bytes.saturating_mul(4)
        {
            return RouteDecision {
                backend: ExecutionBackend::CpuSimd(self.cpu.tier),
                reason: "low arithmetic intensity (PCIe transfer bound); CPU SIMD wins",
            };
        }

        RouteDecision {
            backend: ExecutionBackend::GpuCompute,
            reason: "workload crosses GPU compute & amortization threshold",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_respects_gpu_cold_start_crossover_law() {
        let gpu = GpuAvailability {
            drm_render_node: true,
            nvidia_or_dxg: true,
            vulkan_icd_present: true,
            directml_available: false,
        };
        let router = WorkloadRouter::new(*cpu_caps(), gpu, false);

        // Single 1280x800 screenshot (~1M pixels): MUST stay on CPU SIMD.
        let single_shot = router.select(WorkloadProfile {
            total_pixels: 1280 * 800,
            frame_count: 1,
            lifecycle: LifecycleMode::OneShotCli,
            gpu_backend_compiled: true,
            ..WorkloadProfile::default()
        });
        assert!(matches!(single_shot.backend, ExecutionBackend::CpuSimd(_)));

        // Persistent daemon rendering 30x 1280x800 frames (~30.7M pixels): escalates to GPU.
        let batch_video = router.select(WorkloadProfile {
            total_pixels: 1280 * 800 * 30,
            frame_count: 30,
            lifecycle: LifecycleMode::PersistentDaemon,
            gpu_backend_compiled: true,
            ..WorkloadProfile::default()
        });
        assert_eq!(batch_video.backend, ExecutionBackend::GpuCompute);

        // Windows DirectML host with persistent daemon workload escalates to GPU compute.
        let win_dml = WorkloadRouter::new(
            *cpu_caps(),
            GpuAvailability {
                drm_render_node: false,
                nvidia_or_dxg: false,
                vulkan_icd_present: false,
                directml_available: true,
            },
            false,
        );
        assert_eq!(
            win_dml
                .select(WorkloadProfile {
                    total_pixels: 1280 * 800 * 30,
                    frame_count: 30,
                    lifecycle: LifecycleMode::PersistentDaemon,
                    gpu_backend_compiled: true,
                    ..WorkloadProfile::default()
                })
                .backend,
            ExecutionBackend::GpuCompute
        );

        // Headless server with no GPU: always degrades cleanly to CPU SIMD.
        let headless = WorkloadRouter::new(
            *cpu_caps(),
            GpuAvailability {
                drm_render_node: false,
                nvidia_or_dxg: false,
                vulkan_icd_present: false,
                directml_available: false,
            },
            false,
        );
        assert!(matches!(
            headless
                .select(WorkloadProfile {
                    total_pixels: 100_000_000,
                    frame_count: 100,
                    lifecycle: LifecycleMode::PersistentDaemon,
                    gpu_backend_compiled: true,
                    ..WorkloadProfile::default()
                })
                .backend,
            ExecutionBackend::CpuSimd(_)
        ));
    }
}

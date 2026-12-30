//! Cached runtime CPU ISA capability detection (`OnceLock<CpuCaps>`).
//!
//! Probes CPUID / HWCAP exactly once per process so hot kernels pay zero dispatch overhead
//! and distributed binaries never execute unsupported instructions (`SIGILL`-free).

use std::fmt;
use std::sync::OnceLock;

/// Highest verified SIMD instruction tier available on the host CPU at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CpuTier {
    ScalarSwar,
    Sse2,
    Ssse3,
    Sse42,
    Avx2,
    AvxVnni,
    Avx512,
    Neon,
    NeonDotProd,
}

impl CpuTier {
    /// Native SIMD register width in bytes for this tier.
    #[must_use]
    pub const fn lane_bytes(self) -> usize {
        match self {
            Self::ScalarSwar => 8,
            Self::Sse2 | Self::Ssse3 | Self::Sse42 | Self::Neon | Self::NeonDotProd => 16,
            Self::Avx2 | Self::AvxVnni => 32,
            Self::Avx512 => 64,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScalarSwar => "swar64",
            Self::Sse2 => "x86_64-sse2",
            Self::Ssse3 => "x86_64-ssse3",
            Self::Sse42 => "x86_64-sse4.2",
            Self::Avx2 => "x86_64-avx2",
            Self::AvxVnni => "x86_64-avx-vnni",
            Self::Avx512 => "x86_64-avx512",
            Self::Neon => "aarch64-neon",
            Self::NeonDotProd => "aarch64-neon-dotprod",
        }
    }
}

impl fmt::Display for CpuTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Immutable runtime CPU capability snapshot cached once per process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuCaps {
    pub arch: &'static str,
    pub tier: CpuTier,
    pub logical_cores: usize,
    pub sse2: bool,
    pub ssse3: bool,
    pub sse42: bool,
    pub popcnt: bool,
    pub pclmulqdq: bool,
    pub aes_ni: bool,
    pub sha_ni: bool,
    pub avx2: bool,
    pub fma: bool,
    pub avx_vnni: bool,
    pub avx512f: bool,
    pub neon: bool,
    pub neon_dotprod: bool,
    pub arm_crc32: bool,
    pub arm_pmull: bool,
    pub arm_aes: bool,
    pub arm_sha2: bool,
}

impl CpuCaps {
    /// Native SIMD register width in bytes.
    #[must_use]
    pub const fn simd_width_bytes(&self) -> usize {
        self.tier.lane_bytes()
    }
}

impl fmt::Display for CpuCaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}, {}B SIMD, {} logical cores)",
            self.arch,
            self.tier,
            self.simd_width_bytes(),
            self.logical_cores
        )
    }
}

static CPU_CAPS: OnceLock<CpuCaps> = OnceLock::new();

/// Return the process-wide cached CPU capability snapshot.
#[inline]
pub fn cpu_caps() -> &'static CpuCaps {
    CPU_CAPS.get_or_init(detect_cpu_caps)
}

fn detect_cpu_caps() -> CpuCaps {
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    #[cfg(target_arch = "x86_64")]
    {
        let sse2 = true; // Baseline guarantee on x86_64
        let ssse3 = std::arch::is_x86_feature_detected!("ssse3");
        let sse42 = std::arch::is_x86_feature_detected!("sse4.2");
        let popcnt = std::arch::is_x86_feature_detected!("popcnt");
        let pclmulqdq = std::arch::is_x86_feature_detected!("pclmulqdq");
        let aes_ni = std::arch::is_x86_feature_detected!("aes");
        let sha_ni = std::arch::is_x86_feature_detected!("sha");
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        let fma = std::arch::is_x86_feature_detected!("fma");
        let avx_vnni = std::arch::is_x86_feature_detected!("avxvnni");
        let avx512f = std::arch::is_x86_feature_detected!("avx512f");

        let tier = if avx512f {
            CpuTier::Avx512
        } else if avx_vnni {
            CpuTier::AvxVnni
        } else if avx2 {
            CpuTier::Avx2
        } else if sse42 {
            CpuTier::Sse42
        } else if ssse3 {
            CpuTier::Ssse3
        } else {
            CpuTier::Sse2
        };

        CpuCaps {
            arch: "x86_64",
            tier,
            logical_cores,
            sse2,
            ssse3,
            sse42,
            popcnt,
            pclmulqdq,
            aes_ni,
            sha_ni,
            avx2,
            fma,
            avx_vnni,
            avx512f,
            neon: false,
            neon_dotprod: false,
            arm_crc32: false,
            arm_pmull: false,
            arm_aes: false,
            arm_sha2: false,
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let neon = true; // Baseline guarantee on aarch64
        let neon_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        let arm_crc32 = std::arch::is_aarch64_feature_detected!("crc");
        let arm_pmull = std::arch::is_aarch64_feature_detected!("pmull");
        let arm_aes = std::arch::is_aarch64_feature_detected!("aes");
        let arm_sha2 = std::arch::is_aarch64_feature_detected!("sha2");
        let tier = if neon_dotprod {
            CpuTier::NeonDotProd
        } else {
            CpuTier::Neon
        };
        CpuCaps {
            arch: "aarch64",
            tier,
            logical_cores,
            sse2: false,
            ssse3: false,
            sse42: false,
            popcnt: false,
            pclmulqdq: false,
            aes_ni: false,
            sha_ni: false,
            avx2: false,
            fma: false,
            avx_vnni: false,
            avx512f: false,
            neon,
            neon_dotprod,
            arm_crc32,
            arm_pmull,
            arm_aes,
            arm_sha2,
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        CpuCaps {
            arch: std::env::consts::ARCH,
            tier: CpuTier::ScalarSwar,
            logical_cores,
            sse2: false,
            ssse3: false,
            sse42: false,
            popcnt: false,
            pclmulqdq: false,
            aes_ni: false,
            sha_ni: false,
            avx2: false,
            fma: false,
            avx_vnni: false,
            avx512f: false,
            neon: false,
            neon_dotprod: false,
            arm_crc32: false,
            arm_pmull: false,
            arm_aes: false,
            arm_sha2: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_caps_detects_non_zero_cores_and_stable_cache() {
        let a = cpu_caps();
        let b = cpu_caps();
        assert!(std::ptr::eq(a, b));
        assert!(a.logical_cores >= 1);
        assert!(a.simd_width_bytes() >= 8);
        assert!(!a.to_string().is_empty());
    }
}

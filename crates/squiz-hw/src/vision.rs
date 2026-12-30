//! Runtime-dispatched CPU SIMD kernels for computer-vision & ML inference pipelines
//! (`AVX2+FMA`, `SSSE3`/`SSE2`, `aarch64` `NEON`, and portable scalar fallback).
//!
//! Designed for zero-`SIGILL` portability across heterogeneous fleets (Celeron J4105 SSE4.2,
//! Skylake/Raptor Lake AVX2+FMA, ARMv8 Cortex-A76 NEON) while keeping upper crates
//! `#![forbid(unsafe_code)]`.

use crate::caps::cpu_caps;

/// Converts interleaved 8-bit `RGB` pixels (`rgb.len() >= n * 3`) into planar `BGR` `f32`
/// channels with affine normalization:
/// - `out_b[i] = rgb[3*i + 2] as f32 * scale_bgr[0] + bias_bgr[0]`
/// - `out_g[i] = rgb[3*i + 1] as f32 * scale_bgr[1] + bias_bgr[1]`
/// - `out_r[i] = rgb[3*i + 0] as f32 * scale_bgr[2] + bias_bgr[2]`
///
/// Works for both ImageNet normalization (PP-OCR DBNet) and `[-1, 1]` normalization
/// (PP-OCR recognition/angle-cls) on full images or padded row slices.
#[inline]
pub fn rgb_u8_to_bgr_nchw_f32(
    rgb: &[u8],
    out_b: &mut [f32],
    out_g: &mut [f32],
    out_r: &mut [f32],
    scale_bgr: [f32; 3],
    bias_bgr: [f32; 3],
) {
    let n = (rgb.len() / 3)
        .min(out_b.len())
        .min(out_g.len())
        .min(out_r.len());
    if n == 0 {
        return;
    }
    let rgb = &rgb[..n * 3];
    let out_b = &mut out_b[..n];
    let out_g = &mut out_g[..n];
    let out_r = &mut out_r[..n];

    #[cfg(target_arch = "x86_64")]
    {
        let caps = cpu_caps();
        if caps.avx2 && caps.fma {
            // SAFETY: Cached CPUID verified `avx2` + `fma`; slice bounds checked above.
            unsafe {
                x86_impl::rgb_u8_to_bgr_nchw_avx2_fma(rgb, out_b, out_g, out_r, scale_bgr, bias_bgr)
            };
            return;
        }
        if caps.ssse3 {
            // SAFETY: Cached CPUID verified `ssse3` + baseline `sse2`; slice bounds checked above.
            unsafe {
                x86_impl::rgb_u8_to_bgr_nchw_ssse3(rgb, out_b, out_g, out_r, scale_bgr, bias_bgr)
            };
            return;
        }
        rgb_u8_to_bgr_nchw_f32_scalar(rgb, out_b, out_g, out_r, scale_bgr, bias_bgr);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = cpu_caps();
        // SAFETY: `neon` is baseline on `aarch64`; slice bounds checked above.
        unsafe { arm_impl::rgb_u8_to_bgr_nchw_neon(rgb, out_b, out_g, out_r, scale_bgr, bias_bgr) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = cpu_caps();
        rgb_u8_to_bgr_nchw_f32_scalar(rgb, out_b, out_g, out_r, scale_bgr, bias_bgr);
    }
}

/// Scalar reference for [`rgb_u8_to_bgr_nchw_f32`].
#[inline]
pub fn rgb_u8_to_bgr_nchw_f32_scalar(
    rgb: &[u8],
    out_b: &mut [f32],
    out_g: &mut [f32],
    out_r: &mut [f32],
    scale_bgr: [f32; 3],
    bias_bgr: [f32; 3],
) {
    let n = (rgb.len() / 3)
        .min(out_b.len())
        .min(out_g.len())
        .min(out_r.len());
    let [sb, sg, sr] = scale_bgr;
    let [bb, bg, br] = bias_bgr;
    for i in 0..n {
        let p = i * 3;
        out_b[i] = f32::from(rgb[p + 2]) * sb + bb;
        out_g[i] = f32::from(rgb[p + 1]) * sg + bg;
        out_r[i] = f32::from(rgb[p]) * sr + br;
    }
}

/// Packs `src[i] > thresh` into LSB-first `u64` bitmask words (`bit (i & 63)` of `out_words[i >> 6]`).
///
/// Returns the number of `u64` words written (`src.len().div_ceil(64).min(out_words.len())`).
/// IEEE 754 `NaN` evaluates to `0` (`false`) bit-identically across all ISAs.
#[inline]
pub fn threshold_f32_gt_bitmask(src: &[f32], thresh: f32, out_words: &mut [u64]) -> usize {
    if src.is_empty() || out_words.is_empty() {
        return 0;
    }
    let words_needed = src.len().div_ceil(64).min(out_words.len());
    let max_elems = src.len().min(words_needed.saturating_mul(64));
    let src = &src[..max_elems];
    let out = &mut out_words[..words_needed];

    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps().avx2 {
            // SAFETY: Cached CPUID verified `avx2`; bounds checked above.
            unsafe { x86_impl::threshold_f32_gt_bitmask_avx2(src, thresh, out) };
            return words_needed;
        }
        // SAFETY: `sse2` is baseline on `x86_64`; bounds checked above.
        unsafe { x86_impl::threshold_f32_gt_bitmask_sse2(src, thresh, out) };
        words_needed
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = cpu_caps();
        // SAFETY: `neon` is baseline on `aarch64`; bounds checked above.
        unsafe { arm_impl::threshold_f32_gt_bitmask_neon(src, thresh, out) };
        words_needed
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = cpu_caps();
        threshold_f32_gt_bitmask_scalar(src, thresh, out)
    }
}

/// Scalar reference for [`threshold_f32_gt_bitmask`].
#[inline]
pub fn threshold_f32_gt_bitmask_scalar(src: &[f32], thresh: f32, out_words: &mut [u64]) -> usize {
    let words_needed = src.len().div_ceil(64).min(out_words.len());
    for (w_idx, slot) in out_words[..words_needed].iter_mut().enumerate() {
        let base = w_idx * 64;
        let end = (base + 64).min(src.len());
        let mut word = 0u64;
        for (bit, &v) in src[base..end].iter().enumerate() {
            if v > thresh {
                word |= 1u64 << bit;
            }
        }
        *slot = word;
    }
    words_needed
}

/// Finds `(best_index, best_value)` using strict `v > best_val` starting from `(0, NEG_INFINITY)`.
///
/// Ties always resolve to the lowest index and `NaN` values are ignored — bit-exact with
/// greedy CTC argmax decoding across AVX2, SSE2, NEON, and scalar. Returns `None` on empty input.
#[inline]
#[must_use]
pub fn argmax_f32(slice: &[f32]) -> Option<(usize, f32)> {
    if slice.is_empty() {
        return None;
    }
    // Keep SIMD lane indices cleanly within u32/i32 range and skip vector setup for tiny slices
    if slice.len() < 16 || slice.len() > i32::MAX as usize {
        return argmax_f32_scalar(slice);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps().avx2 {
            // SAFETY: Cached CPUID verified `avx2`; `16 <= slice.len() <= i32::MAX`.
            return Some(unsafe { x86_impl::argmax_f32_avx2(slice) });
        }
        // SAFETY: `sse2` is baseline on `x86_64`; `16 <= slice.len() <= i32::MAX`.
        Some(unsafe { x86_impl::argmax_f32_sse2(slice) })
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = cpu_caps();
        // SAFETY: `neon` is baseline on `aarch64`; `16 <= slice.len() <= i32::MAX`.
        Some(unsafe { arm_impl::argmax_f32_neon(slice) })
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = cpu_caps();
        argmax_f32_scalar(slice)
    }
}

/// Scalar reference for [`argmax_f32`].
#[inline]
#[must_use]
pub fn argmax_f32_scalar(slice: &[f32]) -> Option<(usize, f32)> {
    if slice.is_empty() {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    Some((best_idx, best_val))
}

#[cfg(target_arch = "x86_64")]
mod x86_impl {
    use core::arch::x86_64::*;

    // SAFETY: Caller must verify CPUID `avx2` + `fma` before invoking.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn rgb_u8_to_bgr_nchw_avx2_fma(
        rgb: &[u8],
        out_b: &mut [f32],
        out_g: &mut [f32],
        out_r: &mut [f32],
        scale_bgr: [f32; 3],
        bias_bgr: [f32; 3],
    ) {
        let n = out_b.len();
        let sb = _mm256_set1_ps(scale_bgr[0]);
        let sg = _mm256_set1_ps(scale_bgr[1]);
        let sr = _mm256_set1_ps(scale_bgr[2]);
        let bb = _mm256_set1_ps(bias_bgr[0]);
        let bg = _mm256_set1_ps(bias_bgr[1]);
        let br = _mm256_set1_ps(bias_bgr[2]);

        // De-interleave 8 RGB pixels (24 bytes split across lo16 = bytes 0..16 and hi8 = bytes 16..24):
        // lo16 holds: R0 G0 B0 R1 G1 B1 R2 G2 B2 R3 G3 B3 R4 G4 B4 R5
        // hi8  holds: G5 B5 R6 G6 B6 R7 G7 B7 ..
        let shuf_r_lo = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_r_hi = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_g_lo = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_g_hi = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_b_lo = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_b_hi = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1);

        let src_ptr = rgb.as_ptr();
        let pb = out_b.as_mut_ptr();
        let pg = out_g.as_mut_ptr();
        let pr = out_r.as_mut_ptr();
        let mut i = 0usize;

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees `3 * i + 24 <= rgb.len()` and `i + 8 <= out_*.len()`.
            unsafe {
                let p = src_ptr.add(i * 3);
                let lo16 = _mm_loadu_si128(p.cast::<__m128i>());
                let hi8 = _mm_loadl_epi64(p.add(16).cast::<__m128i>());

                let r_u8 = _mm_or_si128(
                    _mm_shuffle_epi8(lo16, shuf_r_lo),
                    _mm_shuffle_epi8(hi8, shuf_r_hi),
                );
                let g_u8 = _mm_or_si128(
                    _mm_shuffle_epi8(lo16, shuf_g_lo),
                    _mm_shuffle_epi8(hi8, shuf_g_hi),
                );
                let b_u8 = _mm_or_si128(
                    _mm_shuffle_epi8(lo16, shuf_b_lo),
                    _mm_shuffle_epi8(hi8, shuf_b_hi),
                );

                let vf_b = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b_u8));
                let vf_g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g_u8));
                let vf_r = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r_u8));

                _mm256_storeu_ps(pb.add(i), _mm256_fmadd_ps(vf_b, sb, bb));
                _mm256_storeu_ps(pg.add(i), _mm256_fmadd_ps(vf_g, sg, bg));
                _mm256_storeu_ps(pr.add(i), _mm256_fmadd_ps(vf_r, sr, br));
            }
            i += 8;
        }

        if i < n {
            super::rgb_u8_to_bgr_nchw_f32_scalar(
                &rgb[i * 3..],
                &mut out_b[i..],
                &mut out_g[i..],
                &mut out_r[i..],
                scale_bgr,
                bias_bgr,
            );
        }
    }

    // SAFETY: Caller must verify CPUID `ssse3` before invoking.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn rgb_u8_to_bgr_nchw_ssse3(
        rgb: &[u8],
        out_b: &mut [f32],
        out_g: &mut [f32],
        out_r: &mut [f32],
        scale_bgr: [f32; 3],
        bias_bgr: [f32; 3],
    ) {
        let n = out_b.len();
        let sb = _mm_set1_ps(scale_bgr[0]);
        let sg = _mm_set1_ps(scale_bgr[1]);
        let sr = _mm_set1_ps(scale_bgr[2]);
        let bb = _mm_set1_ps(bias_bgr[0]);
        let bg = _mm_set1_ps(bias_bgr[1]);
        let br = _mm_set1_ps(bias_bgr[2]);

        // Unpack 4 RGB pixels (12 bytes) directly into 4 x u32 lanes via SSSE3 pshufb
        let shuf_r = _mm_setr_epi8(0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1);
        let shuf_g = _mm_setr_epi8(1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1);
        let shuf_b = _mm_setr_epi8(2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1);

        let src_ptr = rgb.as_ptr();
        let pb = out_b.as_mut_ptr();
        let pg = out_g.as_mut_ptr();
        let pr = out_r.as_mut_ptr();
        let mut i = 0usize;

        // Require i + 6 <= n so the 16-byte load at 3*i never reads past rgb.len() (18 >= 16)
        while i + 6 <= n {
            // SAFETY: `i + 6 <= n` guarantees `3 * i + 16 <= 3 * n == rgb.len()`.
            unsafe {
                let raw = _mm_loadu_si128(src_ptr.add(i * 3).cast::<__m128i>());
                let vf_b = _mm_cvtepi32_ps(_mm_shuffle_epi8(raw, shuf_b));
                let vf_g = _mm_cvtepi32_ps(_mm_shuffle_epi8(raw, shuf_g));
                let vf_r = _mm_cvtepi32_ps(_mm_shuffle_epi8(raw, shuf_r));

                _mm_storeu_ps(pb.add(i), _mm_add_ps(_mm_mul_ps(vf_b, sb), bb));
                _mm_storeu_ps(pg.add(i), _mm_add_ps(_mm_mul_ps(vf_g, sg), bg));
                _mm_storeu_ps(pr.add(i), _mm_add_ps(_mm_mul_ps(vf_r, sr), br));
            }
            i += 4;
        }

        if i < n {
            super::rgb_u8_to_bgr_nchw_f32_scalar(
                &rgb[i * 3..],
                &mut out_b[i..],
                &mut out_g[i..],
                &mut out_r[i..],
                scale_bgr,
                bias_bgr,
            );
        }
    }

    // SAFETY: Caller must verify CPUID `avx2` before invoking.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn threshold_f32_gt_bitmask_avx2(
        src: &[f32],
        thresh: f32,
        out_words: &mut [u64],
    ) {
        let vt = _mm256_set1_ps(thresh);
        let full_words = src.len() / 64;
        let ptr = src.as_ptr();

        for (w, slot) in out_words.iter_mut().take(full_words).enumerate() {
            let base = w * 64;
            // SAFETY: `base + 64 <= src.len()`.
            let word = unsafe {
                let m0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_loadu_ps(ptr.add(base)),
                    vt,
                )) as u64;
                let m1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_loadu_ps(ptr.add(base + 8)),
                    vt,
                )) as u64;
                let m2 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_loadu_ps(ptr.add(base + 16)),
                    vt,
                )) as u64;
                let m3 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_loadu_ps(ptr.add(base + 24)),
                    vt,
                )) as u64;
                let m4 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_loadu_ps(ptr.add(base + 32)),
                    vt,
                )) as u64;
                let m5 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_loadu_ps(ptr.add(base + 40)),
                    vt,
                )) as u64;
                let m6 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_loadu_ps(ptr.add(base + 48)),
                    vt,
                )) as u64;
                let m7 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_loadu_ps(ptr.add(base + 56)),
                    vt,
                )) as u64;
                m0 | (m1 << 8)
                    | (m2 << 16)
                    | (m3 << 24)
                    | (m4 << 32)
                    | (m5 << 40)
                    | (m6 << 48)
                    | (m7 << 56)
            };
            *slot = word;
        }

        if full_words < out_words.len() {
            super::threshold_f32_gt_bitmask_scalar(
                &src[full_words * 64..],
                thresh,
                &mut out_words[full_words..],
            );
        }
    }

    // SAFETY: `sse2` is baseline on `x86_64`.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn threshold_f32_gt_bitmask_sse2(
        src: &[f32],
        thresh: f32,
        out_words: &mut [u64],
    ) {
        let vt = _mm_set1_ps(thresh);
        let full_words = src.len() / 64;
        let ptr = src.as_ptr();

        for (w, slot) in out_words.iter_mut().take(full_words).enumerate() {
            let base = w * 64;
            let mut word = 0u64;
            for k in 0..16 {
                // SAFETY: `base + k * 4 + 4 <= src.len()`.
                let m = unsafe {
                    _mm_movemask_ps(_mm_cmpgt_ps(_mm_loadu_ps(ptr.add(base + k * 4)), vt)) as u64
                };
                word |= m << (k * 4);
            }
            *slot = word;
        }

        if full_words < out_words.len() {
            super::threshold_f32_gt_bitmask_scalar(
                &src[full_words * 64..],
                thresh,
                &mut out_words[full_words..],
            );
        }
    }

    // SAFETY: Caller must verify CPUID `avx2` and `16 <= slice.len() <= i32::MAX`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn argmax_f32_avx2(slice: &[f32]) -> (usize, f32) {
        let n = slice.len();
        let ptr = slice.as_ptr();
        let mut best_val = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut best_idx = _mm256_setzero_si256();
        let mut cur_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let step = _mm256_set1_epi32(8);

        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let v = _mm256_loadu_ps(ptr.add(i));
                let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(v, best_val);
                best_val = _mm256_blendv_ps(best_val, v, gt);
                best_idx = _mm256_blendv_epi8(best_idx, cur_idx, _mm256_castps_si256(gt));
            }
            cur_idx = _mm256_add_epi32(cur_idx, step);
            i += 8;
        }

        let mut vals = [0.0f32; 8];
        let mut idxs = [0i32; 8];
        // SAFETY: Stack arrays are 32 bytes wide.
        unsafe {
            _mm256_storeu_ps(vals.as_mut_ptr(), best_val);
            _mm256_storeu_si256(idxs.as_mut_ptr().cast::<__m256i>(), best_idx);
        }

        // Reduce 8 lanes preserving strict lowest-index tie-breaking
        let mut final_idx = 0usize;
        let mut final_val = f32::NEG_INFINITY;
        for lane in 0..8 {
            let v = vals[lane];
            let idx = idxs[lane] as usize;
            if v > final_val || (v == final_val && v > f32::NEG_INFINITY && idx < final_idx) {
                final_val = v;
                final_idx = idx;
            }
        }
        while i < n {
            let v = slice[i];
            if v > final_val {
                final_val = v;
                final_idx = i;
            }
            i += 1;
        }
        (final_idx, final_val)
    }

    // SAFETY: `sse2` is baseline on `x86_64`; caller guarantees `16 <= slice.len() <= i32::MAX`.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn argmax_f32_sse2(slice: &[f32]) -> (usize, f32) {
        let n = slice.len();
        let ptr = slice.as_ptr();
        let mut best_val = _mm_set1_ps(f32::NEG_INFINITY);
        let mut best_idx = _mm_setzero_si128();
        let mut cur_idx = _mm_setr_epi32(0, 1, 2, 3);
        let step = _mm_set1_epi32(4);

        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let v = _mm_loadu_ps(ptr.add(i));
                let gt = _mm_cmpgt_ps(v, best_val);
                let gti = _mm_castps_si128(gt);
                best_val = _mm_or_ps(_mm_and_ps(gt, v), _mm_andnot_ps(gt, best_val));
                best_idx = _mm_or_si128(_mm_and_si128(gti, cur_idx), _mm_andnot_si128(gti, best_idx));
            }
            cur_idx = _mm_add_epi32(cur_idx, step);
            i += 4;
        }

        let mut vals = [0.0f32; 4];
        let mut idxs = [0i32; 4];
        // SAFETY: Stack arrays are 16 bytes wide.
        unsafe {
            _mm_storeu_ps(vals.as_mut_ptr(), best_val);
            _mm_storeu_si128(idxs.as_mut_ptr().cast::<__m128i>(), best_idx);
        }

        let mut final_idx = 0usize;
        let mut final_val = f32::NEG_INFINITY;
        for lane in 0..4 {
            let v = vals[lane];
            let idx = idxs[lane] as usize;
            if v > final_val || (v == final_val && v > f32::NEG_INFINITY && idx < final_idx) {
                final_val = v;
                final_idx = idx;
            }
        }
        while i < n {
            let v = slice[i];
            if v > final_val {
                final_val = v;
                final_idx = i;
            }
            i += 1;
        }
        (final_idx, final_val)
    }
}

#[cfg(target_arch = "aarch64")]
mod arm_impl {
    use core::arch::aarch64::*;

    // SAFETY: `neon` is baseline on `aarch64`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn rgb_u8_to_bgr_nchw_neon(
        rgb: &[u8],
        out_b: &mut [f32],
        out_g: &mut [f32],
        out_r: &mut [f32],
        scale_bgr: [f32; 3],
        bias_bgr: [f32; 3],
    ) {
        let n = out_b.len();
        let sb = vdupq_n_f32(scale_bgr[0]);
        let sg = vdupq_n_f32(scale_bgr[1]);
        let sr = vdupq_n_f32(scale_bgr[2]);
        let bb = vdupq_n_f32(bias_bgr[0]);
        let bg = vdupq_n_f32(bias_bgr[1]);
        let br = vdupq_n_f32(bias_bgr[2]);

        let src_ptr = rgb.as_ptr();
        let pb = out_b.as_mut_ptr();
        let pg = out_g.as_mut_ptr();
        let pr = out_r.as_mut_ptr();
        let mut i = 0usize;

        // SAFETY: Caller guarantees `dst` has room for 16 `f32` writes.
        #[inline(always)]
        unsafe fn store_16_u8_norm(
            v: uint8x16_t,
            scale: float32x4_t,
            bias: float32x4_t,
            dst: *mut f32,
        ) {
            let lo16 = vmovl_u8(vget_low_u8(v));
            let hi16 = vmovl_u8(vget_high_u8(v));
            let f0 = vfmaq_f32(bias, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), scale);
            let f1 = vfmaq_f32(bias, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), scale);
            let f2 = vfmaq_f32(bias, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), scale);
            let f3 = vfmaq_f32(bias, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), scale);
            // SAFETY: Caller guarantees `dst..dst+16` is valid writable memory.
            unsafe {
                vst1q_f32(dst, f0);
                vst1q_f32(dst.add(4), f1);
                vst1q_f32(dst.add(8), f2);
                vst1q_f32(dst.add(12), f3);
            }
        }

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees `3 * i + 48 <= rgb.len()` and `i + 16 <= out_*.len()`.
            unsafe {
                let px = vld3q_u8(src_ptr.add(i * 3));
                store_16_u8_norm(px.2, sb, bb, pb.add(i));
                store_16_u8_norm(px.1, sg, bg, pg.add(i));
                store_16_u8_norm(px.0, sr, br, pr.add(i));
            }
            i += 16;
        }

        if i < n {
            super::rgb_u8_to_bgr_nchw_f32_scalar(
                &rgb[i * 3..],
                &mut out_b[i..],
                &mut out_g[i..],
                &mut out_r[i..],
                scale_bgr,
                bias_bgr,
            );
        }
    }

    // SAFETY: `neon` is baseline on `aarch64`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn threshold_f32_gt_bitmask_neon(
        src: &[f32],
        thresh: f32,
        out_words: &mut [u64],
    ) {
        let vt = vdupq_n_f32(thresh);
        let bit_weights: [u32; 4] = [1, 2, 4, 8];
        // SAFETY: 16-byte stack array.
        let weights = unsafe { vld1q_u32(bit_weights.as_ptr()) };
        let full_words = src.len() / 64;
        let ptr = src.as_ptr();

        for (w, slot) in out_words.iter_mut().take(full_words).enumerate() {
            let base = w * 64;
            let mut word = 0u64;
            for k in 0..16 {
                // SAFETY: `base + k * 4 + 4 <= src.len()`.
                let nibble = unsafe {
                    let v = vld1q_f32(ptr.add(base + k * 4));
                    let cmp = vcgtq_f32(v, vt);
                    u64::from(vaddvq_u32(vandq_u32(cmp, weights)))
                };
                word |= nibble << (k * 4);
            }
            *slot = word;
        }

        if full_words < out_words.len() {
            super::threshold_f32_gt_bitmask_scalar(
                &src[full_words * 64..],
                thresh,
                &mut out_words[full_words..],
            );
        }
    }

    // SAFETY: `neon` is baseline on `aarch64`; caller guarantees `16 <= slice.len() <= i32::MAX`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn argmax_f32_neon(slice: &[f32]) -> (usize, f32) {
        let n = slice.len();
        let ptr = slice.as_ptr();
        let mut best_val = vdupq_n_f32(f32::NEG_INFINITY);
        let mut best_idx = vdupq_n_u32(0);
        let init_idxs: [u32; 4] = [0, 1, 2, 3];
        // SAFETY: 16-byte stack array.
        let mut cur_idx = unsafe { vld1q_u32(init_idxs.as_ptr()) };
        let step = vdupq_n_u32(4);

        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let v = vld1q_f32(ptr.add(i));
                let gt = vcgtq_f32(v, best_val);
                best_val = vbslq_f32(gt, v, best_val);
                best_idx = vbslq_u32(gt, cur_idx, best_idx);
            }
            cur_idx = vaddq_u32(cur_idx, step);
            i += 4;
        }

        let mut vals = [0.0f32; 4];
        let mut idxs = [0u32; 4];
        // SAFETY: 16-byte stack arrays.
        unsafe {
            vst1q_f32(vals.as_mut_ptr(), best_val);
            vst1q_u32(idxs.as_mut_ptr(), best_idx);
        }

        let mut final_idx = 0usize;
        let mut final_val = f32::NEG_INFINITY;
        for lane in 0..4 {
            let v = vals[lane];
            let idx = idxs[lane] as usize;
            if v > final_val || (v == final_val && v > f32::NEG_INFINITY && idx < final_idx) {
                final_val = v;
                final_idx = idx;
            }
        }
        while i < n {
            let v = slice[i];
            if v > final_val {
                final_val = v;
                final_idx = i;
            }
            i += 1;
        }
        (final_idx, final_val)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_u8_to_bgr_nchw_matches_scalar_across_lengths() {
        let scale = [1.0 / (255.0 * 0.229), 1.0 / (255.0 * 0.224), 1.0 / (255.0 * 0.225)];
        let bias = [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225];
        for n in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 37, 129] {
            let rgb: Vec<u8> = (0..n * 3).map(|i| ((i * 37 + 13) % 256) as u8).collect();
            let (mut sb, mut sg, mut sr) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let (mut eb, mut eg, mut er) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            rgb_u8_to_bgr_nchw_f32(&rgb, &mut sb, &mut sg, &mut sr, scale, bias);
            rgb_u8_to_bgr_nchw_f32_scalar(&rgb, &mut eb, &mut eg, &mut er, scale, bias);
            for i in 0..n {
                assert!((sb[i] - eb[i]).abs() < 1e-5, "B mismatch at n={n} i={i}");
                assert!((sg[i] - eg[i]).abs() < 1e-5, "G mismatch at n={n} i={i}");
                assert!((sr[i] - er[i]).abs() < 1e-5, "R mismatch at n={n} i={i}");
            }
        }
    }

    #[test]
    fn threshold_bitmask_is_bit_exact_with_scalar_and_nan() {
        for n in [0usize, 1, 7, 16, 63, 64, 65, 128, 131, 257] {
            let mut data: Vec<f32> = (0..n).map(|i| ((i * 19) % 100) as f32 / 100.0).collect();
            if n > 10 {
                data[3] = f32::NAN;
                data[10] = 0.3; // exact boundary must be false (strict >)
            }
            let words = n.div_ceil(64).max(1);
            let mut got = vec![0u64; words];
            let mut exp = vec![0u64; words];
            let gw = threshold_f32_gt_bitmask(&data, 0.3, &mut got);
            let ew = threshold_f32_gt_bitmask_scalar(&data, 0.3, &mut exp);
            assert_eq!(gw, ew);
            assert_eq!(got[..gw], exp[..ew], "bitmask mismatch for n={n}");
        }
    }

    #[test]
    fn argmax_matches_scalar_including_ties_and_nans() {
        assert_eq!(argmax_f32(&[]), None);
        for n in [1usize, 4, 15, 16, 17, 31, 32, 33, 97, 513] {
            let mut v: Vec<f32> = (0..n).map(|i| ((i * 29) % 97) as f32 - 40.0).collect();
            if n > 20 {
                v[5] = f32::NAN;
                v[12] = 99.5;
                v[19] = 99.5; // tie: lowest index 12 must win
            }
            assert_eq!(argmax_f32(&v), argmax_f32_scalar(&v), "mismatch for n={n}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_sse_fallback_kernels_match_scalar() {
        let scale = [2.0 / 255.0; 3];
        let bias = [-1.0; 3];
        let rgb: Vec<u8> = (0..37 * 3).map(|i| ((i * 41 + 7) % 256) as u8).collect();
        let (mut sb, mut sg, mut sr) = (vec![0.0; 37], vec![0.0; 37], vec![0.0; 37]);
        let (mut eb, mut eg, mut er) = (vec![0.0; 37], vec![0.0; 37], vec![0.0; 37]);
        rgb_u8_to_bgr_nchw_f32_scalar(&rgb, &mut eb, &mut eg, &mut er, scale, bias);
        if cpu_caps().ssse3 {
            // SAFETY: CPUID verified `ssse3`.
            unsafe {
                x86_impl::rgb_u8_to_bgr_nchw_ssse3(&rgb, &mut sb, &mut sg, &mut sr, scale, bias);
            }
            for i in 0..37 {
                assert!((sb[i] - eb[i]).abs() < 1e-5);
                assert!((sg[i] - eg[i]).abs() < 1e-5);
                assert!((sr[i] - er[i]).abs() < 1e-5);
            }
        }
        let data: Vec<f32> = (0..131).map(|i| ((i * 19) % 100) as f32 / 100.0).collect();
        let mut got = vec![0u64; 3];
        let mut exp = vec![0u64; 3];
        threshold_f32_gt_bitmask_scalar(&data, 0.3, &mut exp);
        // SAFETY: `sse2` is baseline on `x86_64`.
        unsafe { x86_impl::threshold_f32_gt_bitmask_sse2(&data, 0.3, &mut got) };
        assert_eq!(got, exp);
        // SAFETY: `sse2` is baseline on `x86_64`.
        assert_eq!(unsafe { x86_impl::argmax_f32_sse2(&data) }, argmax_f32_scalar(&data).unwrap());
    }
}

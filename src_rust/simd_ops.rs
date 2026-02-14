use ndarray::ArrayView1;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub fn simd_sum(a: &ArrayView1<f64>) -> f64 {
    let s = a.as_slice().unwrap();

    #[cfg(target_arch = "aarch64")]
    { simd_sum_neon(s) }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { simd_sum_avx2(s) }
        } else {
            s.iter().sum()
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    { s.iter().sum() }
}

// ── ARM NEON — 4 accumulators × 2×f64 = 8 f64/iter ────────────────

#[cfg(target_arch = "aarch64")]
fn simd_sum_neon(a: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 8;
    unsafe {
        let mut a0 = vdupq_n_f64(0.0);
        let mut a1 = vdupq_n_f64(0.0);
        let mut a2 = vdupq_n_f64(0.0);
        let mut a3 = vdupq_n_f64(0.0);

        let p = a.as_ptr();
        for i in 0..chunks {
            let base = i * 8;
            a0 = vaddq_f64(a0, vld1q_f64(p.add(base)));
            a1 = vaddq_f64(a1, vld1q_f64(p.add(base + 2)));
            a2 = vaddq_f64(a2, vld1q_f64(p.add(base + 4)));
            a3 = vaddq_f64(a3, vld1q_f64(p.add(base + 6)));
        }

        a0 = vaddq_f64(a0, a1);
        a2 = vaddq_f64(a2, a3);
        a0 = vaddq_f64(a0, a2);
        let mut result = vgetq_lane_f64(a0, 0) + vgetq_lane_f64(a0, 1);

        for i in (chunks * 8)..len {
            result += a[i];
        }
        result
    }
}

// ── x86_64 AVX2 — 4 accumulators × 4×f64 = 16 f64/iter ────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn simd_sum_avx2(a: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 16;

    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut a2 = _mm256_setzero_pd();
    let mut a3 = _mm256_setzero_pd();

    let p = a.as_ptr();
    for i in 0..chunks {
        let base = i * 16;
        a0 = _mm256_add_pd(a0, _mm256_loadu_pd(p.add(base)));
        a1 = _mm256_add_pd(a1, _mm256_loadu_pd(p.add(base + 4)));
        a2 = _mm256_add_pd(a2, _mm256_loadu_pd(p.add(base + 8)));
        a3 = _mm256_add_pd(a3, _mm256_loadu_pd(p.add(base + 12)));
    }

    a0 = _mm256_add_pd(a0, a1);
    a2 = _mm256_add_pd(a2, a3);
    a0 = _mm256_add_pd(a0, a2);

    let mut buf = [0.0; 4];
    _mm256_storeu_pd(buf.as_mut_ptr(), a0);
    let mut result: f64 = buf.iter().sum();

    for i in (chunks * 16)..len {
        result += a[i];
    }
    result
}

// ════════════════════════════════════════════════════════════════════
// SIMD dot products for SB solver
// ════════════════════════════════════════════════════════════════════

// ── f64 dot product ────────────────────────────────────────────────

#[inline(always)]
pub fn simd_dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());

    #[cfg(target_arch = "aarch64")]
    { simd_dot_f64_neon(a, b) }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("fma") {
            unsafe { simd_dot_f64_avx2(a, b) }
        } else {
            a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn simd_dot_f64_neon(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 8;
    unsafe {
        let mut acc0 = vdupq_n_f64(0.0);
        let mut acc1 = vdupq_n_f64(0.0);
        let mut acc2 = vdupq_n_f64(0.0);
        let mut acc3 = vdupq_n_f64(0.0);

        let pa = a.as_ptr();
        let pb = b.as_ptr();
        for i in 0..chunks {
            let base = i * 8;
            acc0 = vfmaq_f64(acc0, vld1q_f64(pa.add(base)),     vld1q_f64(pb.add(base)));
            acc1 = vfmaq_f64(acc1, vld1q_f64(pa.add(base + 2)), vld1q_f64(pb.add(base + 2)));
            acc2 = vfmaq_f64(acc2, vld1q_f64(pa.add(base + 4)), vld1q_f64(pb.add(base + 4)));
            acc3 = vfmaq_f64(acc3, vld1q_f64(pa.add(base + 6)), vld1q_f64(pb.add(base + 6)));
        }

        acc0 = vaddq_f64(acc0, acc1);
        acc2 = vaddq_f64(acc2, acc3);
        acc0 = vaddq_f64(acc0, acc2);
        let mut result = vgetq_lane_f64(acc0, 0) + vgetq_lane_f64(acc0, 1);

        for i in (chunks * 8)..len {
            result += *a.get_unchecked(i) * *b.get_unchecked(i);
        }
        result
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline(always)]
unsafe fn simd_dot_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 16;

    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();

    let pa = a.as_ptr();
    let pb = b.as_ptr();
    for i in 0..chunks {
        let base = i * 16;
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(base)),     _mm256_loadu_pd(pb.add(base)),     acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(base + 4)), _mm256_loadu_pd(pb.add(base + 4)), acc1);
        acc2 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(base + 8)), _mm256_loadu_pd(pb.add(base + 8)), acc2);
        acc3 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(base + 12)), _mm256_loadu_pd(pb.add(base + 12)), acc3);
    }

    acc0 = _mm256_add_pd(acc0, acc1);
    acc2 = _mm256_add_pd(acc2, acc3);
    acc0 = _mm256_add_pd(acc0, acc2);

    let mut buf = [0.0f64; 4];
    _mm256_storeu_pd(buf.as_mut_ptr(), acc0);
    let mut result: f64 = buf[0] + buf[1] + buf[2] + buf[3];

    for i in (chunks * 16)..len {
        result += *a.get_unchecked(i) * *b.get_unchecked(i);
    }
    result
}

// ── f32 dot product ────────────────────────────────────────────────

#[inline(always)]
pub fn simd_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    #[cfg(target_arch = "aarch64")]
    { simd_dot_f32_neon(a, b) }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("fma") {
            unsafe { simd_dot_f32_avx2(a, b) }
        } else {
            a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() }
}

// NEON f32: 4 accumulators × 4×f32 = 16 f32/iter
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn simd_dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 16;
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);

        let pa = a.as_ptr();
        let pb = b.as_ptr();
        for i in 0..chunks {
            let base = i * 16;
            acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(base)),      vld1q_f32(pb.add(base)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(base + 4)),  vld1q_f32(pb.add(base + 4)));
            acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(base + 8)),  vld1q_f32(pb.add(base + 8)));
            acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(base + 12)), vld1q_f32(pb.add(base + 12)));
        }

        acc0 = vaddq_f32(acc0, acc1);
        acc2 = vaddq_f32(acc2, acc3);
        acc0 = vaddq_f32(acc0, acc2);
        let mut result = vgetq_lane_f32(acc0, 0) + vgetq_lane_f32(acc0, 1)
                       + vgetq_lane_f32(acc0, 2) + vgetq_lane_f32(acc0, 3);

        for i in (chunks * 16)..len {
            result += *a.get_unchecked(i) * *b.get_unchecked(i);
        }
        result
    }
}

// AVX2 f32: 4 accumulators × 8×f32 = 32 f32/iter
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline(always)]
unsafe fn simd_dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 32;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let pa = a.as_ptr();
    let pb = b.as_ptr();
    for i in 0..chunks {
        let base = i * 32;
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(base)),      _mm256_loadu_ps(pb.add(base)),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(base + 8)),  _mm256_loadu_ps(pb.add(base + 8)),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(base + 16)), _mm256_loadu_ps(pb.add(base + 16)), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(base + 24)), _mm256_loadu_ps(pb.add(base + 24)), acc3);
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);

    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc0);
    let mut result: f32 = buf[0] + buf[1] + buf[2] + buf[3]
                        + buf[4] + buf[5] + buf[6] + buf[7];

    for i in (chunks * 32)..len {
        result += *a.get_unchecked(i) * *b.get_unchecked(i);
    }
    result
}

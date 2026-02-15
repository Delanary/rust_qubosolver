/// Dense matrix-vector multiply kernels for benchmarking.
///
/// Three variants for A/B comparison:
///   - `matvec_f32_sgemv`: Apple Accelerate cblas_sgemv (Level-2 BLAS, NEON only)
///   - `matvec_f32_sgemm`: Apple Accelerate cblas_sgemm (Level-3 BLAS, activates AMX)
///   - `matvec_f32_simd`:  Row-by-row NEON/AVX2 SIMD dot products (portable fallback)

// ── Kernel selector ──────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatvecKernel {
    Sgemv,  // cblas_sgemv (Level-2 BLAS, NEON path on M1)
    Sgemm,  // cblas_sgemm (Level-3 BLAS, AMX path on M1)
    Simd,   // Hand-rolled NEON/AVX2 dot products
}

// ── FFI declarations ─────────────────────────────────────────────────

#[cfg(target_os = "macos")]
mod ffi {
    pub const CBLAS_ROW_MAJOR: i32 = 101;
    pub const CBLAS_NO_TRANS: i32 = 111;

    extern "C" {
        pub fn cblas_sgemv(
            order: i32,
            trans: i32,
            m: i32,
            n: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            x: *const f32,
            incx: i32,
            beta: f32,
            y: *mut f32,
            incy: i32,
        );

        pub fn cblas_sgemm(
            order: i32,
            transa: i32,
            transb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
}

// ── Kernel implementations ───────────────────────────────────────────

/// Compute y = A * x via cblas_sgemv (Level-2 BLAS).
/// On M1: runs on NEON pipelines only (~25 GFLOP/s, flat across N).
#[no_mangle]
#[inline(never)]
pub fn matvec_f32_sgemv(a: &[f32], x: &[f32], y: &mut [f32], m: usize, n: usize) {
    debug_assert_eq!(a.len(), m * n);
    debug_assert_eq!(x.len(), n);
    debug_assert_eq!(y.len(), m);

    #[cfg(target_os = "macos")]
    unsafe {
        ffi::cblas_sgemv(
            ffi::CBLAS_ROW_MAJOR,
            ffi::CBLAS_NO_TRANS,
            m as i32,
            n as i32,
            1.0f32,
            a.as_ptr(),
            n as i32,
            x.as_ptr(),
            1,
            0.0f32,
            y.as_mut_ptr(),
            1,
        );
    }

    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..m {
            let row = &a[i * n..(i + 1) * n];
            y[i] = crate::simd_ops::simd_dot_f32(row, x);
        }
    }
}

/// Compute y = A * x via cblas_sgemm (Level-3 BLAS).
/// Treats x as an n-by-1 matrix: C(m,1) = A(m,n) * B(n,1).
/// On M1: activates AMX coprocessor (~60-79 GFLOP/s when matrix fits in L2).
#[no_mangle]
#[inline(never)]
pub fn matvec_f32_sgemm(a: &[f32], x: &[f32], y: &mut [f32], m: usize, n: usize) {
    debug_assert_eq!(a.len(), m * n);
    debug_assert_eq!(x.len(), n);
    debug_assert_eq!(y.len(), m);

    #[cfg(target_os = "macos")]
    unsafe {
        ffi::cblas_sgemm(
            ffi::CBLAS_ROW_MAJOR,
            ffi::CBLAS_NO_TRANS,
            ffi::CBLAS_NO_TRANS,
            m as i32,       // M: rows of A / rows of C
            1,              // N: cols of B / cols of C (vector = 1 column)
            n as i32,       // K: cols of A / rows of B
            1.0f32,         // alpha
            a.as_ptr(),     // A: m-by-k row-major
            n as i32,       // lda = k
            x.as_ptr(),     // B: k-by-1 row-major (the vector)
            1,              // ldb = 1
            0.0f32,         // beta
            y.as_mut_ptr(), // C: m-by-1 row-major
            1,              // ldc = 1
        );
    }

    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..m {
            let row = &a[i * n..(i + 1) * n];
            y[i] = crate::simd_ops::simd_dot_f32(row, x);
        }
    }
}

/// Row-by-row NEON/AVX2 SIMD dot products (portable, no BLAS dependency).
#[no_mangle]
#[inline(never)]
pub fn matvec_f32_simd(a: &[f32], x: &[f32], y: &mut [f32], m: usize, n: usize) {
    debug_assert_eq!(a.len(), m * n);
    debug_assert_eq!(x.len(), n);
    debug_assert_eq!(y.len(), m);

    for i in 0..m {
        let row = &a[i * n..(i + 1) * n];
        y[i] = crate::simd_ops::simd_dot_f32(row, x);
    }
}

/// Dispatch to a specific kernel variant.
#[inline]
pub fn matvec_f32_dispatch(
    kernel: MatvecKernel,
    a: &[f32],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    n: usize,
) {
    match kernel {
        MatvecKernel::Sgemv => matvec_f32_sgemv(a, x, y, m, n),
        MatvecKernel::Sgemm => matvec_f32_sgemm(a, x, y, m, n),
        MatvecKernel::Simd  => matvec_f32_simd(a, x, y, m, n),
    }
}

/// Default matvec_f32: calls sgemv for backward compatibility.
/// Used by the Float trait impl for f32.
#[inline]
pub fn matvec_f32(a: &[f32], x: &[f32], y: &mut [f32], m: usize, n: usize) {
    matvec_f32_sgemv(a, x, y, m, n);
}

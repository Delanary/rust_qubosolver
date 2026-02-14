use crate::bench::Suite;
use crate::simd_ops;
use ndarray::Array1;
use std::hint::black_box;

fn naive_sum(data: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for &x in data {
        s += x;
    }
    s
}

pub fn run() {
    println!("microbench — simd vs scalar vs cache latency");
    println!("arch: {}{}", std::env::consts::ARCH, detect_simd());

    let mut s = Suite::new();

    let levels: &[(&str, usize)] = &[
        ("L1_8KB", 1024),
        ("L2_256KB", 32768),
        ("L3_2MB", 262144),
        ("RAM_16MB", 2097152),
    ];

    {
        let mut g = s.group("simd_sum");
        for &(tag, n) in levels {
            let d = Array1::from_vec((0..n).map(|i| i as f64).collect::<Vec<_>>());
            g.bench(tag, n * 8, n, || simd_ops::simd_sum(&d.view()));
        }
    }

    {
        let mut g = s.group("naive_sum");
        for &(tag, n) in levels {
            let d: Vec<f64> = (0..n).map(|i| i as f64).collect();
            g.bench(tag, n * 8, n, || naive_sum(&d));
        }
    }

    {
        let mut g = s.group("cache latency (pointer chase)");
        let tests: &[(&str, usize)] = &[
            ("L1_16KB", 2048),
            ("L2_128KB", 16384),
            ("L2_512KB", 65536),
            ("L3_4MB", 524288),
            ("RAM_32MB", 4194304),
        ];

        for &(tag, count) in tests {
            let mut idx: Vec<usize> = (0..count).collect();
            let mut rng: u64 = 0xdeadbeef12345678;
            for i in (1..count).rev() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let j = (rng >> 33) as usize % (i + 1);
                idx.swap(i, j);
            }

            g.bench(tag, count * 8, count, || {
                let mut i = 0usize;
                for _ in 0..count {
                    i = black_box(idx[black_box(i)]);
                }
                i
            });
        }
    }

    s.print();
}

fn detect_simd() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    { ", NEON" }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") { ", AVX2" }
        else if is_x86_feature_detected!("avx") { ", AVX" }
        else { ", SSE2" }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    { "" }
}

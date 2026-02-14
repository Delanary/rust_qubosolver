#![allow(unused)]

#[path = "../bench.rs"]
mod bench;
#[path = "../simd_ops.rs"]
mod simd_ops;
#[path = "../benchmarks.rs"]
mod benchmarks;

fn main() {
    benchmarks::run();
}

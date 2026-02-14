//! Lightweight microbenchmark harness.
//!
//! ```ignore
//! let mut s = bench::Suite::new();
//! {
//!     let mut g = s.group("my_group");
//!     g.bench("case_a", 1024, 128, || do_work()); // bytes, elements
//! }
//! s.print();
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

struct Entry {
    name: String,
    bytes: usize,
    elements: usize,
    samples: Vec<Duration>,
}

impl Entry {
    fn median_ns(&self) -> f64 {
        let mut v: Vec<f64> = self.samples.iter().map(|d| d.as_nanos() as f64).collect();
        v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        let m = v.len() / 2;
        if v.len() % 2 == 0 {
            (v[m - 1] + v[m]) / 2.0
        } else {
            v[m]
        }
    }

    fn min_ns(&self) -> f64 {
        self.samples.iter().min().unwrap().as_nanos() as f64
    }

    fn gbps(&self) -> f64 {
        let ns = self.median_ns();
        if ns == 0.0 { return 0.0; }
        self.bytes as f64 / ns
    }

    fn ns_per_elem(&self) -> f64 {
        let ns = self.median_ns();
        if self.elements == 0 { return 0.0; }
        ns / self.elements as f64
    }
}

pub struct Suite {
    target_ms: u64,
    groups: Vec<(String, Vec<Entry>)>,
}

impl Suite {
    pub fn new() -> Self {
        Self {
            target_ms: 500,
            groups: vec![],
        }
    }

    /// Set the measurement time budget per benchmark (default 500 ms).
    pub fn target_ms(mut self, ms: u64) -> Self {
        self.target_ms = ms;
        self
    }

    /// Start a new benchmark group. Drop the returned [`Group`] before calling again.
    pub fn group(&mut self, name: &str) -> Group<'_> {
        self.groups.push((name.to_string(), vec![]));
        Group { suite: self }
    }

    /// Print all collected results to stdout.
    pub fn print(&self) {
        for (name, entries) in &self.groups {
            println!();
            println!("  {name}");
            println!("  {:<28} {:>12} {:>12}", "", "GB/s", "ns/elem");
            println!("  {}", "─".repeat(54));
            for e in entries {
                println!(
                    "  {:<28} {:>9.2} {:>12.2}",
                    e.name,
                    e.gbps(),
                    e.ns_per_elem(),
                );
            }
        }
        println!();
    }
}

/// A handle to the current benchmark group.
pub struct Group<'a> {
    suite: &'a mut Suite,
}

impl Group<'_> {
    /// Time `f` and record the result. Returns `&mut Self` for chaining.
    ///
    /// Automatically calibrates: runs a few pilot iterations to estimate cost,
    /// then picks an iteration count that fits the suite's time budget.
    pub fn bench<T, F: Fn() -> T>(
        &mut self,
        name: &str,
        bytes: usize,
        elements: usize,
        f: F,
    ) -> &mut Self {
        // warmup (small fixed count)
        for _ in 0..10 {
            let _ = black_box(f());
        }

        // pilot: estimate ns per call
        let pilot = 5;
        let pilot_start = Instant::now();
        for _ in 0..pilot {
            let _ = black_box(f());
        }
        let ns_per_call = pilot_start.elapsed().as_nanos() as f64 / pilot as f64;

        // pick iteration count to fill the time budget
        let target_ns = self.suite.target_ms as f64 * 1_000_000.0;
        let n = ((target_ns / ns_per_call) as u32).clamp(50, 10_000);

        // measure
        let mut samples = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let t = Instant::now();
            let _ = black_box(f());
            samples.push(t.elapsed());
        }

        self.suite.groups.last_mut().unwrap().1.push(Entry {
            name: name.into(),
            bytes,
            elements,
            samples,
        });
        self
    }
}


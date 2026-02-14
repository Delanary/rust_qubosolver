"""Lightweight Python bench harness — mirrors the Rust bench::Suite API."""

import time


def measure(f, *args, target_s=0.5):
    """Auto-calibrating benchmark. Returns median seconds per call."""
    for _ in range(10):
        f(*args)
    t0 = time.perf_counter()
    for _ in range(5):
        f(*args)
    ns_per = (time.perf_counter() - t0) / 5
    n = max(50, min(10_000, int(target_s / ns_per)))
    samples = []
    for _ in range(n):
        t = time.perf_counter()
        f(*args)
        samples.append(time.perf_counter() - t)
    samples.sort()
    return samples[len(samples) // 2]


def print_group(name, rows):
    """Print a group of (tag, bytes, elements, median_s) rows."""
    print(f"\n  {name}")
    print(f"  {'':28s} {'GB/s':>12s} {'ns/elem':>12s}")
    print(f"  {'─' * 54}")
    for tag, nbytes, nelems, median_s in rows:
        ns = median_s * 1e9
        gbps = nbytes / ns if ns > 0 else 0
        ns_el = ns / nelems if nelems > 0 else 0
        print(f"  {tag:28s} {gbps:9.2f} {ns_el:12.2f}")


LEVELS = [
    ("L1_8KB", 1024),
    ("L2_256KB", 32768),
    ("L3_2MB", 262144),
    ("RAM_16MB", 2097152),
]

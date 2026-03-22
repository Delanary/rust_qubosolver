"""
Reference benchmark data and visualization for Gset MaxCut comparison.

Sources:
  1. Toshiba SBM — Medium article (Oct 2025) by Yoshiki Matsuda
     "Benchmarking the MAX-CUT problem on the Simulated Bifurcation Machine"
     https://medium.com/toshiba-sbm/benchmarking-the-max-cut-problem-on-the-simulated-bifurcation-machine-e26e1127c0b0
     Hardware: Toshiba SBM (FPGA-based), 10s timeout

  2. Arxiv 2507.22117 — "A comprehensive benchmark of an Ising machine on the Max-Cut problem"
     Table 4: DA (Fujitsu Digital Annealer v2/v3) vs QIS3, 16 Gset instances
     Hardware: DAv2/DAv3 (ASIC), QIS3 (software), ~10s timeout

  3. Arxiv 2510.21105 — "New Best-Known Max-Cut Solution for the G63 Instance"
     G63 record: 27,047 (GPU, 8-24h on NVIDIA RTX A6000)
"""

import numpy as np

TOSHIBA_SBM = {
    # instance: (node, edge, weight, type, target, time_sec, result, diff)
    "G1":  (800,   19176, "+1",    "random",   11624,  0.02, 11624, 0),
    "G2":  (800,   19176, "+1",    "random",   11620,  0.13, 11620, 0),
    "G3":  (800,   19176, "+1",    "random",   11622,  0.09, 11622, 0),
    "G4":  (800,   19176, "+1",    "random",   11646,  0.02, 11646, 0),
    "G5":  (800,   19176, "+1",    "random",   11631,  0.58, 11631, 0),
    "G6":  (800,   19176, "+1,-1", "random",    2178,  0.02,  2178, 0),
    "G7":  (800,   19176, "+1,-1", "random",    2006,  0.02,  2006, 0),
    "G8":  (800,   19176, "+1,-1", "random",    2005,  0.02,  2005, 0),
    "G9":  (800,   19176, "+1,-1", "random",    2054,  0.02,  2054, 0),
    "G10": (800,   19176, "+1,-1", "random",    2000,  0.06,  2000, 0),
    "G11": (800,    1600, "+1,-1", "toroidal",   564,  0.01,   564, 0),
    "G12": (800,    1600, "+1,-1", "toroidal",   556,  0.02,   556, 0),
    "G13": (800,    1600, "+1,-1", "toroidal",   582,  0.02,   582, 0),
    "G14": (800,    4694, "+1",    "planar",    3064, 10.00,  3063, 1),
    "G15": (800,    4661, "+1",    "planar",    3050,  0.06,  3050, 0),
    "G16": (800,    4672, "+1",    "planar",    3052,  0.18,  3052, 0),
    "G17": (800,    4667, "+1",    "planar",    3047,  4.64,  3047, 0),
    "G18": (800,    4694, "+1,-1", "planar",     992,  0.16,   992, 0),
    "G19": (800,    4661, "+1,-1", "planar",     906,  0.02,   906, 0),
    "G20": (800,    4672, "+1,-1", "planar",     941,  0.01,   941, 0),
    "G21": (800,    4667, "+1,-1", "planar",     931,  0.08,   931, 0),
    "G22": (2000,  19990, "+1",    "random",   13359,  0.20, 13359, 0),
    "G23": (2000,  19990, "+1",    "random",   13344,  9.99, 13342, 2),
    "G24": (2000,  19990, "+1",    "random",   13337,  0.07, 13337, 0),
    "G25": (2000,  19990, "+1",    "random",   13340,  0.45, 13340, 0),
    "G26": (2000,  19990, "+1",    "random",   13328,  0.07, 13328, 0),
    "G27": (2000,  19990, "+1,-1", "random",    3341,  0.07,  3341, 0),
    "G28": (2000,  19990, "+1,-1", "random",    3298,  0.20,  3298, 0),
    "G29": (2000,  19990, "+1,-1", "random",    3405,  0.07,  3405, 0),
    "G30": (2000,  19990, "+1,-1", "random",    3413,  0.20,  3413, 0),
    "G31": (2000,  19990, "+1,-1", "random",    3310,  0.79,  3310, 0),
    "G32": (2000,   4000, "+1,-1", "toroidal",  1410,  2.08,  1410, 0),
    "G33": (2000,   4000, "+1,-1", "toroidal",  1382,  9.77,  1382, 0),
    "G34": (2000,   4000, "+1,-1", "toroidal",  1384,  0.78,  1384, 0),
    "G35": (2000,  11778, "+1",    "planar",    7687, 10.00,  7680, 7),
    "G36": (2000,  11766, "+1",    "planar",    7680, 10.01,  7675, 5),
    "G37": (2000,  11785, "+1",    "planar",    7691, 10.00,  7685, 6),
    "G38": (2000,  11779, "+1",    "planar",    7688, 10.00,  7686, 2),
    "G39": (2000,  11778, "+1,-1", "planar",    2408, 10.00,  2407, 1),
    "G40": (2000,  11766, "+1,-1", "planar",    2400,  4.95,  2400, 0),
    "G41": (2000,  11785, "+1,-1", "planar",    2405, 10.00,  2404, 1),
    "G42": (2000,  11779, "+1,-1", "planar",    2481,  9.87,  2475, 6),
    "G43": (1000,   9990, "+1",    "random",    6660,  0.02,  6660, 0),
    "G44": (1000,   9990, "+1",    "random",    6650,  0.02,  6650, 0),
    "G45": (1000,   9990, "+1",    "random",    6654,  0.02,  6654, 0),
    "G46": (1000,   9990, "+1",    "random",    6649,  0.02,  6649, 0),
    "G47": (1000,   9990, "+1",    "random",    6657,  0.02,  6657, 0),
    "G48": (3000,   6000, "+1,-1", "toroidal",  6000,  0.07,  6000, 0),
    "G49": (3000,   6000, "+1,-1", "toroidal",  6000,  0.07,  6000, 0),
    "G50": (3000,   6000, "+1,-1", "planar",    5880,  0.07,  5880, 0),
    "G51": (1000,   5909, "+1",    "planar",    3848,  0.94,  3848, 0),
    "G52": (1000,   5916, "+1",    "planar",    3851,  1.77,  3851, 0),
    "G53": (1000,   5914, "+1",    "planar",    3850, 10.00,  3849, 1),
    "G54": (1000,   5916, "+1",    "planar",    3852, 10.00,  3851, 1),
    "G55": (5000,  12498, "+1",    "random",   10299, 10.00, 10289, 10),
    "G56": (5000,  12498, "+1,-1", "random",    4017,  9.80,  4008, 9),
    "G57": (5000,  10000, "+1,-1", "toroidal",  3494, 10.00,  3480, 14),
    "G58": (5000,  29570, "+1",    "planar",   19293, 10.01, 19257, 36),
    "G59": (5000,  29570, "+1,-1", "planar",    6086, 10.00,  6067, 19),
    "G60": (7000,  17148, "+1",    "random",   14188, 10.00, 14168, 20),
    "G61": (7000,  17148, "+1,-1", "random",    5796, 10.01,  5777, 19),
    "G62": (7000,  14000, "+1,-1", "toroidal",  4870, 10.01,  4844, 26),
    "G63": (7000,  41459, "+1",    "planar",   27045, 10.01, 26986, 59),
    "G64": (7000,  41459, "+1,-1", "planar",    8751,  8.82,  8728, 23),
    "G65": (8000,  16000, "+1,-1", "toroidal",  5562, 10.01,  5532, 30),
    "G66": (9000,  18000, "+1,-1", "toroidal",  6364,  9.01,  6324, 40),
    "G67": (10000, 20000, "+1,-1", "toroidal",  6950, 10.01,  6906, 44),
    "G70": (10000,  9999, "+1",    "random",    9591, 10.00,  9522, 69),
    "G72": (10000, 20000, "+1,-1", "toroidal",  7006, 10.00,  6966, 40),
}

# Field names for TOSHIBA_SBM tuple values
TOSHIBA_FIELDS = ("node", "edge", "weight", "type", "target", "time_sec", "result", "diff")


ARXIV_2507 = {
    # instance: {solver: (cut, time_sec)}
    "G1":  {"QIS3": (11624, None), "DAv2": (11624,  9.864), "DAv3": (11624, 10.995), "limit": 10},
    "G11": {"QIS3": (  564, None), "DAv2": (  564,  9.866), "DAv3": (  564, 10.983), "limit": 10},
    "G14": {"QIS3": ( 3060, None), "DAv2": ( 3064,  9.866), "DAv3": ( 3064, 10.978), "limit": 10},
    "G22": {"QIS3": (13358, None), "DAv2": (13359,  9.901), "DAv3": (13359,  9.725), "limit":  9},
    "G32": {"QIS3": ( 1404, None), "DAv2": ( 1410,  9.910), "DAv3": ( 1410,  9.652), "limit":  8},
    "G35": {"QIS3": ( 7673, None), "DAv2": ( 7686,  9.903), "DAv3": ( 7686,  9.635), "limit":  8},
    "G43": {"QIS3": ( 6660, None), "DAv2": ( 6660,  9.871), "DAv3": ( 6660, 11.041), "limit":  9},
    "G48": {"QIS3": ( 6000, None), "DAv2": ( 6000,  9.838), "DAv3": ( 6000,  8.795), "limit":  8},
    "G51": {"QIS3": ( 3846, None), "DAv2": ( 3848,  9.869), "DAv3": ( 3848, 11.034), "limit":  9},
    "G57": {"QIS3": ( 3466, None), "DAv2": ( 3470,  9.959), "DAv3": ( 3482,  8.737), "limit":  6},
    "G58": {"QIS3": (19216, None), "DAv2": (19262,  9.956), "DAv3": (19263,  8.893), "limit":  8},
    "G62": {"QIS3": ( 4828, None), "DAv2": ( 4838,  9.961), "DAv3": ( 4846, 10.759), "limit":  7},
    "G63": {"QIS3": (26949, None), "DAv2": (27012,  9.942), "DAv3": (27003, 10.873), "limit":  8},
    "G65": {"QIS3": ( 5502, None), "DAv2": ( 5460, 10.139), "DAv3": ( 5534, 12.166), "limit":  8},
    "G66": {"QIS3": ( 6288, None), "DAv2":  None,           "DAv3": ( 6180,  8.772), "limit":  8},
    "G72": {"QIS3": ( 6916, None), "DAv2":  None,           "DAv3": ( 6728,  9.029), "limit":  4},
}


BEST_KNOWN_UPDATED = {
    "G63": 27047,  # arxiv 2510.21105 (GPU, 8-24h)
    "G72": 7008,   # updated from benchmark repos
    "G77": 9940,   # not in Toshiba set
    "G81": 14060,  # not in Toshiba set
}


def get_best_known():
    """Return complete best-known dict, merging Toshiba targets with updates."""
    bk = {name: vals[4] for name, vals in TOSHIBA_SBM.items()}  # target column
    bk.update(BEST_KNOWN_UPDATED)
    return bk


def compare_results(our_results, reference="toshiba"):
    """
    Compare our benchmark results against a reference.

    Parameters
    ----------
    our_results : list of dicts from gset_benchmark()
    reference : "toshiba" or "arxiv"

    Returns
    -------
    list of dicts with comparison columns
    """
    comparisons = []
    for r in our_results:
        name = r["instance"]
        row = {"instance": name, "N": r["node"], "our_cut": r["result"], "our_time": r["time_sec"]}

        if reference == "toshiba" and name in TOSHIBA_SBM:
            ref = TOSHIBA_SBM[name]
            row["ref_cut"] = ref[6]       # result
            row["ref_time"] = ref[5]      # time_sec
            row["target"] = ref[4]
            row["our_diff"] = ref[4] - r["result"]
            row["ref_diff"] = ref[7]      # diff
            row["vs_ref"] = r["result"] - ref[6]  # positive = we beat Toshiba

        elif reference == "arxiv" and name in ARXIV_2507:
            ref = ARXIV_2507[name]
            best_ref = 0
            best_solver = None
            best_time = None
            for solver in ["QIS3", "DAv2", "DAv3"]:
                if solver in ref and ref[solver] is not None:
                    cut, t = ref[solver]
                    if cut > best_ref:
                        best_ref = cut
                        best_solver = solver
                        best_time = t
            row["ref_cut"] = best_ref
            row["ref_solver"] = best_solver
            row["ref_time"] = best_time
            row["vs_ref"] = r["result"] - best_ref

        comparisons.append(row)

    return comparisons


def print_comparison(our_results, reference="toshiba"):
    """Print side-by-side comparison table."""
    comps = compare_results(our_results, reference)

    if reference == "toshiba":
        print(f"{'inst':>4s}  {'N':>5s}  {'target':>6s}  "
              f"{'ours':>6s} {'t_us':>6s}  "
              f"{'tosh':>6s} {'t_th':>6s}  "
              f"{'vs_tosh':>7s}")
        print("-" * 58)
        for c in sorted(comps, key=lambda x: int(x["instance"][1:])):
            vs = c.get("vs_ref")
            vs_str = f"{vs:+d}" if vs is not None else "?"
            ref_cut = c.get("ref_cut", "?")
            ref_time = c.get("ref_time", "?")
            target = c.get("target", "?")
            print(f"{c['instance']:>4s}  {c['N']:>5d}  {target:>6}  "
                  f"{c['our_cut']:>6d} {c['our_time']:>5.1f}s  "
                  f"{ref_cut:>6} {ref_time:>5}s  "
                  f"{vs_str:>7s}")

    elif reference == "arxiv":
        print(f"{'inst':>4s}  {'N':>5s}  "
              f"{'ours':>6s} {'t_us':>6s}  "
              f"{'best_DA':>7s} {'t_DA':>6s} {'solver':>6s}  "
              f"{'vs_DA':>6s}")
        print("-" * 62)
        for c in sorted(comps, key=lambda x: int(x["instance"][1:])):
            if "ref_cut" not in c:
                continue
            vs = c.get("vs_ref")
            vs_str = f"{vs:+d}" if vs is not None else "?"
            ref_time = c.get("ref_time")
            ref_time_str = f"{ref_time:5.1f}" if ref_time is not None else "    ?"
            print(f"{c['instance']:>4s}  {c['N']:>5d}  "
                  f"{c['our_cut']:>6d} {c['our_time']:>5.1f}s  "
                  f"{c['ref_cut']:>7d} {ref_time_str}s {c.get('ref_solver', '?'):>6s}  "
                  f"{vs_str:>6s}")


def _ensure_ax(ax, figsize=(12, 5)):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_cut_comparison(our_results, reference="toshiba", ax=None):
    """Grouped bar chart: our cut vs reference cut per instance."""
    import matplotlib.pyplot as plt

    comps = compare_results(our_results, reference)
    matched = [c for c in comps if "ref_cut" in c]
    matched.sort(key=lambda x: int(x["instance"][1:]))

    if not matched:
        return

    ax = _ensure_ax(ax, figsize=(max(12, len(matched) * 0.5), 5))
    labels = [c["instance"] for c in matched]
    our = [c["our_cut"] for c in matched]
    ref = [c["ref_cut"] for c in matched]
    x = np.arange(len(labels))
    w = 0.35

    colors_our = []
    for c in matched:
        vs = c.get("vs_ref", 0)
        if vs > 0:
            colors_our.append("#2ecc71")  # green — we win
        elif vs < 0:
            colors_our.append("#e74c3c")  # red — we lose
        else:
            colors_our.append("#95a5a6")  # gray — tie

    ax.bar(x - w / 2, our, w, color=colors_our, label="Ours", edgecolor="white")
    ax.bar(x + w / 2, ref, w, color="#3498db", alpha=0.6, label=reference.title(), edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Cut value")
    ax.set_title(f"Cut comparison: Ours vs {reference.title()}")
    ax.legend()
    plt.tight_layout()
    return ax


def plot_time_comparison(our_results, reference="toshiba", ax=None):
    """Scatter plot: our time vs reference time with parity diagonal."""
    import matplotlib.pyplot as plt

    comps = compare_results(our_results, reference)
    matched = [c for c in comps if "ref_time" in c and c["ref_time"] is not None]

    if not matched:
        return

    ax = _ensure_ax(ax, figsize=(7, 7))
    our_t = [c["our_time"] for c in matched]
    ref_t = [c["ref_time"] for c in matched]

    for c, ot, rt in zip(matched, our_t, ref_t):
        vs = c.get("vs_ref", 0)
        color = "#2ecc71" if vs > 0 else "#e74c3c" if vs < 0 else "#95a5a6"
        ax.scatter(ot, rt, c=color, s=40, zorder=3)
        ax.annotate(c["instance"], (ot, rt), fontsize=6, alpha=0.7,
                    xytext=(3, 3), textcoords="offset points")

    lo = min(min(our_t), min(ref_t)) * 0.5
    hi = max(max(our_t), max(ref_t)) * 1.5
    ax.plot([lo, hi], [lo, hi], "--", color="gray", alpha=0.5, label="Parity")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Our time (s)")
    ax.set_ylabel(f"{reference.title()} time (s)")
    ax.set_title(f"Time comparison: Ours vs {reference.title()}")
    ax.legend()
    plt.tight_layout()
    return ax


def plot_speedup(our_results, reference="toshiba", ax=None):
    """Bar chart of ref_time / our_time per instance."""
    import matplotlib.pyplot as plt

    comps = compare_results(our_results, reference)
    matched = [c for c in comps if "ref_time" in c
               and c["ref_time"] is not None and c["our_time"] > 0]
    matched.sort(key=lambda x: int(x["instance"][1:]))

    if not matched:
        return

    ax = _ensure_ax(ax, figsize=(max(12, len(matched) * 0.4), 5))
    labels = [c["instance"] for c in matched]
    speedups = [c["ref_time"] / c["our_time"] for c in matched]
    colors = ["#2ecc71" if s > 1 else "#e74c3c" for s in speedups]

    ax.bar(range(len(labels)), speedups, color=colors, edgecolor="white")
    ax.axhline(1.0, color="gray", ls="--", lw=1, label="Parity")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Speedup (ref_time / our_time)")
    ax.set_yscale("log")
    ax.set_title(f"Speedup vs {reference.title()} (>1 = we are faster)")
    ax.legend()
    plt.tight_layout()
    return ax


def plot_gap_distribution(our_results, ax=None):
    """Histogram of gap to best-known (diff) across all instances."""
    import matplotlib.pyplot as plt

    diffs = [r["diff"] for r in our_results if r.get("diff") is not None]
    if not diffs:
        return

    ax = _ensure_ax(ax, figsize=(8, 4))
    ax.hist(diffs, bins=max(5, min(30, len(set(diffs)))),
            color="steelblue", alpha=0.8, edgecolor="white")
    perfect = sum(1 for d in diffs if d == 0)
    ax.axvline(0, color="green", ls="--", lw=1.5, label=f"Perfect ({perfect}/{len(diffs)})")
    ax.set_xlabel("Gap to best-known")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of gap to best-known target")
    ax.legend()
    plt.tight_layout()
    return ax


def plot_scaling(our_results, ax=None):
    """Log-log scatter of N vs solve time."""
    import matplotlib.pyplot as plt

    data = [(r["node"], r["time_sec"]) for r in our_results if r["time_sec"] > 0]
    if not data:
        return

    ax = _ensure_ax(ax, figsize=(8, 5))
    ns, ts = zip(*data)

    ax.scatter(ns, ts, c="steelblue", s=30, alpha=0.7, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N (nodes)")
    ax.set_ylabel("Time (s)")
    ax.set_title("Solve time vs problem size")

    # Fit scaling exponent
    log_n = np.log(np.array(ns, dtype=float))
    log_t = np.log(np.array(ts, dtype=float))
    coeffs = np.polyfit(log_n, log_t, 1)
    n_fit = np.linspace(min(ns), max(ns), 100)
    t_fit = np.exp(np.polyval(coeffs, np.log(n_fit)))
    ax.plot(n_fit, t_fit, "--", color="orange", alpha=0.7,
            label=f"Fit: T ~ N^{coeffs[0]:.2f}")
    ax.legend()
    plt.tight_layout()
    return ax

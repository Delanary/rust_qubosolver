import time
import numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix, csr_matrix


def read_gset(filename, negate=True):
    """Read a Gset file and return a sparse adjacency matrix.
    Format: first line "N M", then M lines "i j w".
    If negate=True, return J = -W.
    """
    with open(filename, "r") as f:
        lines = f.readlines()

    data = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped[0] in ('c', '%', '#'):
            continue
        data.append(stripped)

    if not data:
        raise ValueError(f"No data found in {filename}")

    header_parts = data[0].split()
    if len(header_parts) == 2:
        n_v = int(header_parts[0])
        n_e = int(header_parts[1])
        edge_start = 1
    else:
        n_v_candidate = int(header_parts[0])
        n_e_candidate = int(header_parts[1])
        if n_e_candidate == len(data) - 1:
            n_v = n_v_candidate
            n_e = n_e_candidate
            edge_start = 1
        else:
            edge_start = 0
            n_e = len(data)
            n_v = None

    edges = []
    for line in data[edge_start:]:
        parts = line.split()
        if len(parts) >= 3:
            edges.append((int(parts[0]), int(parts[1]), int(parts[2])))
        elif len(parts) == 2:
            edges.append((int(parts[0]), int(parts[1]), 1))

    graph = np.array(edges, dtype=int)

    if graph.shape[0] != n_e:
        raise ValueError(
            f"Edge count mismatch: header says {n_e}, found {graph.shape[0]} in {filename}"
        )

    if n_v is None:
        n_v = int(graph[:, :2].max())

    row = np.concatenate([graph[:, 0] - 1, graph[:, 1] - 1])
    col = np.concatenate([graph[:, 1] - 1, graph[:, 0] - 1])
    w   = np.concatenate([graph[:, 2],       graph[:, 2]])

    W = coo_matrix((w, (row, col)), shape=(n_v, n_v), dtype=float)

    if negate:
        return -W.tocsr()
    return W.tocsr()


def maxcut_value(J, x):
    """Compute MaxCut value from spins x in {-1, +1}^N.
    J = -W (negative weight matrix).
    """
    if x.ndim == 2 and x.shape[1] == 1:
        s = np.sign(x)
    else:
        s = np.sign(x).reshape(-1, 1)

    Js = J.dot(s)
    cut = 0.25 * np.sum(Js * s) - 0.25 * J.sum()
    return float(cut)


GSET_BEST_KNOWN = {
    "G1": 11624, "G2": 11620, "G3": 11622, "G4": 11646, "G5": 11631,
    "G6": 2178, "G7": 2006, "G8": 2005, "G9": 2054, "G10": 2000,
    "G11": 564, "G12": 556, "G13": 582,
    "G14": 3064, "G15": 3050, "G16": 3052, "G17": 3047,
    "G18": 992, "G19": 906, "G20": 941, "G21": 931,
    "G22": 13359, "G23": 13344, "G24": 13337, "G25": 13340, "G26": 13328,
    "G27": 3341, "G28": 3298, "G29": 3405, "G30": 3413, "G31": 3310,
    "G32": 1410, "G33": 1382, "G34": 1384,
    "G35": 7687, "G36": 7680, "G37": 7691, "G38": 7688,
    "G39": 2408, "G40": 2400, "G41": 2405, "G42": 2481,
    "G43": 6660, "G44": 6650, "G45": 6654, "G46": 6649, "G47": 6657,
    "G48": 6000, "G49": 6000, "G50": 5880,
    "G51": 3848, "G52": 3851, "G53": 3850, "G54": 3852,
    "G55": 10299, "G56": 4017, "G57": 3494,
    "G58": 19293, "G59": 6086,
    "G60": 14188, "G61": 5796, "G62": 4870,
    "G63": 27047, "G64": 8751,
    "G65": 5562,
    "G66": 6364,
    "G67": 6950, "G70": 9591, "G72": 7008,
    "G77": 9940,
    "G81": 14060,
}


def make_heterogeneous_tasks(n_cores=6, sec_per_1k=None, timeout=10.0):
    """Build per-core task arrays for sb_solve_heterogeneous.

    All cores start with the same short initial n_iter. Rust's per-core
    adaptive logic independently discovers the right n_iter through
    the improvement/plateau feedback loop.
    """
    if sec_per_1k is None or sec_per_1k <= 0:
        sec_per_1k = 1e-4

    init_iters = max(1000, int(1000 * 0.05 / sec_per_1k))
    INF_RESTARTS = 2**63 - 1

    task_n_iters = []
    task_seeds = []
    task_restarts = []

    for i in range(n_cores):
        task_n_iters.append(init_iters)
        task_seeds.append(i * 1_000_000)
        task_restarts.append(INF_RESTARTS)

    return (
        np.array(task_n_iters, dtype=np.uint64),
        np.array(task_seeds, dtype=np.uint64),
        np.array(task_restarts, dtype=np.uint64),
    )


def gset_benchmark(
    gset_dir,
    instances=None,
    *,
    variant="DSB",
    timeout=10.0,
    n_threads=0,
    dt=0.5,
    local_search=10,
    verbose=1,
):
    """Run MaxCut benchmark on Gset instances using heterogeneous per-core strategies."""
    from ._core import sb_solve_sparse, sb_solve_heterogeneous

    gset_dir = Path(gset_dir)
    target = GSET_BEST_KNOWN

    if instances is None:
        paths = sorted(gset_dir.glob("G*.txt"),
                       key=lambda p: int(p.stem[1:]))
    else:
        paths = [gset_dir / f"{name}.txt" for name in instances]

    results = []

    if verbose >= 1:
        print(f"{'instance':>8s}  {'node':>6s}  {'edge':>6s}  {'weight':>8s}  "
              f"{'target':>7s}  {'time[s]':>8s}  {'result':>7s}  {'diff':>5s}  "
              f"{'best':>7s}")
        print("-" * 75)

    for inst_path in paths:
        name = inst_path.stem

        J = read_gset(inst_path)
        n = J.shape[0]
        n_edges = J.nnz // 2

        original_w = -J.data
        unique_abs = sorted(set(int(abs(w)) for w in original_w))
        has_neg = bool(np.any(original_w < 0))
        wt_str = ",".join(str(w) for w in unique_abs)
        weight_type = f"+{wt_str},-{wt_str}" if has_neg else f"+{wt_str}"

        jmax = np.abs(J).max()
        J_normed = J / jmax if jmax > 0 else J
        J_csr = csr_matrix(J_normed)

        indptr_i = J_csr.indptr.astype(np.int32)
        indices_i = J_csr.indices.astype(np.int32)
        data_i = J_csr.data.astype(np.float64)
        h_i = np.zeros(n, dtype=np.float64)

        j2_sum = J_normed.power(2).sum()
        xi = 0.5 * np.sqrt(n - 1) / np.sqrt(j2_sum) if j2_sum > 0 else 1.0

        inst_target = target.get(name, None)

        # Calibration probe
        cal_seeds = np.array([0], dtype=np.uint64)
        t0 = time.perf_counter()
        sb_solve_sparse(
            indptr_i, indices_i, data_i, h_i, n,
            variant=variant, n_iter=1000, dt=dt,
            seeds=cal_seeds, xi=xi, n_threads=n_threads,
        )
        sec_per_1k = time.perf_counter() - t0

        n_cores = n_threads if n_threads > 0 else _detect_n_cores()
        task_n_iters, task_seeds, task_restarts = make_heterogeneous_tasks(
            n_cores=n_cores,
            sec_per_1k=sec_per_1k,
            timeout=timeout,
        )

        j_sum = float(J.sum())
        jmax_f = float(jmax)

        # Convert MaxCut target to Ising energy target
        if inst_target is not None:
            target_energy = -(4.0 * inst_target + j_sum) / jmax_f
        else:
            target_energy = float('nan')

        best_energy, best_spins, total_seeds, elapsed = sb_solve_heterogeneous(
            indptr_i, indices_i, data_i, h_i, n,
            variant=variant, dt=dt,
            task_n_iters=task_n_iters,
            task_seeds=task_seeds,
            task_restarts=task_restarts,
            timeout_secs=timeout,
            xi=xi,
            local_search=local_search,
            n_threads=n_threads,
            target_energy=target_energy,
            verbose=(verbose >= 2),
        )

        best_cut = int(round(-0.25 * jmax_f * best_energy - 0.25 * j_sum))
        diff = (inst_target - best_cut) if inst_target is not None else None

        result = {
            "instance": name,
            "node": n,
            "edge": n_edges,
            "weight_type": weight_type,
            "target": inst_target,
            "time_sec": elapsed,
            "result": best_cut,
            "diff": diff,
            "seeds_total": total_seeds,
        }
        results.append(result)

        if verbose >= 1:
            diff_str = str(diff) if diff is not None else "?"
            tgt_str = str(inst_target) if inst_target is not None else "?"
            print(f"{name:>8s}  {n:>6d}  {n_edges:>6d}  {weight_type:>8s}  "
                  f"{tgt_str:>7s}  {elapsed:>8.2f}  {best_cut:>7d}  {diff_str:>5s}  "
                  f"  1/{total_seeds:<3d}")

    return results


def _detect_n_cores():
    """Detect number of P-cores (macOS) or total CPUs."""
    import os
    try:
        import subprocess
        result = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.logicalcpu"],
            capture_output=True, text=True, timeout=2,
        )
        if result.returncode == 0:
            return int(result.stdout.strip())
    except Exception:
        pass
    return os.cpu_count() or 6


def print_gset_results(results):
    """Print benchmark results in table format."""
    print(f"{'instance':>8s}  {'node':>6s}  {'edge':>6s}  {'weight':>8s}  "
          f"{'target':>7s}  {'time[s]':>8s}  {'result':>7s}  {'diff':>5s}")
    print("-" * 65)
    for r in results:
        diff_str = str(r["diff"]) if r["diff"] is not None else "?"
        tgt_str = str(r["target"]) if r["target"] is not None else "?"
        print(f"{r['instance']:>8s}  {r['node']:>6d}  {r['edge']:>6d}  "
              f"{r['weight_type']:>8s}  {tgt_str:>7s}  {r['time_sec']:>8.2f}  "
              f"{r['result']:>7d}  {diff_str:>5s}")

import time
import numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix, csr_matrix, issparse


# -----------------------------
# 1. Чтение графов в формате Gset
# -----------------------------
def read_gset(filename, negate=True):
    """
    Прочитать файл из набора Gset и вернуть разреженную матрицу смежности.

    Формат Gset:
      первая строка:  N  M  [optional fields...]   (число вершин и рёбер)
      далее M строк:  i  j  w  (рёбра и их веса)

    Некоторые файлы имеют комментарии (строки начинающиеся с 'c' или '%')
    или дополнительные поля в заголовке. Парсер обрабатывает все варианты.

    Если negate=True, возвращаем матрицу J = -W
    """
    with open(filename, "r") as f:
        lines = f.readlines()

    # Skip blank lines and comments (lines starting with c, %, #)
    data = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped[0] in ('c', '%', '#'):
            continue
        data.append(stripped)

    if not data:
        raise ValueError(f"No data found in {filename}")

    # Detect header vs headerless format.
    # Standard Gset header: "N M" (2 tokens).
    # Some files have extra fields: "N M ..." (3+ tokens).
    # Headerless files (e.g. G14) start directly with edges: "i j w".
    header_parts = data[0].split()
    if len(header_parts) == 2:
        # Unambiguous header: N M
        n_v = int(header_parts[0])
        n_e = int(header_parts[1])
        edge_start = 1
    else:
        # 3+ tokens: try as header, fall back to headerless
        n_v_candidate = int(header_parts[0])
        n_e_candidate = int(header_parts[1])
        if n_e_candidate == len(data) - 1:
            # Remaining lines match declared edge count → valid header
            n_v = n_v_candidate
            n_e = n_e_candidate
            edge_start = 1
        else:
            # Headerless: all lines are edges, infer N from max vertex index
            edge_start = 0
            n_e = len(data)
            n_v = None  # inferred below

    # Parse edge lines: i j w
    edges = []
    for line in data[edge_start:]:
        parts = line.split()
        if len(parts) >= 3:
            edges.append((int(parts[0]), int(parts[1]), int(parts[2])))
        elif len(parts) == 2:
            # Some files omit weights (default to 1)
            edges.append((int(parts[0]), int(parts[1]), 1))

    graph = np.array(edges, dtype=int)

    if graph.shape[0] != n_e:
        raise ValueError(
            f"Edge count mismatch: header says {n_e}, found {graph.shape[0]} in {filename}"
        )

    # Infer N from max vertex index for headerless files
    if n_v is None:
        n_v = int(graph[:, :2].max())

    # строим симметричную разреженную матрицу
    row = np.concatenate([graph[:, 0] - 1, graph[:, 1] - 1])
    col = np.concatenate([graph[:, 1] - 1, graph[:, 0] - 1])
    w   = np.concatenate([graph[:, 2],       graph[:, 2]])

    W = coo_matrix((w, (row, col)), shape=(n_v, n_v), dtype=float)

    if negate:
        return -W.tocsr()
    return W.tocsr()


# -----------------------------
# 2. Вычисление значения Max-Cut по спинам
# -----------------------------
def maxcut_value(J, x):
    """
    Посчитать значение разреза по дискретным спинам x ∈ {-1, +1}^N.

    Здесь предполагается J = -W (отрицательная матрица весов).
    Формула взята из QAIA.calc_cut:
        cut = 0.25 * sum(J s * s) - 0.25 * sum(J)
    где s = sign(x).

    J — разреженная матрица, поэтому используем J.dot(s).
    """
    if x.ndim == 2 and x.shape[1] == 1:
        s = np.sign(x)
    else:
        s = np.sign(x).reshape(-1, 1)

    Js = J.dot(s)
    cut = 0.25 * np.sum(Js * s) - 0.25 * J.sum()
    return float(cut)


# -----------------------------
# 2b. Best-known MaxCut values for Gset instances (from literature)
# -----------------------------
GSET_BEST_KNOWN = {
    # N=800, random, +1 weight
    "G1": 11624, "G2": 11620, "G3": 11622, "G4": 11646, "G5": 11631,
    # N=800, random, +1/-1 weight
    "G6": 2178, "G7": 2006, "G8": 2005, "G9": 2054, "G10": 2000,
    # N=800, toroidal
    "G11": 564, "G12": 556, "G13": 582,
    # N=800, planar
    "G14": 3064, "G15": 3050, "G16": 3052, "G17": 3047,
    # N=800, planar, +1/-1
    "G18": 992, "G19": 906, "G20": 941, "G21": 931,
    # N=2000, random, +1
    "G22": 13359, "G23": 13344, "G24": 13337, "G25": 13340, "G26": 13328,
    # N=2000, random, +1/-1
    "G27": 3341, "G28": 3298, "G29": 3405, "G30": 3413, "G31": 3310,
    # N=2000, toroidal
    "G32": 1410, "G33": 1382, "G34": 1384,
    # N=2000, planar
    "G35": 7687, "G36": 7680, "G37": 7691, "G38": 7688,
    # N=2000, planar, +1/-1
    "G39": 2408, "G40": 2400, "G41": 2405, "G42": 2481,
    # N=1000, random, +1
    "G43": 6660, "G44": 6650, "G45": 6654, "G46": 6649, "G47": 6657,
    # N=3000, toroidal/planar
    "G48": 6000, "G49": 6000, "G50": 5880,
    # N=1000, random/toroidal/planar
    "G51": 3848, "G52": 3851, "G53": 3850, "G54": 3852,
    # N=5000
    "G55": 10299, "G56": 4017, "G57": 3494,
    "G58": 19293, "G59": 6086,
    # N=7000
    "G60": 14188, "G61": 5796, "G62": 4870,
    "G63": 27047, "G64": 8751,
    # N=8000
    "G65": 5562,
    # N=9000
    "G66": 6364,
    # N=10000
    "G67": 6950, "G70": 9591, "G72": 7008,
    # N=14000
    "G77": 9940,
    # N=20000
    "G81": 14060,
}


# -----------------------------
# 2c. Gset benchmark runner (Toshiba-style interface)
# -----------------------------
def gset_benchmark(
    gset_dir,
    instances=None,
    *,
    variant="DSB",
    steps=0,
    loops=0,
    timeout=10.0,
    target=None,
    seeds_per_loop=6,
    loop_time=None,
    dt=0.5,
    local_search=10,
    verbose=True,
):
    """
    Run MaxCut benchmark on Gset instances with Toshiba-style parameters.

    Parameters
    ----------
    gset_dir : path to directory containing G*.txt files
    instances : list of instance names (e.g. ["G1", "G14"]); None = all found
    variant : "BSB" or "DSB"
    steps : iterations per solver call; 0 = auto-calibrate
    loops : max number of solver calls per instance; 0 = auto (fill timeout)
    timeout : wall-clock seconds per instance
    target : dict {name: best_known_cut}; None = use GSET_BEST_KNOWN
    seeds_per_loop : number of random seeds per solver call
    loop_time : target wall-clock seconds per loop; None = timeout/2 (deep runs)
    dt : integration timestep
    local_search : max passes of greedy 1-opt after each SB solve; 0 = disabled
    verbose : print progress table

    Returns
    -------
    list of dicts with keys: instance, node, edge, weight_type, target,
                             time_sec, result, diff
    """
    from ._core import sb_solve_sparse

    gset_dir = Path(gset_dir)
    if target is None:
        target = GSET_BEST_KNOWN

    if instances is None:
        paths = sorted(gset_dir.glob("G*.txt"),
                       key=lambda p: int(p.stem[1:]))
    else:
        paths = [gset_dir / f"{name}.txt" for name in instances]

    results = []

    if verbose:
        print(f"{'instance':>8s}  {'node':>6s}  {'edge':>6s}  {'weight':>8s}  "
              f"{'target':>7s}  {'time[s]':>8s}  {'result':>7s}  {'diff':>5s}  "
              f"{'best':>7s}")
        print("-" * 75)

    for inst_path in paths:
        name = inst_path.stem

        J = read_gset(inst_path)
        n = J.shape[0]
        n_edges = J.nnz // 2

        # Determine weight type from original weights (J = -W, so W = -J.data)
        original_w = -J.data
        unique_abs = sorted(set(int(abs(w)) for w in original_w))
        has_neg = bool(np.any(original_w < 0))
        wt_str = ",".join(str(w) for w in unique_abs)
        weight_type = f"+{wt_str},-{wt_str}" if has_neg else f"+{wt_str}"

        # Normalize: J / jmax = -W / max(|W|) — correct sign for Rust solver
        jmax = np.abs(J).max()
        J_normed = J / jmax if jmax > 0 else J
        J_csr = csr_matrix(J_normed)

        indptr_i = J_csr.indptr.astype(np.int32)
        indices_i = J_csr.indices.astype(np.int32)
        data_i = J_csr.data.astype(np.float64)
        h_i = np.zeros(n, dtype=np.float64)

        # Pre-compute xi from sparse data (avoids N*N dense allocation in Rust)
        j2_sum = J_normed.power(2).sum()
        xi = 0.5 * np.sqrt(n - 1) / np.sqrt(j2_sum) if j2_sum > 0 else 1.0

        inst_target = target.get(name, None)

        # Auto-calibrate steps: run a probe with actual seeds_per_loop to
        # measure real per-loop wall-clock (accounts for rayon parallelism).
        # loop_time controls how long each batch of seeds runs:
        #   None (default) = timeout/2 — just 2 restarts, maximum depth per seed
        #   0.5  = short loops, many restarts (more breadth)
        #   5.0  = long loops, few restarts (more depth)
        effective_steps = steps
        if effective_steps == 0:
            cal_seeds = np.arange(seeds_per_loop, dtype=np.uint64)
            t0 = time.perf_counter()
            sb_solve_sparse(
                indptr_i, indices_i, data_i, h_i, n,
                variant=variant, n_iter=1000, dt=dt,
                seeds=cal_seeds, xi=xi,
            )
            t_loop_probe = time.perf_counter() - t0
            target_loop = loop_time if loop_time is not None else timeout / 2
            target_loop = min(target_loop, timeout)
            effective_steps = max(1000, int(1000 * target_loop / max(t_loop_probe, 1e-6)))
            effective_steps = min(effective_steps, 5_000_000)

        # Main benchmark loop — run until timeout
        t_start = time.perf_counter()
        best_cut = 0
        seed_offset = 0
        max_loops = loops if loops > 0 else 100_000
        all_cuts = []  # track every seed's cut value

        for loop_idx in range(max_loops):
            elapsed = time.perf_counter() - t_start
            if loop_idx > 0 and elapsed >= timeout:
                break

            seeds = np.arange(
                seed_offset, seed_offset + seeds_per_loop, dtype=np.uint64
            )

            spins, _ = sb_solve_sparse(
                indptr_i, indices_i, data_i, h_i, n,
                variant=variant, n_iter=effective_steps, dt=dt,
                seeds=seeds, xi=xi, local_search=local_search,
            )

            for i in range(seeds_per_loop):
                cut = round(maxcut_value(J, spins[i].reshape(-1, 1)))
                all_cuts.append(cut)
                best_cut = max(best_cut, cut)

            if inst_target is not None and best_cut >= inst_target:
                break

            seed_offset += seeds_per_loop

        elapsed = time.perf_counter() - t_start
        diff = (inst_target - best_cut) if inst_target is not None else None
        n_best = sum(1 for c in all_cuts if c == best_cut)

        result = {
            "instance": name,
            "node": n,
            "edge": n_edges,
            "weight_type": weight_type,
            "target": inst_target,
            "time_sec": elapsed,
            "result": best_cut,
            "diff": diff,
            "seeds_total": len(all_cuts),
            "seeds_at_best": n_best,
            "all_cuts": all_cuts,
        }
        results.append(result)

        if verbose:
            diff_str = str(diff) if diff is not None else "?"
            tgt_str = str(inst_target) if inst_target is not None else "?"
            print(f"{name:>8s}  {n:>6d}  {n_edges:>6d}  {weight_type:>8s}  "
                  f"{tgt_str:>7s}  {elapsed:>8.2f}  {best_cut:>7d}  {diff_str:>5s}  "
                  f"{n_best:>3d}/{len(all_cuts):<3d}")

    return results


def print_gset_results(results):
    """Print benchmark results in Toshiba-style table format."""
    print(f"{'instance':>8s}  {'node':>6s}  {'edge':>6s}  {'weight':>8s}  "
          f"{'target':>7s}  {'time[s]':>8s}  {'result':>7s}  {'diff':>5s}")
    print("-" * 65)
    for r in results:
        diff_str = str(r["diff"]) if r["diff"] is not None else "?"
        tgt_str = str(r["target"]) if r["target"] is not None else "?"
        print(f"{r['instance']:>8s}  {r['node']:>6d}  {r['edge']:>6d}  "
              f"{r['weight_type']:>8s}  {tgt_str:>7s}  {r['time_sec']:>8.2f}  "
              f"{r['result']:>7d}  {diff_str:>5s}")


# -----------------------------
# 3. Базовый класс Simulated Bifurcation
# -----------------------------
class SBBase:
    """
    Базовый класс для всех вариантов Simulated Bifurcation (BSB, DSB).

    Здесь:
    - храним матрицу J
    - инициализируем x и y
    - задаём общий цикл по итерациям
    """

    def __init__(self, J, h=None, n_iter=1000, dt=1.0, xi=None, seed=None):
        """
        Параметры:
        J      : разреженная (или плотная) матрица связей (N x N), обычно J = -W
        h      : вектор смещения (bias) длины N; если None, используется нулевой вектор
        n_iter : число итераций
        dt     : шаг интегрирования
        xi     : коэффициент перед матрицей J (если None, ставим стандартное значение из QAIA)
        seed   : сид для генератора случайных чисел
        """
        if seed is not None:
            np.random.seed(seed)

        # Store J: use dense array when beneficial, sparse otherwise.
        # Dense mat-vec uses BLAS and is much faster for fully-connected matrices
        # (portfolio QUBO), while sparse is better for large graphs (Gset N=20000).
        if issparse(J):
            N = J.shape[0]
            density = J.nnz / (N * N) if N > 0 else 0
            if density > 0.5 or N <= 512:
                self.J = np.asarray(J.toarray(), dtype=float)
                self._J_sparse = False
            else:
                self.J = csr_matrix(J, dtype=float)
                self._J_sparse = True
        else:
            self.J = np.asarray(J, dtype=float)
            self._J_sparse = False

        self.N = self.J.shape[0]
        self.n_iter = n_iter
        self.dt = float(dt)

        # параметр "детюнинг" delta и линейный рост накачки p(t)
        self.delta = 1.0
        self.p = np.linspace(0.0, 1.0, self.n_iter)

        # вектор смещения (bias): h_i * s_i в гамильтониане Изинга
        if h is not None:
            self.h = np.asarray(h, dtype=float).reshape(self.N, 1)
        else:
            self.h = np.zeros((self.N, 1))

        # коэффициент xi (масштаб взаимодействия)
        if xi is None:
            # Стандартная формула из QAIA: xi = 0.5 * sqrt(N-1) / ||J||_F
            # Только по J, без h — bias нормализуется отдельно задачей
            if self._J_sparse:
                j2_sum = self.J.power(2).sum()
            else:
                j2_sum = np.sum(self.J ** 2)
            self.xi = 0.5 * np.sqrt(self.N - 1) / np.sqrt(j2_sum) if j2_sum > 0 else 1.0
        else:
            self.xi = float(xi)

        # Pre-compute dt * xi and dt * delta to avoid repeated multiplication
        self._dt_xi = self.dt * self.xi
        self._dt_delta = self.dt * self.delta

        # начальные условия для x и y (маленькие случайные значения)
        self.x = 0.02 * (np.random.rand(self.N, 1) - 0.5)
        self.y = 0.02 * (np.random.rand(self.N, 1) - 0.5)

    def run(self, record_trajectory=False):
        """
        Основной цикл.
        Если record_trajectory=True, возвращаем массив траекторий x[t, i].
        """
        if record_trajectory:
            traj = np.zeros((self.n_iter + 1, self.N))
            traj[0, :] = self.x[:, 0]

        for t in range(self.n_iter):
            self.update_step(t)
            if record_trajectory:
                traj[t + 1, :] = self.x[:, 0]

        if record_trajectory:
            return traj

    def update_step(self, t):
        """
        Один шаг по времени.
        В базовом классе не реализован, каждая конкретная схема (BSB/DSB)
        реализует его по-своему.
        """
        raise NotImplementedError("Нужно переопределить update_step в подклассе.")


# -----------------------------
# 5. Ballistic SB (BSB)
# -----------------------------
class BSB(SBBase):
    """
    Ballistic Simulated Bifurcation.

    Отличие от ASB:
    - Нет кубической нелинейности.
    - Вводится «жёсткое насыщение» |x_i| <= 1: при превышении клипуем x_i и обнуляем y_i.
    """

    def update_step(self, t):
        """
        Один шаг по времени для BSB (модифицированный симплектический Эйлер).

        y_{t+1} = y_t + dt * [ - (delta - p_t) * x_t + xi * (J x_t - h) ]
        x_{t+1} = x_t + dt * delta * y_{t+1}

        затем:
        если |x_i| > 1, то
            x_i = sign(x_i)
            y_i = 0
        """
        x = self.x
        y = self.y

        # Fused momentum update: Jx = J @ x, then in-place accumulate
        if self._J_sparse:
            Jx = self.J.dot(x)
        else:
            Jx = self.J @ x
        Jx -= self.h
        Jx *= self._dt_xi
        Jx -= (self.dt * (self.delta - self.p[t])) * x
        y += Jx

        # Position update: x += dt * delta * y
        x += self._dt_delta * y

        # Saturation: clip |x| <= 1, zero y where clipped
        mask = np.abs(x) > 1.0
        if mask.any():
            x[mask] = np.sign(x[mask])
            y[mask] = 0.0


# -----------------------------
# 6. Discrete SB (DSB)
# -----------------------------
class DSB(SBBase):
    """
    Discrete Simulated Bifurcation.

    Отличие от BSB:
    - В J.dot() подаём уже дискретизированные спины sign(x).
    """

    def update_step(self, t):
        """
        Один шаг по времени для DSB.

        Здесь в силу знака x мы постепенно приближаемся к ±1.
        y_{t+1} = y_t + dt * [ - (delta - p_t) * x_t + xi * (J sign(x_t) - h) ]
        x_{t+1} = x_t + dt * delta * y_{t+1}

        далее, как и в BSB, делаем насыщение:
            если |x_i| > 1, то x_i = sign(x_i), y_i = 0.
        """
        x = self.x
        y = self.y
        sign_x = np.sign(x)

        # Fused momentum update
        if self._J_sparse:
            Js = self.J.dot(sign_x)
        else:
            Js = self.J @ sign_x
        Js -= self.h
        Js *= self._dt_xi
        Js -= (self.dt * (self.delta - self.p[t])) * x
        y += Js

        # Position update
        x += self._dt_delta * y

        # Saturation
        mask = np.abs(x) > 1.0
        if mask.any():
            x[mask] = np.sign(x[mask])
            y[mask] = 0.0



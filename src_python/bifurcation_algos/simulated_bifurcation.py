import numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix, csr_matrix, issparse
import matplotlib.pyplot as plt


# -----------------------------
# 1. Чтение графов в формате Gset
# -----------------------------
def read_gset(filename, negate=True):
    """
    Прочитать файл из набора Gset и вернуть разреженную матрицу смежности.

    Формат Gset:
      первая строка:  N  M   (число вершин и рёбер)
      далее M строк:  i  j  w  (рёбра и их веса)

    Если negate=True, возвращаем матрицу J = -W
    """
    with open(filename, "r") as f:
        data = f.readlines()

    n_v, n_e = (int(x) for x in data[0].split())
    # каждая строка: i j w
    graph = np.array([[int(v) for v in line.split()] for line in data[1:]], dtype=int)

    if n_e != graph.shape[0]:
        raise ValueError(f"Число рёбер в шапке ({n_e}) не совпадает с числом строк ({graph.shape[0]})")

    # строим симметричную разреженную матрицу
    row = np.concatenate([graph[:, 0] - 1, graph[:, 1] - 1])
    col = np.concatenate([graph[:, 1] - 1, graph[:, 0] - 1])
    w   = np.concatenate([graph[:, 2],       graph[:, 2]])

    W = coo_matrix((w, (row, col)), shape=(n_v, n_v), dtype=float)

    if negate:
        # J = -W, как в их коде; с этим J ниже работает формула для cut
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


# -----------------------------
# 7. Примеры использования
# -----------------------------
def example_gset():
    """
    Пример: решаем один из графов Gset (нужно положить файл в папку Gset_num или любую другую).
    Путь можно поменять под свою структуру каталогов.
    """
    path = Path("Gset_num/G55.txt")   # пример, как было у вас; поменяйте при необходимости
    J = read_gset(path)               # J = -W, разреженная матрица N x N
    N = J.shape[0]

    # Для воспроизводимости можно задать seed
    solver = DSB(J, n_iter=100000, dt=0.5, seed=44)
    traj = solver.run(record_trajectory=True)

    # дискретизуем решение
    x_final = np.sign(solver.x)
    cut = maxcut_value(J, x_final)
    print("Gset example (DSB)")
    print("  N =", N)
    print("  Max-Cut value (по найденному решению) =", cut)

    # По желанию: рисуем динамику для нескольких вершин
    plt.figure()
    for i in range(min(N, 10)):
        plt.plot(traj[:, i], label=f"x_{i}")
    plt.xlabel("iteration")
    plt.ylabel("x_i")
    plt.title("DSB dynamics on Gset instance")
    plt.legend()
    plt.show()


def example_gset2():
    """
    Пример: решаем один из графов Gset (нужно положить файл в папку Gset_num или любую другую).
    Путь можно поменять под свою структуру каталогов.
    """
    path = Path("Gset_num/G55.txt")   # пример, как было у вас; поменяйте при необходимости
    J = read_gset(path)               # J = -W, разреженная матрица N x N
    N = J.shape[0]

    # Для воспроизводимости можно задать seed
    solver = BSB(J, n_iter=100000, dt=0.5, seed=44)
    traj = solver.run(record_trajectory=True)

    # дискретизуем решение
    x_final = np.sign(solver.x)
    cut = maxcut_value(J, x_final)
    print("Gset example (DSB)")
    print("  N =", N)
    print("  Max-Cut value (по найденному решению) =", cut)

    # По желанию: рисуем динамику для нескольких вершин
    plt.figure()
    for i in range(min(N, 10)):
        plt.plot(traj[:, i], label=f"x_{i}")
    plt.xlabel("iteration")
    plt.ylabel("x_i")
    plt.title("BSB dynamics on Gset instance")
    plt.legend()
    plt.show()


def example_random_10():
    """
    Пример: случайный Max-Cut на 10 вершинах.
    Здесь удобно ещё и нарисовать динамику всех x_i.
    """
    N = 10
    rng = np.random.default_rng(0)

    # Генерируем случайную симметричную матрицу весов W (без петель)
    W_upper = rng.integers(1, 10, size=(N, N))
    mask = rng.random((N, N)) < 0.5           # вероятность ребра 0.5
    W = np.triu(W_upper * mask, 1)
    W = W + W.T                               # симметризация
    J = -coo_matrix(W).tocsr()                # как и в Gset: J = -W

    print("Random 10-node graph:")
    print("Weights matrix W:")
    print(W)

    # --- запускаем три разных варианта SB ---
    n_iter = 100

    bsb = BSB(J, n_iter=n_iter, dt=0.1, seed=1)
    traj_bsb = bsb.run(record_trajectory=True)
    x_bsb = np.sign(bsb.x)
    cut_bsb = maxcut_value(J, x_bsb)

    dsb = DSB(J, n_iter=n_iter, dt=0.1, seed=1)
    traj_dsb = dsb.run(record_trajectory=True)
    x_dsb = np.sign(dsb.x)
    cut_dsb = maxcut_value(J, x_dsb)

    print("\nCut values on random 10-node graph:")
    print("  BSB:", cut_bsb)
    print("  DSB:", cut_dsb)

    # --- рисуем динамику x_i для DSB как пример ---
    plt.figure(figsize=(8, 4))
    for i in range(N):
        plt.plot(traj_dsb[:, i], alpha=0.8, label=f"x_{i}")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Iteration")
    plt.ylabel("x_i")
    plt.title("DSB: динамика x_i для случайного графа (N=10)")
    plt.legend(loc="upper right", ncol=2, fontsize=8)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Пример с Gset (если у вас есть файл G55.txt в указанной папке)
    # example_gset()

    # Пример со случайным графом на 10 вершинах
    example_random_10()

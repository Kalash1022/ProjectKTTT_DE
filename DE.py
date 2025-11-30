import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# 1. Bài toán thiết kế thùng carton 1 lít
# =========================================================

def box_surface_area(x):
    """
    x = [L, W] (cm)
    Thể tích: L * W * H = 1000 cm^3  =>  H = 1000 / (L * W)
    Hàm mục tiêu: S = 2(LW + LH + WH)  -> cần MIN
    """
    L, W = x
    if L <= 0 or W <= 0:
        return 1e30
    H = 1000.0 / (L * W)
    S = 2.0 * (L * W + L * H + W * H)
    return S


# =========================================================
# 2. Các hàm tiện ích chung
# =========================================================

def ensure_bounds(vec, bounds):
    """Giữ vec trong đoạn [lower, upper] từng chiều."""
    return np.clip(vec, [b[0] for b in bounds], [b[1] for b in bounds])


def binomial_crossover(x, v, CR):
    """Crossover kiểu binomial (DE */bin)."""
    D = len(x)
    j_rand = np.random.randint(D)
    u = np.empty(D)
    for j in range(D):
        if np.random.rand() < CR or j == j_rand:
            u[j] = v[j]
        else:
            u[j] = x[j]
    return u


# =========================================================
# 3. Các biến thể DE cơ bản
#    - DE/rand/1/bin
#    - DE/best/1/bin
#    - DE/current-to-best/1
#    - DE/rand/2/bin
# =========================================================

def mutation_basic(pop, i, F, variant, best_idx=None):
    """
    Sinh vector đột biến cho cá thể i.
    variant:
        'rand1'          : DE/rand/1
        'best1'          : DE/best/1
        'current_to_best': DE/current-to-best/1
        'rand2'          : DE/rand/2
    """
    NP, D = pop.shape
    idxs = list(range(NP))
    idxs.remove(i)

    if variant == 'rand1':
        r1, r2, r3 = np.random.choice(idxs, 3, replace=False)
        v = pop[r1] + F * (pop[r2] - pop[r3])

    elif variant == 'best1':
        assert best_idx is not None
        r1, r2 = np.random.choice(idxs, 2, replace=False)
        best = pop[best_idx]
        v = best + F * (pop[r1] - pop[r2])

    elif variant == 'current_to_best':
        assert best_idx is not None
        r1, r2 = np.random.choice(idxs, 2, replace=False)
        best = pop[best_idx]
        x_i = pop[i]
        v = x_i + F * (best - x_i) + F * (pop[r1] - pop[r2])

    elif variant == 'rand2':
        r1, r2, r3, r4, r5 = np.random.choice(idxs, 5, replace=False)
        v = pop[r1] + F * (pop[r2] - pop[r3]) + F * (pop[r4] - pop[r5])

    else:
        raise ValueError(f"Unknown variant: {variant}")

    return v


def de_basic(func, bounds, variant='rand1', pop_size=30,
             F=0.8, CR=0.9, max_iter=200, seed=None):
    """DE cơ bản cho một biến thể cụ thể."""
    if seed is not None:
        np.random.seed(seed)

    D = len(bounds)
    # Khởi tạo quần thể
    pop = np.random.rand(pop_size, D)
    for d in range(D):
        lo, hi = bounds[d]
        pop[:, d] = lo + pop[:, d] * (hi - lo)

    fitness = np.array([func(ind) for ind in pop])
    best_idx = np.argmin(fitness)
    best_x = pop[best_idx].copy()
    best_f = fitness[best_idx]
    history = [best_f]

    for it in range(max_iter):
        for i in range(pop_size):
            v = mutation_basic(pop, i, F, variant, best_idx)
            v = ensure_bounds(v, bounds)
            u = binomial_crossover(pop[i], v, CR)
            f_u = func(u)

            if f_u < fitness[i]:
                pop[i] = u
                fitness[i] = f_u
                if f_u < best_f:
                    best_f = f_u
                    best_x = u.copy()
                    best_idx = i

        history.append(best_f)

    return best_x, best_f, np.array(history)


# =========================================================
# 4. SaDE (Self-adaptive DE)
#    - Tự điều chỉnh xác suất chọn chiến lược
#      dựa trên số lần thành công của từng chiến lược.
# =========================================================

def sade(func, bounds, strategies=('rand1', 'best1',
                                   'current_to_best', 'rand2'),
         pop_size=30, F=0.8, CR=0.9,
         max_iter=200, learning_period=20, seed=None):
    if seed is not None:
        np.random.seed(seed)

    D = len(bounds)
    K = len(strategies)

    # Khởi tạo quần thể
    pop = np.random.rand(pop_size, D)
    for d in range(D):
        lo, hi = bounds[d]
        pop[:, d] = lo + pop[:, d] * (hi - lo)

    fitness = np.array([func(ind) for ind in pop])
    best_idx = np.argmin(fitness)
    best_x = pop[best_idx].copy()
    best_f = fitness[best_idx]

    # Xác suất dùng từng chiến lược (ban đầu đều nhau)
    p = np.ones(K) / K

    # Thống kê thành công / thử cho mỗi chiến lược
    success = np.zeros(K)
    trials = np.zeros(K)

    history = [best_f]

    for it in range(max_iter):
        for i in range(pop_size):
            # Chọn chiến lược theo p (roulette wheel)
            k = np.random.choice(K, p=p)
            strat = strategies[k]

            v = mutation_basic(pop, i, F, strat, best_idx)
            v = ensure_bounds(v, bounds)
            u = binomial_crossover(pop[i], v, CR)
            f_u = func(u)

            trials[k] += 1
            if f_u < fitness[i]:
                # thành công
                success[k] += 1
                pop[i] = u
                fitness[i] = f_u
                if f_u < best_f:
                    best_f = f_u
                    best_x = u.copy()
                    best_idx = i

        history.append(best_f)

        # Cập nhật xác suất p sau mỗi learning_period thế hệ
        if (it + 1) % learning_period == 0:
            # Nếu chiến lược nào chưa được thử, giữ nguyên p
            mask = trials > 0
            if np.any(mask):
                p_new = np.copy(p)
                p_new[mask] = success[mask] / trials[mask]
                if p_new.sum() > 0:
                    p = p_new / p_new.sum()
            # reset thống kê
            success[:] = 0
            trials[:] = 0

    return best_x, best_f, np.array(history)


# =========================================================
# 5. JADE
#    - current-to-pbest/1 với archive
#    - F và CR được cập nhật theo phân phối Cauchy / Gaussian
# =========================================================

def jade(func, bounds, pop_size=30, max_iter=200,
         p=0.2,    # tỉ lệ p-best
         c=0.1,    # tốc độ cập nhật mu_F, mu_CR
         mu_F=0.5, mu_CR=0.5,
         seed=None):
    if seed is not None:
        np.random.seed(seed)

    D = len(bounds)
    # Khởi tạo quần thể
    pop = np.random.rand(pop_size, D)
    for d in range(D):
        lo, hi = bounds[d]
        pop[:, d] = lo + pop[:, d] * (hi - lo)

    fitness = np.array([func(ind) for ind in pop])
    best_idx = np.argmin(fitness)
    best_x = pop[best_idx].copy()
    best_f = fitness[best_idx]

    archive = []  # lưu nghiệm cũ để tăng đa dạng
    history = [best_f]

    for it in range(max_iter):
        S_F = []   # các F thành công
        S_CR = []  # các CR thành công

        order = np.argsort(fitness)
        p_num = max(2, int(np.ceil(p * pop_size)))  # ít nhất 2 cá thể

        for i in range(pop_size):
            x_i = pop[i]

            # --- 1. Lấy Fi & CRi từ phân phối ---
            # F từ Cauchy
            Fi = None
            while Fi is None or Fi <= 0:
                Fi = mu_F + 0.1 * np.random.standard_cauchy()
            Fi = min(Fi, 1.0)

            # CR từ Gaussian
            CRi = mu_CR + 0.1 * np.random.randn()
            CRi = np.clip(CRi, 0.0, 1.0)

            # --- 2. Chọn p-best ---
            pbest_idx = np.random.choice(order[:p_num])
            x_pbest = pop[pbest_idx]

            # --- 3. Chọn r1, r2 từ (quần thể U archive) ---
            union = np.vstack([pop] + ([np.vstack(archive)] if archive else []))
            union_size = union.shape[0]

            idxs = list(range(union_size))
            # map chỉ số của i trong union: i thuộc pop -> index = i
            idxs.remove(i)
            r1_idx = np.random.choice(idxs)
            idxs.remove(r1_idx)
            r2_idx = np.random.choice(idxs)
            x_r1 = union[r1_idx]
            x_r2 = union[r2_idx]

            # --- 4. current-to-pbest/1 ---
            v = x_i + Fi * (x_pbest - x_i) + Fi * (x_r1 - x_r2)
            v = ensure_bounds(v, bounds)

            # --- 5. Crossover binomial ---
            u = binomial_crossover(x_i, v, CRi)
            f_u = func(u)

            # --- 6. Selection + cập nhật archive ---
            if f_u < fitness[i]:
                archive.append(x_i.copy())
                pop[i] = u
                fitness[i] = f_u
                S_F.append(Fi)
                S_CR.append(CRi)
                if f_u < best_f:
                    best_f = f_u
                    best_x = u.copy()
                    best_idx = i

        # Giới hạn kích thước archive
        if len(archive) > pop_size:
            archive = list(np.random.permutation(archive)[:pop_size])

        # --- 7. Cập nhật mu_F, mu_CR ---
        if S_F:
            # Lehmer mean cho F
            S_F = np.array(S_F)
            mu_F = (1 - c) * mu_F + c * np.sum(S_F**2) / np.sum(S_F)
        if S_CR:
            S_CR = np.array(S_CR)
            mu_CR = (1 - c) * mu_CR + c * np.mean(S_CR)

        history.append(best_f)

    return best_x, best_f, np.array(history)


# =========================================================
# 6. Chạy thử và so sánh hội tụ
# =========================================================

if __name__ == "__main__":
    # Miền giá trị cho L, W
    bounds = [(0.1, 30.0), (0.1, 30.0)]

    max_iter =100
    pop_size = 40
    seed = 2024

    results = {}

    # --- 4 biến thể cơ bản ---
    basic_variants = {
        "DE/rand/1/bin": "rand1",
        "DE/best/1/bin": "best1",
        "DE/current-to-best/1": "current_to_best",
        "DE/rand/2/bin": "rand2",
    }

    for label, vname in basic_variants.items():
        best_x, best_f, hist = de_basic(
            func=box_surface_area,
            bounds=bounds,
            variant=vname,
            pop_size=pop_size,
            F=0.8,
            CR=0.9,
            max_iter=max_iter,
            seed=seed,
        )
        results[label] = {"best_x": best_x, "best_f": best_f, "history": hist}
        L, W = best_x
        H = 1000.0 / (L * W)
        print(f"{label}: best f = {best_f:.4f}, L={L:.4f}, W={W:.4f}, H={H:.4f}")

    # --- SaDE ---
    best_x, best_f, hist = sade(
        func=box_surface_area,
        bounds=bounds,
        pop_size=pop_size,
        F=0.8,
        CR=0.9,
        max_iter=max_iter,
        learning_period=20,
        seed=seed,
    )
    results["SaDE"] = {"best_x": best_x, "best_f": best_f, "history": hist}
    L, W = best_x
    H = 1000.0 / (L * W)
    print(f"SaDE: best f = {best_f:.4f}, L={L:.4f}, W={W:.4f}, H={H:.4f}")

    # --- JADE ---
    best_x, best_f, hist = jade(
        func=box_surface_area,
        bounds=bounds,
        pop_size=pop_size,
        max_iter=max_iter,
        p=0.2,
        c=0.1,
        mu_F=0.5,
        mu_CR=0.5,
        seed=seed,
    )
    results["JADE"] = {"best_x": best_x, "best_f": best_f, "history": hist}
    L, W = best_x
    H = 1000.0 / (L * W)
    print(f"JADE: best f = {best_f:.4f}, L={L:.4f}, W={W:.4f}, H={H:.4f}")

    # --- Vẽ đường hội tụ ---
    zoom_iter = 20
    plt.figure()
    for label, data in results.items():
        plt.semilogy(data["history"], label=label)
    plt.xlabel("Iteration")
    plt.ylabel("Best objective value (log scale)")
    plt.title("Convergence of DE variants on box design problem")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

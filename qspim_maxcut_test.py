import matplotlib.pyplot as plt
import torch
import qspim_analytical as analytical
import qspim_optical as optical

def adjacency_matrix(vertices, edges):
    W = torch.zeros((len(vertices), len(vertices)), dtype=torch.float64)
    for i, j, weight in edges:
        W[i, j] = W[j, i] = weight
    return W


def cut_value(X, W):
    x = X.flatten()
    return (W * (1 - torch.outer(x, x))).sum().item() / 4


def set_masks(A, weights):
    analytical.A = optical.A = A
    analytical.xi = analytical.eta = weights
    optical.amplitude_cells = torch.cat((weights, weights), dim=0)
    n = optical.samples_per_cell
    cells = optical.amplitude_cells.repeat_interleave(n, dim=0)
    optical.amplitude[optical.active] = cells.repeat_interleave(n, dim=1)
def negative_intensity(X):
    return -analytical.intensity(X)

def main():
    torch.set_num_threads(2)
    vertices = list(range(16))
    p = [0.2] * 15 + [15]
    normalization = 15
    # Разрез равен произведению суммарных весов двух долей. Ищем наименьший дисбаланс.
    subset_sums = {0.0}
    for weight in p:
        subset_sums.update({subtotal + weight for subtotal in subset_sums})
    total_weight = sum(p)
    min_difference = min(abs(total_weight - 2 * subtotal) for subtotal in subset_sums)
    weighted_exact = (total_weight**2 - min_difference**2) / 4
    weighted_min_intensity = 2 * (min_difference / normalization)**2
    full_edges, block_edges, weighted_edges = [], [], []
    for i in vertices:
        for j in range(i + 1, len(vertices)):
            full_edges.append((i, j, 1))
            weighted_edges.append((i, j, p[i] * p[j]))
            if i // 8 == j // 8:
                block_edges.append((i, j, 1))

    A_plus = torch.full_like(analytical.A, 1j)
    A_blocks = A_plus.clone()
    A_blocks[2:] = -1j
    ones = torch.ones((4, 4))
    tests = (
        ("Полный граф K16", full_edges, ones, A_plus, 64, 0),
        ("Два независимых K8", block_edges, ones, A_blocks, 32, 0),
        ("Взвешенный полный граф", weighted_edges, torch.tensor(p).reshape(4, 4) / normalization,
         A_plus, weighted_exact, weighted_min_intensity),
    )
    _, axes = plt.subplots(3, 1, num="QSPIM и Max-Cut", figsize=(9, 8), sharex=True, layout="constrained")

    for ax, (title, edges, weights, A, exact, min_intensity) in zip(axes, tests):
        W = adjacency_matrix(vertices, edges)
        set_masks(A, weights)
        print(f"\n{title} | вершин {len(vertices)}, рёбер {len(edges)}", flush=True)
        print(f"Точный Max-Cut = {exact:g}")

        X_start, X_analytical, analytical_history = analytical.anneal(negative_intensity)
        print("Начальная конфигурация X")
        print(X_start.to(torch.int64))
        _, X_optical, optical_history = analytical.anneal(lambda X: -optical.intensity(X))

        for label, X in (("Аналитический отжиг", X_analytical), ("Оптический отжиг", X_optical)):
            found = cut_value(X, W)
            result = "найден" if abs(found - exact) < 1e-8 else "не найден"
            print(f"{label}. Max-Cut = {found:g}, глобальный оптимум {result}")
            print(X.to(torch.int64))

        
        ax.plot(-analytical_history, label="Аналитический отжиг")
        ax.plot(-optical_history, "--", label="Оптический отжиг")
        ax.axhline(min_intensity, color="black", linestyle=":",
                   label=f"Точный Max-Cut {exact:g} (I = {min_intensity:g})")
        ax.set(title=title, ylabel="Интенсивность I")
        ax.legend()

    axes[-1].set_xlabel("Итерация")
    plt.show()


if __name__ == "__main__":
    main()

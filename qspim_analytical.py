import math
import matplotlib.pyplot as plt
import torch

# A = torch.tensor([
#     [1j, 1j, 1j, 1j],
#     [1j, 1j, 1j, 1j],
#     [-1j, -1j, -1j, -1j],
#     [-1j, -1j, -1j, -1j],
# ])
A = torch.tensor([
    [ 1j, -1j,  1j, -1j],
    [-1j,  1j, -1j,  1j],
    [ 1j, -1j,  1j, -1j],
    [-1j,  1j, -1j,  1j]
])
xi = 0.7
eta = 0.6


def intensity(X):
    Y = A * X
    E = torch.sum(xi * X) + torch.sum(eta * Y)
    return (torch.abs(E) ** 2).item()


def anneal(intensity):
    rng = torch.Generator().manual_seed(7)
    X_start = 2 * torch.randint(0, 2, A.shape, generator=rng).to(torch.float64) - 1
    X = X_start
    I_old = intensity(X)
    X_best, I_best = X, I_old
    history = [I_old]
    T, alpha, iterations = 20.0, 0.99, 1000

    for _ in range(iterations):
        candidate = X.clone()
        spin = torch.randint(X.numel(), (), generator=rng).item()
        candidate.view(-1)[spin] *= -1
        I_new = intensity(candidate)  
        delta_H = I_old - I_new 
        P = 1.0 if delta_H <= 0 else math.exp(-delta_H / T)
        if torch.rand((), generator=rng, dtype=torch.float64).item() < P:
            X, I_old = candidate, I_new
        if I_old > I_best:
            X_best, I_best = X, I_old
        history.append(I_old)
        T *= alpha
    return X_start, X_best, torch.tensor(history, dtype=torch.float64)


def run(intensity):
    X_start, X_best, I = anneal(intensity)
    C = X_start.numel() * (xi**2 + eta**2)
    H = C - I
    print("Начальная конфигурация X")
    print(X_start)
    print(f"Начальные I = {I[0]:.6f}, H = {H[0]:.6f}")
    print("Лучшая конфигурация X")
    print(X_best)
    print("Соответствующая квадратурная конфигурация Y")
    print(A * X_best)
    print(f"Лучшие I = {I.max():.6f}, H = {H.min():.6f}")
    _, axes = plt.subplots(2, 1, num="Имитация отжига", figsize=(8, 6), sharex=True, layout="constrained")
    axes[0].plot(I.numpy())
    axes[0].set_ylabel("Интенсивность I")
    axes[1].plot(H.numpy())
    axes[1].set(xlabel="Итерация", ylabel="Гамильтониан H")
    return X_best


if __name__ == "__main__":
    run(intensity)
    plt.show()

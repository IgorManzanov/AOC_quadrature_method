import matplotlib.pyplot as plt
import svetlanna as sv
import torch
from qspim_analytical import A, eta, run, xi

torch.set_default_dtype(torch.float64)
wavelength = 532e-9
focal_length = 5e-3
cell_side = 20e-6
n = 256
samples_per_cell = 4
dx = cell_side / samples_per_cell
center = n // 2
axis = (torch.arange(n) - center) * dx 
params = sv.SimulationParameters(x=axis, y=axis, wavelength=wavelength)
plane_wave = sv.Wavefront.plane_wave(params)

active = (slice(center - 4 * samples_per_cell, center + 4 * samples_per_cell),
          slice(center - 2 * samples_per_cell, center + 2 * samples_per_cell))
amplitude_cells = torch.cat((torch.full_like(A.real, xi), torch.full_like(A.real, eta)), dim=0)
amplitude = torch.zeros((n, n))
amplitude[active] = amplitude_cells.repeat_interleave(samples_per_cell, 0).repeat_interleave(samples_per_cell, 1)

lens = sv.elements.ThinLens(params, focal_length=focal_length)
propagation = sv.elements.FreeSpace(params, distance=focal_length, method="zpASM")
setup = sv.LinearOpticalSetup([lens, propagation])
cell_area = (samples_per_cell * dx) ** 2
K = (cell_area / (wavelength * focal_length)) ** 2


def focal_plane(X):
    Y = A * X
    phase_X = torch.where(X > 0, 0.0, torch.pi)
    phase_Y = torch.where(Y.imag > 0, torch.pi / 2, -torch.pi / 2)
    phase_cells = torch.cat((phase_X, phase_Y), dim=0)
    phase = torch.zeros_like(amplitude)
    phase[active] = phase_cells.repeat_interleave(samples_per_cell, 0).repeat_interleave(samples_per_cell, 1)
    field = plane_wave * amplitude * torch.exp(1j * phase)
    focused = setup(field)
    return phase_cells, focused.intensity


def intensity(X):
    _, image = focal_plane(X)
    return (image[center, center] / K).item()


if __name__ == "__main__":
    X_best = run(intensity)
    phase_cells, image = focal_plane(X_best)
    fig, axes = plt.subplots(1, 3, num="Оптика лучшей конфигурации", figsize=(11, 4), layout="constrained")
    plot = axes[0].imshow(phase_cells.numpy(), cmap="twilight", vmin=-torch.pi, vmax=torch.pi)
    axes[0].set(title="Фазовая маска", xlabel="Столбец ячеек", ylabel="Строка ячеек")
    bar = fig.colorbar(plot, ax=axes[0])
    bar.set_ticks([-torch.pi / 2, 0, torch.pi / 2, torch.pi], labels=["−π/2", "0", "+π/2", "π"])
    plot = axes[1].imshow(amplitude_cells.numpy(), vmin=0, vmax=1, cmap="viridis")
    axes[1].set(title="Амплитудная маска", xlabel="Столбец ячеек", ylabel="Строка ячеек")
    fig.colorbar(plot, ax=axes[1])
    extent = [1e6 * (axis[0].item() - dx / 2), 1e6 * (axis[-1].item() + dx / 2)] * 2
    plot = axes[2].imshow(image.numpy(), extent=extent, origin="lower", cmap="magma")
    axes[2].scatter(0, 0, marker="+", color="cyan")
    axes[2].set(title="Фокальная плоскость", xlabel="x, мкм", ylabel="y, мкм",
                xlim=(-160, 160), ylim=(-160, 160))
    fig.colorbar(plot, ax=axes[2], label="Интенсивность")
    plt.show()

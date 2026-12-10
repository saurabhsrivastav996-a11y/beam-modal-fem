"""Generate the four benchmark plots for the beam FEM project."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.beam_model import Beam, constrained_dofs
from src.modal_analysis import analytical_frequencies, modal_solution
from src.sensitivity import rotational_support_sweep
from src.transient_fft import impact_response


def mode_shape_plot(beam: Beam, output: Path) -> None:
    supports = ("cantilever", "pinned-pinned", "clamped-clamped")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for axis, support in zip(axes, supports):
        _, modes, coordinates = modal_solution(beam, 32, support, modes=3)
        for mode in range(3):
            shape = modes[0::2, mode]
            if shape[np.argmax(np.abs(shape))] < 0:
                shape = -shape
            axis.plot(coordinates, shape, label=f"Mode {mode + 1}")
        axis.set(title=support.replace("-", " ").title(), xlabel="Position (m)")
        axis.grid(True, alpha=0.3)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Normalized transverse displacement")
    fig.suptitle("First three Euler-Bernoulli beam mode shapes")
    fig.tight_layout()
    fig.savefig(output / "mode_shapes.png", dpi=180)
    plt.close(fig)


def convergence_plot(beam: Beam, output: Path) -> None:
    supports = ("cantilever", "pinned-pinned", "clamped-clamped")
    meshes = np.array([2, 4, 8, 16, 32, 64])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for axis, support in zip(axes, supports):
        exact = analytical_frequencies(beam, support, modes=3)
        errors = np.full((3, meshes.size), np.nan, dtype=float)
        for index, elements in enumerate(meshes):
            available_modes = 2 * (int(elements) + 1) - constrained_dofs(
                int(elements), support
            ).size
            count = min(3, available_modes)
            numerical = modal_solution(
                beam,
                int(elements),
                support,
                modes=count,
                normalize_modes=False,
            )[0]
            errors[:count, index] = 100.0 * np.abs(numerical - exact[:count]) / exact[:count]
        for mode in range(3):
            axis.loglog(meshes, errors[mode], marker="o", label=f"Mode {mode + 1}")
        axis.axhline(0.5, color="black", linestyle="--", linewidth=1, label="0.5%" if axis is axes[0] else None)
        axis.xaxis.set_major_locator(FixedLocator(meshes))
        axis.xaxis.set_major_formatter(
            FixedFormatter([str(elements) for elements in meshes])
        )
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set(title=support.replace("-", " ").title(), xlabel="Number of elements")
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Relative frequency error (%)")
    fig.suptitle("Mesh convergence against analytical frequencies")
    fig.tight_layout()
    fig.savefig(output / "mesh_convergence.png", dpi=180)
    plt.close(fig)


def transient_plot(beam: Beam, output: Path) -> None:
    response = impact_response(beam)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7))
    axes[0].plot(response.time, response.displacement * 1e3, color="tab:blue")
    axes[0].set(xlabel="Time (s)", ylabel="Tip displacement (mm)", title="Damped 2 ms half-sine tip impact")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(response.frequency, response.amplitude, color="tab:purple")
    for mode, frequency in enumerate(response.damped_frequencies, start=1):
        axes[1].axvline(frequency, linestyle="--", alpha=0.7, label=f"Mode {mode}: {frequency:.2f} Hz")
    axes[1].set_xlim(0.0, min(200.0, response.frequency[-1]))
    axes[1].set(xlabel="Frequency (Hz)", ylabel="Displacement amplitude (m)", title=f"Windowed FFT (resolution {response.frequency_resolution:.2f} Hz)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "transient_fft.png", dpi=180)
    plt.close(fig)


def sensitivity_plot(beam: Beam, output: Path) -> None:
    kappa, frequencies = rotational_support_sweep(beam)
    pinned_free = 0.0
    clamped = analytical_frequencies(beam, "cantilever", modes=1)[0]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.semilogx(kappa, frequencies, color="tab:green", linewidth=2, label="Elastic rotational support")
    axis.axhline(pinned_free, color="tab:blue", linestyle="--", label="Pinned-free rigid-body limit")
    axis.axhline(clamped, color="tab:red", linestyle="--", label="Clamped-free limit (analytical)")
    axis.set(
        xlabel=r"Dimensionless rotational stiffness $\kappa=k_\theta L/EI$",
        ylabel="First natural frequency (Hz)",
        title="First-mode sensitivity to rotational support stiffness",
    )
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "boundary_sensitivity.png", dpi=180)
    plt.close(fig)


def main() -> None:
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    beam = Beam()
    mode_shape_plot(beam, docs)
    convergence_plot(beam, docs)
    transient_plot(beam, docs)
    sensitivity_plot(beam, docs)
    print(f"Generated four benchmark plots in {docs}")


if __name__ == "__main__":
    main()

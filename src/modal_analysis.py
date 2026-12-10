"""Generalized modal solution and exact uniform-beam frequency benchmarks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh

from .beam_model import Beam, assemble, constrained_dofs

FloatArray = NDArray[np.float64]

_BETA_L = {
    "cantilever": np.array([1.875104, 4.694091, 7.854757]),
    "pinned-pinned": np.array([np.pi, 2.0 * np.pi, 3.0 * np.pi]),
    "clamped-clamped": np.array([4.730041, 7.853205, 10.995608]),
}


def analytical_frequencies(beam: Beam, support: str, modes: int = 3) -> FloatArray:
    """Return exact Euler-Bernoulli frequencies using tabulated dimensionless roots."""
    if support not in _BETA_L:
        raise ValueError(f"no analytical frequency roots for support condition: {support}")
    if modes < 1 or modes > len(_BETA_L[support]):
        raise ValueError("modes must be between 1 and 3")
    beta_l = _BETA_L[support][:modes]
    return (beta_l**2 / (2.0 * np.pi * beam.length**2)) * np.sqrt(
        beam.flexural_rigidity / (beam.density * beam.area)
    )


def modal_solution(
    beam: Beam,
    elements: int,
    support: str,
    modes: int = 3,
    rotational_spring: float | None = None,
    normalize_modes: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Solve K phi = w^2 M phi; return Hz, full normalized modes, and coordinates.

    For a positive rotational spring, the left transverse displacement is fixed,
    the left rotation remains free, and the spring adds stiffness at that rotation.
    """
    stiffness, mass, coordinates = assemble(beam, elements)
    if rotational_spring is not None and rotational_spring < 0:
        raise ValueError("rotational_spring must be nonnegative")
    if rotational_spring is not None:
        stiffness[1, 1] += rotational_spring
        constrained = np.array([0], dtype=np.int64)
    else:
        constrained = constrained_dofs(elements, support)
    free = np.setdiff1d(np.arange(stiffness.shape[0]), constrained)
    if modes < 1 or modes > free.size:
        raise ValueError("requested mode count exceeds the number of free DOFs")
    eigenvalues, eigenvectors = eigh(
        stiffness[np.ix_(free, free)],
        mass[np.ix_(free, free)],
        subset_by_index=(0, modes - 1),
        check_finite=True,
    )
    frequencies = np.sqrt(np.maximum(eigenvalues, 0.0)) / (2.0 * np.pi)
    full_modes = np.zeros((stiffness.shape[0], modes), dtype=float)
    full_modes[free, :] = eigenvectors
    if normalize_modes:
        displacement_modes = full_modes[0::2, :]
        for mode in range(modes):
            scale = np.max(np.abs(displacement_modes[:, mode]))
            if scale == 0:
                raise RuntimeError(
                    "mode has zero nodal displacement; request normalize_modes=False"
                )
            full_modes[:, mode] /= scale
    return frequencies, full_modes, coordinates

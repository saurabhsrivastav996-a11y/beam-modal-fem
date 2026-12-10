"""Natural-frequency sensitivity to an elastic rotational support."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .beam_model import Beam
from .modal_analysis import modal_solution

FloatArray = NDArray[np.float64]


def rotational_support_sweep(
    beam: Beam, elements: int = 32, points: int = 100
) -> tuple[FloatArray, FloatArray]:
    """Return nondimensional spring stiffness and the first natural frequency."""
    if points < 2:
        raise ValueError("points must be at least two")
    kappa = np.logspace(-2.0, 4.0, points)
    spring_stiffness = kappa * beam.flexural_rigidity / beam.length
    frequencies = np.empty(points, dtype=float)
    for index, spring in enumerate(spring_stiffness):
        frequencies[index] = modal_solution(
            beam,
            elements,
            "cantilever",
            modes=1,
            rotational_spring=float(spring),
        )[0][0]
    return kappa, frequencies

"""Euler-Bernoulli beam element matrices, assembly, and support constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Beam:
    """Uniform steel beam properties, in SI units."""

    length: float = 1.0
    width: float = 0.05
    height: float = 0.01
    youngs_modulus: float = 210.0e9
    density: float = 7850.0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def second_moment(self) -> float:
        return self.width * self.height**3 / 12.0

    @property
    def flexural_rigidity(self) -> float:
        return self.youngs_modulus * self.second_moment


def element_matrices(beam: Beam, element_length: float) -> tuple[FloatArray, FloatArray]:
    """Return the standard 4-DOF Euler-Bernoulli stiffness and consistent mass."""
    length = element_length
    stiffness = (beam.flexural_rigidity / length**3) * np.array(
        [
            [12.0, 6.0 * length, -12.0, 6.0 * length],
            [6.0 * length, 4.0 * length**2, -6.0 * length, 2.0 * length**2],
            [-12.0, -6.0 * length, 12.0, -6.0 * length],
            [6.0 * length, 2.0 * length**2, -6.0 * length, 4.0 * length**2],
        ],
        dtype=float,
    )
    mass = (beam.density * beam.area * length / 420.0) * np.array(
        [
            [156.0, 22.0 * length, 54.0, -13.0 * length],
            [22.0 * length, 4.0 * length**2, 13.0 * length, -3.0 * length**2],
            [54.0, 13.0 * length, 156.0, -22.0 * length],
            [-13.0 * length, -3.0 * length**2, -22.0 * length, 4.0 * length**2],
        ],
        dtype=float,
    )
    return stiffness, mass


def assemble(beam: Beam, elements: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Assemble global K and M for equal-length elements and return node coordinates."""
    if elements < 1:
        raise ValueError("elements must be at least one")
    element_length = beam.length / elements
    stiffness_element, mass_element = element_matrices(beam, element_length)
    dofs = 2 * (elements + 1)
    stiffness = np.zeros((dofs, dofs), dtype=float)
    mass = np.zeros((dofs, dofs), dtype=float)
    for element in range(elements):
        indices = np.arange(2 * element, 2 * element + 4)
        stiffness[np.ix_(indices, indices)] += stiffness_element
        mass[np.ix_(indices, indices)] += mass_element
    coordinates = np.linspace(0.0, beam.length, elements + 1)
    return stiffness, mass, coordinates


def constrained_dofs(elements: int, support: str) -> NDArray[np.int64]:
    """Return constrained global DOFs for the three standard support conditions."""
    if elements < 1:
        raise ValueError("elements must be at least one")
    last = 2 * elements
    supports = {
        "cantilever": [0, 1],
        "pinned-pinned": [0, last],
        "clamped-clamped": [0, 1, last, last + 1],
    }
    try:
        return np.asarray(supports[support], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"unknown support condition: {support}") from error


def free_dofs(elements: int, support: str) -> NDArray[np.int64]:
    """Return unconstrained global DOFs for a standard support condition."""
    constrained = constrained_dofs(elements, support)
    return np.setdiff1d(np.arange(2 * (elements + 1)), constrained)

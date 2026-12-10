"""Damped beam impact response and single-sided FFT analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.fft import rfft, rfftfreq
from scipy.integrate import solve_ivp
from scipy.linalg import cho_factor, cho_solve

from .beam_model import Beam, assemble, free_dofs
from .modal_analysis import modal_solution

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TransientResult:
    time: FloatArray
    displacement: FloatArray
    frequency: FloatArray
    amplitude: FloatArray
    natural_frequencies: FloatArray
    damped_frequencies: FloatArray
    frequency_resolution: float
    sensor_position: float


def rayleigh_coefficients(
    omega_1: float, omega_2: float, damping_ratio: float = 0.02
) -> tuple[float, float]:
    """Fit mass and stiffness proportional damping to two modal damping ratios."""
    if omega_1 <= 0 or omega_2 <= 0 or damping_ratio < 0:
        raise ValueError("frequencies must be positive and damping_ratio nonnegative")
    matrix = np.array(
        [[1.0 / (2.0 * omega_1), omega_1 / 2.0],
         [1.0 / (2.0 * omega_2), omega_2 / 2.0]],
        dtype=float,
    )
    alpha, beta = np.linalg.solve(matrix, np.array([damping_ratio, damping_ratio]))
    return float(alpha), float(beta)


def impact_response(
    beam: Beam,
    elements: int = 12,
    duration: float = 2.0,
    sample_rate: float = 1000.0,
    impact_duration: float = 0.002,
    force_amplitude: float = 100.0,
    damping_ratio: float = 0.02,
    sensor_position: float | None = None,
) -> TransientResult:
    """Integrate a damped cantilever response to a half-sine transverse impact."""
    if duration <= 0 or sample_rate <= 0 or impact_duration <= 0:
        raise ValueError("duration, sample_rate, and impact_duration must be positive")
    stiffness, mass, coordinates = assemble(beam, elements)
    free = free_dofs(elements, "cantilever")
    stiffness_free = stiffness[np.ix_(free, free)]
    mass_free = mass[np.ix_(free, free)]
    frequencies, _, _ = modal_solution(beam, elements, "cantilever", modes=3)
    omega = 2.0 * np.pi * frequencies
    alpha, beta = rayleigh_coefficients(omega[0], omega[1], damping_ratio)
    damping = alpha * mass_free + beta * stiffness_free
    mass_factor = cho_factor(mass_free, lower=True, check_finite=False)

    if sensor_position is None:
        sensor_position = beam.length
    if not 0.0 <= sensor_position <= beam.length:
        raise ValueError("sensor_position must lie within the beam")
    sensor_node = int(np.argmin(np.abs(coordinates - sensor_position)))
    if sensor_node == 0:
        raise ValueError("sensor_position cannot be the fixed cantilever node")
    sensor_dof = 2 * sensor_node
    sensor_free_index = int(np.flatnonzero(free == sensor_dof)[0])
    load_node = int(np.argmin(np.abs(coordinates - sensor_position)))
    load_dof = 2 * load_node
    load_free_index = int(np.flatnonzero(free == load_dof)[0])

    def rhs(time: float, state: FloatArray) -> FloatArray:
        displacement = state[: free.size]
        velocity = state[free.size :]
        force = np.zeros(free.size, dtype=float)
        if time <= impact_duration:
            force[load_free_index] = force_amplitude * np.sin(
                np.pi * time / impact_duration
            )
        acceleration = cho_solve(
            mass_factor, force - damping @ velocity - stiffness_free @ displacement,
            check_finite=False,
        )
        return np.concatenate((velocity, acceleration))

    time = np.arange(0.0, duration, 1.0 / sample_rate)
    solution = solve_ivp(
        rhs,
        (0.0, duration),
        np.zeros(2 * free.size, dtype=float),
        method="Radau",
        t_eval=time,
        max_step=1.0 / sample_rate,
        rtol=1e-7,
        atol=1e-9,
    )
    if not solution.success:
        raise RuntimeError(f"transient integration failed: {solution.message}")
    sensor = solution.y[sensor_free_index, :]
    window = np.hanning(sensor.size)
    amplitude = np.abs(rfft((sensor - np.mean(sensor)) * window))
    if amplitude.size > 2:
        amplitude[1:-1] *= 2.0 / np.sum(window)
    amplitude[0] /= np.sum(window)
    frequency = rfftfreq(sensor.size, d=1.0 / sample_rate)
    damped = frequencies * np.sqrt(1.0 - damping_ratio**2)
    return TransientResult(
        time=solution.t,
        displacement=sensor,
        frequency=frequency,
        amplitude=amplitude,
        natural_frequencies=frequencies,
        damped_frequencies=damped,
        frequency_resolution=sample_rate / sensor.size,
        sensor_position=float(coordinates[sensor_node]),
    )
